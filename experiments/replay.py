# Modified for npmvslam. See NOTICE for attribution and changes.
"""Fixed-window replay. Use the original optimize_map code on the same Windows GPU backend."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
import sys,os,torch,time,copy,json,tempfile,gc,statistics
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from skimage.color import rgb2gray
from skimage import filters

win=Path(__file__).resolve().parents[1]
old=win/'experiments'/'original'
home=win/'output'/'replay'/time.strftime('%Y%m%d_%H%M%S')
home.mkdir(parents=True,exist_ok=False)
print('Results folder',home,flush=True)
sys.path.insert(0,str(win/'vendor'))
os.chdir(win)
sys.path.insert(0,str(win))
from npmvslam import config
from npmvslam.common import setup_seed, get_samples, get_samples_with_pixel_grad
from npmvslam.mapping.mapper import Mapper
from npmvslam.mapping.cloud import NeuralPointCloud
from npmvslam.data.datasets import get_dataset
from npmvslam.rendering.renderer import Renderer
from npmvslam.networks.models.decoder import POINT

def legacy(name):
    path=old/name
    s=path.read_text(encoding='utf8').replace('npc.find_neighbors_faiss(', 'npc.find_neighbors(')
    m=ModuleType('old'+path.stem)
    exec(compile(s,str(path),'exec'),m.__dict__)
    return m

old_common=legacy('common.py')
old_mapper=legacy('Mapper.py')
old_mapper.get_samples=old_common.get_samples
old_renderer=legacy('utils/Renderer.py')
old_renderer.raw2outputs_nerf_color=old_common.raw2outputs_nerf_color
old_decoder=legacy('conv_onet/models/decoder.py')

cfg=config.load_config('configs/Replica/room0.yaml','configs/defaults.yaml')
cfg['model'].update(decoder_blocks=2, decoder_skips=[0])
cfg.update(wandb=False,verbose=False,low_gpu_mem=False)
cfg['mapping'].update(keyframe_selection_method='global',save_selected_keyframes_info=False,neighbor_cache_mb=0)
cam=cfg['cam']
intr=[cam[k] for k in ['fx','fy','cx','cy']]
args=SimpleNamespace(input_folder=None,stop=None)
ds=get_dataset(cfg,args,device='cuda:0')
assert len(ds)==2000

def get(k):
    _,rgb,z,pose=ds[k]
    im=rgb2gray(rgb.cpu().numpy())
    mag=np.minimum(np.hypot(filters.sobel_h(im),filters.sobel_v(im)),.15)
    radius=np.interp(mag,[0,.01,.15],[.08,.08,.02])
    return dict(idx=k,color=rgb.cpu(),depth=z.cpu(),gt_c2w=pose.cpu(),est_c2w=pose,
                dynamic_r_query=torch.from_numpy(2*radius))

def build(all_frames):
    npc=NeuralPointCloud(cfg)
    for frame in all_frames:
        color,depth,pose=frame['color'].cuda(),frame['depth'].cuda(),frame['est_c2w']
        for grad in (False,True):
            fn=get_samples_with_pixel_grad if grad else get_samples
            sizes=(1000,680,1200) if grad else (3000,)
            o,d,z,c,i,j=fn(0,680,0,1200,*sizes,*intr,pose,depth,color,'cuda:0',depth_filter=True,return_index=True)
            npc.add_neural_points(o,d,z,c,is_pts_grad=grad,dynamic_radius=frame['dynamic_r_query'].cuda()[j,i]*.5)
    return npc

def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()

def one(n,prev,steps,seed,td):
    setup_seed(seed)
    npc=copy.copy(base)
    npc.geo_feats=g0.clone()
    npc.col_feats=c0.clone()
    net=(old_decoder.POINT if prev else POINT)(cfg).cuda()
    net.load_state_dict(weights)
    params=SimpleNamespace(H=680,W=1200,fx=intr[0],fy=intr[1],cx=intr[2],cy=intr[3],
        local_map=True,idx=torch.zeros(1,dtype=torch.int32),mapping_idx=torch.zeros(1,dtype=torch.int32),
        npc=npc,frame_reader=ds,shared_decoders=net,exposure_feat=torch.zeros(1,8,device='cuda'),
        output=td,ckptsdir=td,verbose=False,low_gpu_mem=False,estimate_c2w_list=torch.zeros(2000,4,4),
        gt_c2w_list=torch.zeros(2000,4,4))
    params.renderer=(old_renderer.Renderer if prev else Renderer)(cfg,args,params)
    mapper=(old_mapper.Mapper if prev else Mapper)(cfg,args,params)
    mapper.keyframe_dict=[dict(f,dynamic_r_query=f['dynamic_r_query'].cuda() if prev else f['dynamic_r_query']) for f in features[-n:-1]]
    k=[f['idx'] for f in mapper.keyframe_dict]
    mapper.mapping_window_size=n
    mapper.dynamic_r_query=curr['dynamic_r_query'].cuda()
    mapper.dynamic_r_add=mapper.dynamic_r_query/2
    p=curr['est_c2w']
    idx=torch.tensor(curr['idx'])
    color=curr['color'].cuda()
    depth=curr['depth'].cuda()
    # This flag skips point insertion and adaptive iteration count only.
    # idx is not the end of the sequence: geometry, color and frustum updates remain enabled.
    assert not mapper.fix_color_decoder and mapper.frustum_feature_selection and mapper.geo_iter_ratio==.4
    assert idx.item()!=mapper.n_img-1
    setup_seed(seed)
    profiling = cfg['mapping'].get('profile_steps', False)
    events = {}
    def watch(obj, attr, label):
        original = getattr(obj, attr)
        def wrapped(*a, **kw):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            value = original(*a, **kw)
            end.record()
            events.setdefault(mapper.stage + '/' + label, []).append((start,end))
            return value
        setattr(obj, attr, wrapped)
    if profiling:
        watch(npc, 'find_neighbors', 'nearby')
        watch(net.color_decoder, 'get_feature_at_pos', 'color_interp')
        watch(net.geo_decoder, 'get_feature_at_pos', 'geometry_interp')
    log=StringIO()
    with redirect_stdout(log):
        start=stamp()
        mapper.optimize_map(steps,idx,color,depth,p,mapper.keyframe_dict,k,p,color_refine=True)
        elapsed=stamp()-start
    if profiling:
        parts = [z for z in log.getvalue().splitlines() if 'synchronized' in z]
        details = {k:dict(count=len(v),ms_per_call=statistics.mean(a.elapsed_time(b) for a,b in v)) for k,v in events.items()}
        print('profile',parts,details,flush=True)
        (home/'profile.json').write_text(json.dumps(dict(steps=steps, window=n, phase_ms=parts, cuda_events=details),indent=2))
    assert torch.isfinite(mapper.npc_geo_feats).all() and torch.isfinite(mapper.npc_col_feats).all()
    if not prev:assert mapper.runs[-1]['window']==n and mapper.runs[-1]['steps']==steps
    return dict(version='original_loop' if prev else 'cuda_features',steps=steps,window=n,
                points=len(g0),seconds=elapsed,ms_step=elapsed*1e3/steps,
                last_loss=[s for s in log.getvalue().splitlines() if s.startswith('idx:')][-1])

if __name__=='__main__':
    setup_seed(1219)
    features=[get(k) for k in list(range(800,1001,20))+[1005]]
    curr=features[-1]
    base=build(features)
    g0=base.get_geo_feats().clone()
    c0=base.get_col_feats().clone()
    weights=POINT(cfg).cuda().state_dict()
    print('Real window ready',len(g0),flush=True)
    rows=[]
    with tempfile.TemporaryDirectory(dir=home) as td:
        for prev in (True,False):print('warmup',one(12,prev,6,1219,td),flush=True)
        for n in (12,2,6):
            for rep in range(2):
                for prev in ([True,False] if rep==0 else [False,True]):
                    result=one(n,prev,150,1219+rep,td)
                    print(result,flush=True)
                    rows.append(result)
                    (home/'replay.json').write_text(json.dumps(rows,indent=2))
                    gc.collect()
        cfg['mapping']['profile_steps'] = True
        one(12,False,150,1219,td)
        cfg['mapping']['profile_steps'] = False
        cfg['mapping']['cuda_features'] = False
        for n in (12,2,6):
            for rep in range(2):
                result=one(n,False,150,1219+rep,td)
                result['version']='windows_loop'
                print(result,flush=True)
                rows.append(result)
                (home/'replay.json').write_text(json.dumps(rows,indent=2))
        if torch.cuda.is_bf16_supported():
            cfg['mapping']['bf16_neighbors'] = True
            print('warmup',one(12,False,6,1219,td),flush=True)
            for n in (12,2,6):
                for rep in range(2):
                    result=one(n,False,150,1219+rep,td)
                    result['version']='bf16_neighbors'
                    print(result,flush=True)
                    rows.append(result)
                    (home/'replay.json').write_text(json.dumps(rows,indent=2))

    for count in (2,6,12):
        def mean(ver):
            return statistics.mean(row['seconds'] for row in rows if row['window']==count and row['version']==ver)
        ref, new = mean('original_loop'), mean('cuda_features')
        print(f'{count:2d} frames  original {ref:.3f}s  optimized {new:.3f}s  speedup {ref/new:.2f}x')
