# Modified for npmvslam. See NOTICE for attribution and changes.
"""Replica room0 26-frame training-loop reference on the Windows CUDA backend.

Use the same tracker, grid, frame hand-off, evaluation and online timer as run.py.
Only the mapper's optimize_map and its dependencies are switched to the original
implementations. This is not a Linux/FAISS baseline.
"""
from pathlib import Path
import os, sys, time
from types import ModuleType, MethodType

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path[:0] = [str(root/'vendor'), str(root)]
from run import main
from npmvslam.pipeline.system import NPMVSLAM
import torch


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def original(name):
    path = root/'experiments'/'original'/name
    text = path.read_text(encoding='utf8').replace('npc.find_neighbors_faiss(', 'npc.find_neighbors(')
    if name == 'Mapper.py':
        # Original map workers received independent copies from the manager.
        for key in ['geo', 'col']:
            call = 'self.npc.get_'+key+'_feats()'
            text = text.replace(call,call+'.detach().clone()')
        # Match the synchronization boundaries used by the Windows timer.
        a = '        for joint_iter in range(num_joint_iters):'
        b = "                self.stage = 'color'"
        c = '        if (not self.vis_inside) or idx == 0:'
        for label in (a,b,c):
            assert text.count(label)==1
        text = text.replace(a,'        started, color_time = stamp(), None\n'+a)
        text = text.replace(b,b+'\n                if color_time is None: color_time = stamp()')
        text = text.replace(c,'''        done = stamp()
        if color_time is None: color_time = done
        self.runs.append(dict(frame=int(idx), phase='initial' if init else 'map',
                              steps=int(num_joint_iters), window=len(optimize_frame), nodes=self.npc.pts_num(),
                              build_s=0., cached=False, optimization_s=done-started,
                              geometry_s=color_time-started, color_s=done-color_time))
'''+c)
    module = ModuleType('reference_'+path.stem)
    exec(compile(text, str(path), 'exec'),module.__dict__)
    return module


old_common = original('common.py')
old_mapper = original('Mapper.py')
old_mapper.stamp = stamp
old_mapper.get_samples = old_common.get_samples
old_renderer = original('utils/Renderer.py')
old_renderer.raw2outputs_nerf_color = old_common.raw2outputs_nerf_color
old_decoder = original('conv_onet/models/decoder.py')

construct = NPMVSLAM.__init__
def reference_init(slam,cfg,args,*a,**kw):
    cfg['model'].update(decoder_blocks=2, decoder_skips=[0])
    cfg['mapping']['reference_loop'] = True
    cfg['mapping']['cuda_features'] = False
    construct(slam,cfg,args,*a,**kw)
    mapper = slam.mapper
    net = old_decoder.POINT(cfg).cuda()
    net.load_state_dict(slam.shared_decoders.state_dict(),assign=True)
    assert all(a.data_ptr()==b.data_ptr() for a,b in zip(net.parameters(),slam.shared_decoders.parameters()))
    mapper.get_mask_from_c2w = MethodType(old_mapper.Mapper.get_mask_from_c2w,mapper)
    mapper.keyframe_selection_overlap = MethodType(old_mapper.Mapper.keyframe_selection_overlap,mapper)
    renderer = old_renderer.Renderer(cfg,args,slam)
    renderer.sigmoid_coefficient = cfg['rendering']['sigmoid_coef_mapper']

    def optimize(self,*args,**kwargs):
        # Legacy keyframes retained their radius maps on GPU.
        for frame in self.keyframe_dict:
            frame['dynamic_r_query'] = frame['dynamic_r_query'].to(self.device)
        saved = self.decoders, self.renderer, self.visualizer.renderer
        self.decoders, self.renderer, self.visualizer.renderer = net, renderer, renderer
        try:
            result = old_mapper.Mapper.optimize_map(self,*args,**kwargs)
            self.npc_geo_feats = self.npc.get_geo_feats()
            self.npc_col_feats = self.npc.get_col_feats()
            print('Reference mapping:',self.runs[-1],flush=True)
            return result
        finally:
            self.decoders, self.renderer, self.visualizer.renderer = saved
    mapper.optimize_map = MethodType(optimize,mapper)


if __name__=='__main__':
    NPMVSLAM.__init__ = reference_init
    sys.argv = [__file__, 'configs/Replica/room0.yaml','--frames','26','--no-refine',
                '--mesh','--no-mesh-eval','--neighbor-cache-mb','0']
    main()
