# Modified for npmvslam. See NOTICE for attribution and changes.
"""Check the real Windows HashGrid, feature/pose gradients and CUDA KNN."""
from pathlib import Path
import sys, os
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
os.chdir(root)
import torch
from npmvslam.cuda.grid import CudaGrid
from npmvslam import config
import tinycudann as tcnn


def compare(grid, cloud, queries, radius):
    dynamic = radius if torch.is_tensor(radius) else None
    d, i = grid.search(queries, 8, .16 if dynamic is not None else radius, dynamic)
    cutoff = dynamic[:,None]**2 if dynamic is not None else radius**2
    expected = (cloud[None,:,:]-queries[:,None,:]).square().sum(-1)
    ref, ref_ids = torch.topk(expected, 8, dim=1, largest=False)
    observed = d < cutoff
    target = ref < cutoff
    assert torch.equal(observed, target)
    torch.testing.assert_close(d[observed],ref[target],rtol=3e-6,atol=1e-7)
    reference_id_dists = expected.gather(1, i.clamp_min(0))
    torch.testing.assert_close(reference_id_dists[observed],ref[target],rtol=3e-6,atol=1e-7)
    ordered = torch.sort(i.masked_fill(~observed, -1),dim=1).values
    assert not ((ordered[:,1:] == ordered[:,:-1]) & (ordered[:,1:] >= 0)).any()
    return queries.shape[0]


def main():
    device='cuda:0'
    torch.manual_seed(1219)
    print('GPU',torch.cuda.get_device_name(),torch.cuda.get_device_capability())
    print('PyTorch',torch.__version__,'tinycudann',tcnn.__file__)
    grid=CudaGrid(device,.08)
    cloud=torch.rand(8192,3,device=device)*2-1
    queries=torch.cat([cloud[0:12],torch.randn(350,3,device=device)*.6,
                       torch.full((1,3),25.,device=device)])
    count=0
    for size in (32,8192):
        grid.rebuild(cloud[:size])
        for radius in (.08,.16,.5,torch.rand(len(queries),device=device,dtype=torch.double)*.16):
            count+=compare(grid,cloud[:size],queries,radius)
    grid.rebuild(torch.zeros(12,3,device=device))
    d,i=grid.search(torch.zeros(1,3,device=device),8,.08)
    assert torch.equal(i[0],torch.arange(8,device=device)) and (d==0).all()
    print('PASS CUDA radius KNN vs brute force, queries',count,'plus a tied-distance case')
    cfg=config.load_config('configs/TUM_RGBD/freiburg1_desk.yaml','configs/defaults.yaml')
    model=config.get_model(cfg).to(device)
    enc=model.color_decoder.embedder
    xyz=torch.rand((4096,3),device=device,requires_grad=True)
    y=enc(xyz)
    y.sum().backward()
    for g in [xyz.grad,enc.xyz_encoder.params.grad]:
        assert g is not None and torch.isfinite(g).all() and g.abs().max()>0
    print('PASS HashGrid',tuple(y.shape),'parameter and coordinate gradients',float(enc.xyz_encoder.params.grad.norm()),float(xyz.grad.norm()))


def check_features():
    from npmvslam.mapping.window import LocalFeatures
    from npmvslam.cuda.features import can_gather
    torch.manual_seed(1219)
    for n,n_local in [(250,13),(20000,13000),(1024,1024)]:
        base = torch.randn(n,32,device='cuda')
        local = torch.randn(n_local,32,device='cuda',requires_grad=True)
        lookup = torch.full((n,),-1,dtype=torch.long,device='cuda')
        lookup[torch.randperm(n,device='cuda')[:n_local]] = torch.arange(n_local,device='cuda')
        ids = torch.randint(n,(25000,8),device='cuda')
        ids[:9000,:] = -1
        ids[9000:9005,0] = 0
        assert can_gather(base,local,lookup,ids)
        expected = LocalFeatures(base,local,lookup,use_cuda=False)[ids]
        actual = LocalFeatures(base,local,lookup,use_cuda=True)[ids]
        assert torch.equal(actual, expected)
        grad = torch.randn_like(actual)
        grad[ids<0] = 0.
        x,y = (torch.autograd.grad(out,local,grad)[0] for out in (expected,actual))
        torch.testing.assert_close(x,y,atol=2e-4,rtol=5e-5)
    print('PASS local features and gradients vs PyTorch for 600000 neighbor slots')


if __name__=='__main__':
    main()
    check_features()

