"""Compare shared ray search with the original operator on a trusted room0 map."""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from npmvslam import config
from npmvslam.mapping.cloud import NeuralPointCloud
from npmvslam.networks.models.decoder import _query_neighbors


def main():
    torch.manual_seed(1219)
    cfg = config.load_config('configs/experiments/room0_hashpoint.yaml', 'configs/defaults.yaml')
    assert cfg['rendering']['hashpoint_shared_ray']
    npc = NeuralPointCloud(cfg)
    state = torch.load(Path(sys.argv[1]), mmap=True, weights_only=False, map_location='cpu')
    cloud = torch.as_tensor(state['cloud_pos'], device='cuda', dtype=torch.float32)
    npc.index.rebuild(cloud)
    centers = cloud[torch.randint(len(cloud), (5000,), device='cuda')]
    origin = state['estimate_c2w_list'][0, :3, 3].cuda()
    depths = torch.linspace(.98, 1.02, 5, device='cuda')
    points = (origin + (centers[:, None] - origin) * depths[None, :, None]).reshape(-1, 3)
    points += .002 * torch.randn_like(points)
    radii = (.04 + .06 * torch.rand(5000, device='cuda')).repeat_interleave(5)

    def search(shared, q=points, r=radii):
        return npc.index.search(q, 8, .08, r, shared_ray=shared)

    special = points[:25].clone()
    special[0] = float('nan')
    special[5] += 5
    special[10:15] = 100
    varied = radii[:25].clone()
    varied[15] = .4
    varied[16] = -1
    for q, r in [(points, radii), (points, None), (special, varied), (points[:7], None)]:
        expected = search(False, q, r)
        actual = search(True, q, r)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    decoder = SimpleNamespace(use_dynamic_radius=True, min_nn_num=2, weighting='distance')
    features = torch.randn(len(cloud), 4, device='cuda', requires_grad=True)
    def interpolate(shared):
        q = points.detach().requires_grad_()
        ids, weights, mask = _query_neighbors(decoder, npc, q, True, cloud, radii, shared_ray=shared)
        values = (features[ids] * weights).sum(1)
        gradients = torch.autograd.grad(values.square().mean(), (q, features))
        return values, mask, *gradients

    for a, b in zip(interpolate(True), interpolate(False)):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)
    print('PASS exact ids/distances, interpolation, masks, position and feature gradients')
    for shared in (False, True):
        for _ in range(20):
            search(shared)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(200):
            search(shared)
        end.record()
        end.synchronize()
        print('shared', shared, 'ms/query batch', start.elapsed_time(end) / 200)


if __name__ == '__main__':
    main()
