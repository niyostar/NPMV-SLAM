# Modified for npmvslam. See NOTICE for attribution and changes.
"""PyTorch storage + native CUDA search on the active stream, without CUDA IPC."""
import ctypes as C
import math
from pathlib import Path

import torch


def _load(filename='point_grid.dll'):
    native = Path(__file__).resolve().parents[2] / 'native' / filename
    dll = C.CDLL(str(native))
    ptr, integer, scalar = C.c_void_p, C.c_int, C.c_float
    dll.build_grid.argtypes = [ptr, integer, scalar, integer, ptr, ptr, ptr]
    dll.radius_knn.argtypes = [ptr, integer, ptr, ptr, scalar, integer, ptr, integer,
                               ptr, scalar, ptr, ptr, ptr]
    dll.build_grid.restype = dll.radius_knn.restype = integer
    return dll


def _check(error):
    if error:
        raise RuntimeError(f'point_grid CUDA error {error}')


class CudaGrid:
    def __init__(self, device, cell_size):
        self.device = torch.device(device)
        if not (0.002 <= cell_size <= 1000 and math.isfinite(cell_size)):
            raise ValueError('Invalid grid cell size')
        self.scale = 1. / cell_size
        self.dll = _load()
        self.surface_dll = None
        self.ntotal = 0
        self.is_trained = False

    def train(self, points):
        # Spatial cells are fixed in world space, so there are no centroids.
        self.is_trained = True

    @torch.no_grad()
    def rebuild(self, points):
        if points.ndim != 2 or points.shape[1] != 3 or len(points) >= (1<<29):
            raise ValueError('Expected N x 3 point coordinates')
        with torch.cuda.device(self.device):
            self.points = points.detach().to(device=self.device,dtype=torch.float32).contiguous()
            self.ntotal = len(self.points)
            buckets = 1 << max(12, (2*self.ntotal-1).bit_length())
            self.heads = torch.full((buckets,), -1, device=self.device, dtype=torch.int32)
            self.nodes = torch.empty((self.ntotal, 4), device=self.device, dtype=torch.int32)
            self.mask = buckets-1
            _check(self.dll.build_grid(self.points.data_ptr(), self.ntotal, self.scale,
                                       self.mask, self.heads.data_ptr(), self.nodes.data_ptr(),
                                       torch.cuda.current_stream().cuda_stream))
            self.is_trained = self.ntotal > 0

    def add(self, points):
        # Compatibility with the checkpoint mesh loader.
        self.rebuild(torch.cat((self.points, points)) if self.ntotal else points)

    @torch.no_grad()
    def search(self, pos, k, radius, dynamic_radius=None, *, shared_ray=False):
        if not 1 <= k <= 8:
            raise ValueError('The compiled CUDA grid supports 1..8 neighbors')
        if pos.ndim != 2 or pos.size(1) != 3 or len(pos) >= (1<<29):
            raise ValueError('Expected M x 3 query positions')
        if not self.ntotal:
            raise RuntimeError('Cannot query an empty map')
        with torch.cuda.device(self.device):
            q = pos.detach().to(device=self.device,dtype=torch.float32).contiguous()
            radii = None
            if dynamic_radius is not None:
                if dynamic_radius.numel() != len(q):
                    raise ValueError('Expected a radius per query point')
                radii = dynamic_radius.to(device=self.device,dtype=torch.float32).contiguous()
            d = torch.empty((len(q),8), device=self.device,dtype=torch.float32)
            ids = torch.empty((len(q),8), device=self.device,dtype=torch.long)
            search = self.dll.radius_knn
            if shared_ray and len(q) % 5 == 0:
                if self.surface_dll is None:
                    self.surface_dll = _load('surface_grid.dll')
                    self.surface_dll.surface_knn.argtypes = search.argtypes
                    self.surface_dll.surface_knn.restype = search.restype
                search = self.surface_dll.surface_knn
            _check(search(
                self.points.data_ptr(), self.ntotal, self.heads.data_ptr(), self.nodes.data_ptr(),
                self.scale, self.mask, q.data_ptr(), len(q),
                None if radii is None else radii.data_ptr(), radius, d.data_ptr(), ids.data_ptr(),
                torch.cuda.current_stream().cuda_stream))
            return d[:, :k], ids[:, :k]

