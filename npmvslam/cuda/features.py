# Modified for npmvslam. See NOTICE for attribution and changes.
"""Single-pass feature selection and local-only gradient accumulation on CUDA."""
import ctypes as C
from pathlib import Path
import torch
from torch.autograd.function import once_differentiable

_path = Path(__file__).resolve().parents[2] / 'native' / 'gather.dll'
_dll = C.CDLL(str(_path))
_call = _dll.local_gather
_call.argtypes = [C.c_int] + [C.c_void_p]*4 + [C.c_int]*3 + [C.c_void_p]*2
_call.restype = C.c_int


def _launch(backward, values, local, lookup, ids, n_local, result):
    with torch.cuda.device(ids.device):
        code = _call(int(backward), values.data_ptr(), None if local is None else local.data_ptr(),
                     lookup.data_ptr(), ids.data_ptr(), lookup.numel(), n_local, ids.numel(),
                     result.data_ptr(), torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f'Feature gather CUDA error {code}')


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, local, lookup, ids):
        ctx.save_for_backward(lookup, ids)
        ctx.n_local = local.size(0)
        out = local.new_empty((*ids.shape, 32))
        _launch(False, base, local, lookup, ids, ctx.n_local, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        lookup, ids = ctx.saved_tensors
        grad_local = grad_output.new_zeros((ctx.n_local, 32))
        _launch(True, grad_output.contiguous(), None, lookup, ids, ctx.n_local, grad_local)
        return None, grad_local, None, None


def can_gather(base, local, lookup, ids):
    return (base.is_cuda and base.device == local.device == lookup.device == ids.device
            and base.dtype == local.dtype == torch.float32
            and lookup.dtype == ids.dtype == torch.int64
            and base.ndim == local.ndim == 2 and base.size(1) == local.size(1) == 32
            and lookup.ndim == 1 and lookup.numel() == len(base)
            and 0 < len(local) <= len(base) < 2**31 and ids.numel() < 2**26
            and all(x.is_contiguous() for x in (base, local, lookup, ids))
            and not torch.are_deterministic_algorithms_enabled())


def gather(base, local, lookup, ids):
    if not can_gather(base, local, lookup, ids):
        raise ValueError('Expected contiguous CUDA tensors and 32-channel features')
    return _Gather.apply(base, local, lookup, ids)
