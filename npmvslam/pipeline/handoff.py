# Modified for npmvslam. See NOTICE for attribution and changes.
"""Sequential frame handoff for a single GPU, without manager proxies."""
import random
from typing import NamedTuple, Optional

import numpy as np
import torch


class TrackedFrame(NamedTuple):
    idx: torch.Tensor
    color: torch.Tensor
    depth: torch.Tensor
    gt_c2w: torch.Tensor
    radius_add: Optional[torch.Tensor]
    radius_query: Optional[torch.Tensor]


def use_local_map(cfg):
    mode = cfg['mapping'].get('execution', 'auto')
    if mode not in ('auto', 'local', 'manager'):
        raise ValueError('mapping.execution must be auto, local or manager')
    # Each worker initializes its own W&B run in the multiprocess path.
    supported = (not cfg['wandb'] and
                 torch.device(cfg['tracking']['device']) == torch.device(cfg['mapping']['device']))
    if mode == 'local' and not supported:
        raise ValueError('Local execution needs matching devices and --no_wandb')
    return mode == 'local' or (mode == 'auto' and supported)


def _capture(device):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def _restore(state, device):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)


def isolated_tracking(frames, device):
    """Preserve separate sampling streams across tracker/mapper handoffs."""
    device = torch.device(device)
    tracker_state = None
    source = iter(frames)
    while True:
        mapper_state = _capture(device)
        try:
            if tracker_state is not None:
                _restore(tracker_state, device)
            frame = next(source, None)
            tracker_state = _capture(device)
        finally:
            _restore(mapper_state, device)
        if frame is None:
            return
        yield frame

