"""Early exit for small, stable corrections to the motion prediction."""
import math

import torch
from torch.nn.functional import normalize


def stable_pose(prediction, samples):
    """Return a ten-step mean pose, or None to continue the regular optimizer.

    Inputs are [qw, qx, qy, qz, x, y, z] with translations in metres.
    Compare consecutive five-step averages to avoid reacting to one noisy ray batch.
    """
    quats = normalize(samples[:, :4], dim=1)
    signs = torch.where(quats @ prediction[:4] < 0, -1., 1.)
    aligned = torch.cat((quats * signs[:, None], samples[:, 4:]), dim=1)
    first, last = aligned.reshape(2, 5, 7).mean(dim=1).unbind()
    mean = (first + last) * .5

    def close(a, b, metres, degrees):
        qa, qb = normalize(torch.stack((a[:4], b[:4])), dim=1).unbind()
        # Chord distance avoids acos near one in float32.
        return ((a[4:] - b[4:]).norm() <= metres) & (
            (qa - qb).norm() <= 2 * math.sin(math.radians(degrees) / 4))

    if (close(first, last, .0025, .07) & close(prediction, mean, .005, .16)).item():
        return torch.cat((normalize(mean[:4], dim=0), mean[4:]))
    return None
