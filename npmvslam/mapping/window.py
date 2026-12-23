# Modified for npmvslam. See NOTICE for attribution and changes.
"""Temporary GPU data for one optimization window."""
import torch


class MappingWindow:
    def __init__(self, frames, samples, device):
        # Allocate once, without stacking an extra copy of all the images on CUDA.
        n = len(frames)
        h, w = frames[0]['depth'].shape
        self.shape = (n, h, w)
        self.samples = samples
        self.table = None
        self.verified = False
        self.sampled_ids = None
        self.frame_ids = torch.arange(n, device=device).repeat_interleave(samples)
        self.depth = torch.empty((n, h, w), device=device)
        self.color = torch.empty((n, h, w, 3), device=device)
        radius = frames[0].get('dynamic_r_query')
        self.radius = None if radius is None else torch.empty_like(
            self.depth, dtype=radius.dtype)
        for i, frame in enumerate(frames):
            self.depth[i].copy_(frame['depth'])
            self.color[i].copy_(frame['color'])
            if self.radius is not None:
                self.radius[i].copy_(frame['dynamic_r_query'])
        self.poses = torch.stack([f['est_c2w'][:3].to(device) for f in frames])

    def sample(self, fx, fy, cx, cy, poses=None):
        if poses is not None and self.table is not None:
            raise ValueError('A fixed-pose neighbor table cannot be used during BA')
        # Separate draws preserve the per-frame random stream of get_samples.
        n, h, w = self.shape
        pixels = torch.cat([torch.randint(h*w, (self.samples,), device=self.depth.device)
                            for _ in range(n)])
        flat = self.frame_ids * (h*w) + pixels
        depth = self.depth.view(-1)[flat]
        valid = (depth > 0) & torch.isfinite(depth)
        positive = depth[valid]
        if positive.numel() == 0:
            return None
        limit = torch.minimum(10 * positive.median(), 1.2 * positive.max())
        keep = (valid & (depth <= limit)).nonzero().flatten()
        rows, pixels, flat = self.frame_ids[keep], pixels[keep], flat[keep]
        self.sampled_ids = flat
        rays_o, rays_d = self._rays(rows, pixels, fx, fy, cx, cy, poses)
        radii = self.radius.view(-1)[flat] if self.radius is not None else None
        return (rays_o, rays_d, depth[keep], self.color.view(-1, 3)[flat], radii, rows)

    def _rays(self, rows, pixels, fx, fy, cx, cy, poses=None):
        w = self.shape[2]
        x = (pixels % w).float()
        y = torch.div(pixels, w, rounding_mode='floor').float()
        dirs = torch.stack(((x-cx)/fx, -(y-cy)/fy, -torch.ones_like(x)), -1)
        camera = (self.poses if poses is None else poses)[rows]
        rays_d = (dirs[:, None, :] * camera[:, :, :3]).sum(-1)
        return camera[:, :, 3].float(), rays_d.float()

    @torch.no_grad()
    def prepare_neighbors(self, npc, model, renderer, intrinsics, steps, budget_mb):
        """Build at most one table for a fixed set of poses, depths, radii and points.

        Index by (window row, pixel, surface sample). Features and learnable
        embeddings always come from the current training iteration.
        """
        n, h, w = self.shape
        count = n*h*w
        samples, k = renderer.N_surface, npc.nn_num
        # Full precision int64 indices + float32 weights + bool validity.
        size = count * samples * (12*k + 1)
        # Split renders can change the numerical behavior of a live search.
        if n * self.samples * samples > renderer.points_batch_size:
            return 0
        if size > budget_mb * 2**20 or steps * self.samples < 2*h*w:
            return 0
        device = self.depth.device
        if device.type == 'cuda' and torch.cuda.mem_get_info(device)[0] < size + 1024**3:
            return 0
        try:
            ids = torch.empty((count, samples, k), dtype=torch.long, device=device)
            weights = torch.empty((count, samples, k), dtype=torch.float32, device=device)
            valid = torch.empty((count, samples), dtype=torch.bool, device=device)
        except RuntimeError as exc:
            if 'out of memory' in str(exc).lower():
                return 0
            raise

        # Use training-sized batches: search kernels can order ties differently
        # at different sizes. Overlap the last chunk instead of shrinking it.
        # Invalid pixels cannot be drawn by sample(), so use a finite placeholder.
        chunk = min(n * self.samples, max(1, 65000 // samples))
        for offset in range(0, count, chunk):
            end = min(offset + chunk, count)
            start = max(0, end - chunk)
            flat = torch.arange(start, end, device=device)
            rows = torch.div(flat, h*w, rounding_mode='floor')
            origins, dirs = self._rays(rows, flat % (h*w), *intrinsics)
            depth = self.depth.view(-1)[start:end]
            depth = torch.where(torch.isfinite(depth) & (depth > 0), depth, 0.)
            radius = None if self.radius is None else self.radius.view(-1)[start:end]
            i, weight, mask = self._query(npc, model, renderer, origins, dirs, depth, radius)
            ids[start:end] = i.view(-1, samples, k)
            weights[start:end] = weight.view(-1, samples, k)
            valid[start:end] = mask.view(-1, samples)
        self.table = ids, weights, valid
        return size

    @staticmethod
    def _query(npc, model, renderer, origins, dirs, depth, radius):
        z = renderer.surface_depths(depth)
        points = origins[:, None, :] + dirs[:, None, :] * z[:, :, None]
        if radius is not None:
            radius = radius[:, None].repeat_interleave(renderer.N_surface, dim=0)
        return model.static_neighbors(npc, points.reshape(-1, 3), radius)

    @torch.no_grad()
    def cached_neighbors(self, batch, npc, model, renderer):
        if self.table is None:
            return None
        ids, weights, valid = self.table
        flat = self.sampled_ids
        k = ids.shape[-1]
        cached = (ids[flat].view(-1, k), weights[flat].view(-1, k, 1),
                  valid[flat].reshape(-1))
        if not self.verified:
            origins, dirs, depth, _, radius, _ = batch
            live = self._query(npc, model, renderer, origins, dirs, depth, radius)
            if not all(torch.equal(a, b) for a, b in zip(cached, live)):
                print('Neighbor table mismatch on first batch. Using live search for this window.')
                self.table = None
                return live
            self.verified = True
            print('Neighbor table validated against first training batch.')
        return cached


class LocalFeatures:
    """Gather trainable local features and read-only features outside the frustum."""
    def __init__(self, base, local, lookup, use_cuda=True):
        self.use_cuda = use_cuda
        self.base = base.detach()
        self.local = local
        self.lookup = lookup

    def __getitem__(self, indices):
        if self.use_cuda:
            from npmvslam.cuda.features import can_gather, gather
            if can_gather(self.base, self.local, self.lookup, indices):
                return gather(self.base, self.local, self.lookup, indices)
        if not self.local.shape[0]:
            return self.base[indices] + self.local.sum() * 0
        loc = self.lookup[indices]
        return torch.where((loc >= 0).unsqueeze(-1),
                           self.local[loc.clamp_min(0)], self.base[indices])



