"""Compute per-pixel radii from RGB without a per-frame disk cache."""
import torch
import numpy as np
from scipy.interpolate import interp1d
from skimage.color import rgb2gray
from skimage import filters


def frame_radii(gt_color, params, *, query_only=False):
    ratio = params.radius_query_ratio
    intensity = rgb2gray(gt_color.cpu().numpy())
    grad_y = filters.sobel_h(intensity)
    grad_x = filters.sobel_v(intensity)
    color_grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    color_grad_mag = np.clip(
        color_grad_mag, 0.0, params.color_grad_threshold)
    fn_map_r_add = interp1d([0, 0.01, params.color_grad_threshold], [
                            params.radius_add_max, params.radius_add_max, params.radius_add_min])
    fn_map_r_query = interp1d([0, 0.01, params.color_grad_threshold], [
                              ratio*params.radius_add_max, ratio*params.radius_add_max, ratio*params.radius_add_min])
    query = torch.from_numpy(fn_map_r_query(color_grad_mag)).to(params.device)
    if query_only:
        return query
    return torch.from_numpy(fn_map_r_add(color_grad_mag)).to(params.device), query
