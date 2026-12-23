# Modified for npmvslam. See NOTICE for attribution and changes.
import os
import sys
import json
from copy import copy
import shutil
import traceback
import subprocess
import time
import cv2
import numpy as np
import torch

from ast import literal_eval
from colorama import Fore, Style
from torch.autograd import Variable

from npmvslam.common import (get_camera_from_tensor, get_samples, get_samples_with_pixel_grad,
                        get_tensor_from_camera, setup_seed, random_select)
from npmvslam.mapping.window import LocalFeatures, MappingWindow
from npmvslam.data.datasets import get_dataset
from npmvslam.io.visualizer import Visualizer
from npmvslam.io.checkpoints import Logger

from skimage.color import rgb2gray
from skimage import filters
from npmvslam.data.radii import frame_radii



class Mapper(object):
    """
    Mapper thread.

    """

    def __init__(self, cfg, args, slam):

        self.cfg = cfg
        self.args = args
        self.idx = slam.idx
        self.output = slam.output
        self.verbose = slam.verbose
        self.ckptsdir = slam.ckptsdir
        self.local_map = slam.local_map
        self.renderer = copy(slam.renderer)
        self.renderer.sigmoid_coefficient = cfg['rendering']['sigmoid_coef_mapper']
        self.npc = slam.npc
        self.low_gpu_mem = slam.low_gpu_mem
        self.mapping_idx = slam.mapping_idx
        self.decoders = slam.shared_decoders
        self.estimate_c2w_list = slam.estimate_c2w_list
        self.gt_c2w_list = slam.gt_c2w_list
        self.exposure_feat_shared = slam.exposure_feat
        self.exposure_feat = self.exposure_feat_shared[0].clone(
        ).requires_grad_()

        self.wandb = cfg['wandb']
        self.gt_camera = cfg['tracking']['gt_camera']
        self.project_name = cfg['project_name']
        self.use_dynamic_radius = cfg['use_dynamic_radius']
        self.dynamic_r_add, self.dynamic_r_query = None, None
        self.encode_exposure = cfg['model']['encode_exposure']

        self.radius_add_max = cfg['pointcloud']['radius_add_max']
        self.radius_add_min = cfg['pointcloud']['radius_add_min']
        self.radius_query_ratio = cfg['pointcloud']['radius_query_ratio']
        self.color_grad_threshold = cfg['pointcloud']['color_grad_threshold']
        self.eval_img = cfg['rendering']['eval_img']

        self.device = cfg['mapping']['device']
        self.fix_geo_decoder = cfg['mapping']['fix_geo_decoder']
        self.fix_color_decoder = cfg['mapping']['fix_color_decoder']
        self.eval_rec = cfg['meshing']['eval_rec']
        self.BA = False
        self.BA_cam_lr = cfg['mapping']['BA_cam_lr']
        self.ckpt_freq = cfg['mapping']['ckpt_freq']
        self.mapping_pixels = cfg['mapping']['pixels']
        self.pixels_adding = cfg['mapping']['pixels_adding']
        self.pixels_based_on_color_grad = cfg['mapping']['pixels_based_on_color_grad']
        self.num_joint_iters = cfg['mapping']['iters']
        self.geo_iter_first = cfg['mapping']['geo_iter_first']
        self.iters_first = cfg['mapping']['iters_first']
        self.every_frame = cfg['mapping']['every_frame']
        self.w_color_loss = cfg['mapping']['w_color_loss']
        self.keyframe_every = cfg['mapping']['keyframe_every']
        self.geo_iter_ratio = cfg['mapping']['geo_iter_ratio']
        self.vis_inside = cfg['mapping']['vis_inside']
        self.mapping_window_size = cfg['mapping']['mapping_window_size']
        self.frustum_feature_selection = cfg['mapping']['frustum_feature_selection']
        self.keyframe_selection_method = cfg['mapping']['keyframe_selection_method']
        self.save_selected_keyframes_info = cfg['mapping']['save_selected_keyframes_info']
        self.frustum_edge = cfg['mapping']['frustum_edge']
        self.save_ckpts = cfg['mapping']['save_ckpts']
        self.crop_edge = 0 if cfg['cam']['crop_edge'] is None else cfg['cam']['crop_edge']
        self.save_rendered_image = cfg['mapping']['save_rendered_image']
        self.min_iter_ratio = cfg['mapping']['min_iter_ratio']
        self.lazy_start = cfg['mapping']['lazy_start']

        if self.save_selected_keyframes_info:
            self.selected_keyframes = {}

        self.keyframe_dict = []
        self.keyframe_list = []
        self.frame_reader = slam.frame_reader if self.local_map else get_dataset(
            cfg, args, device=self.device)
        self.n_img = len(self.frame_reader)
        self.color_refine = cfg['mapping']['color_refine'] and self.n_img > 1
        self.logger = Logger(cfg, args, self)
        self.visualizer = Visualizer(freq=cfg['mapping']['vis_freq'], inside_freq=cfg['mapping']['vis_inside_freq'],
                                     vis_dir=os.path.join(self.output, 'mapping_vis'), renderer=self.renderer,
                                     verbose=self.verbose, device=self.device, wandb=self.wandb,
                                     vis_inside=self.vis_inside, total_iters=self.num_joint_iters,
                                     img_dir=os.path.join(self.output, 'rendered_image'))
        self.H, self.W, self.fx, self.fy, self.cx, self.cy = slam.H, slam.W, slam.fx, slam.fy, slam.cx, slam.cy
        self.runs = []
        self.npc_geo_feats = None
        self.npc_col_feats = None

    def set_pipe(self, pipe):
        self.pipe = pipe

    def get_mask_from_c2w(self, c2w, depth_np, points):
        """
        Frustum feature selection based on current camera pose and depth image.
        Args:
            c2w (tensor): camera pose of current frame.
            depth_np (numpy.array): depth image of current frame. for each (x,y)<->(width,height)

        Returns:
            mask (tensor): mask for selected optimizable feature.
        """
        #该函数通过当前相机的位姿（c2w）和深度图（depth_np），筛选神经点云中位于相机视锥体内且与深度图观测一致的点，生成掩码用于后续优化。

        H, W, fx, fy, cx, cy, = self.H, self.W, self.fx, self.fy, self.cx, self.cy
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        """"
        H, W: 图像高度和宽度（像素）。
        fx, fy, cx, cy: 相机内参（焦距和光心）。
        points: 神经点云坐标，形状为(N, 3)，其中N为点云数量
        """
        c2w = c2w.cpu().numpy()
        w2c = np.linalg.inv(c2w)
        ones = np.ones_like(points[:, 0]).reshape(-1, 1)
        homo_vertices = np.concatenate(
            [points, ones], axis=1).reshape(-1, 4, 1)
        cam_cord_homo = w2c@homo_vertices
        cam_cord = cam_cord_homo[:, :3]
        """
        将 c2w（相机到世界变换矩阵）转换为世界到相机的逆矩阵 w2c。
        将点云转换为齐次坐标 homo_vertices（形状 (N, 4, 1)）。
        通过 w2c 将世界坐标点变换到相机坐标系 cam_cord（形状 (N, 3)）。
        """
        K = np.array([[fx, .0, cx], [.0, fy, cy], [.0, .0, 1.0]]).reshape(3, 3)
        # flip the x-axis such that the pixel space is u from the left to right, v top to bottom.
        # without the flipping of the x-axis, the image is assumed to be flipped horizontally.
        cam_cord[:, 0] *= -1 # 翻转x轴将 x 坐标取反，适配图像坐标系方向（例如OpenCV中x轴向右，y轴向下）。
        uv = K@cam_cord # 应用内参矩阵 通过内参矩阵 K 将相机坐标转换为图像坐标.uv：输出为形状 (N, 3)，包含未归一化的像素坐标和深度值。
        z = uv[:, -1:]+1e-5 # 防止除零
        uv = uv[:, :2]/z # 归一化像素坐标
        uv = uv.astype(np.float32)
        #x轴翻转：调整相机坐标系与图像坐标系方向（如OpenCV中x轴向右，y轴向下）
        remap_chunk = int(3e4)
        depths = []
        for i in range(0, uv.shape[0], remap_chunk):
            depths += [cv2.remap(depth_np,             #据输入的像素坐标 (u, v)，从深度图 depth_np 中插值获取对应位置的深度值。
                                 uv[i:i+remap_chunk, 0],
                                 uv[i:i+remap_chunk, 1],
                                 interpolation=cv2.INTER_LINEAR)[:, 0].reshape(-1, 1)]
        depths = np.concatenate(depths, axis=0)
        #根据归一化像素坐标 uv，从深度图 depth_np 中插值获取每个点对应的观测深度。

        edge = self.frustum_edge  # crop here on width and height
        mask = (uv[:, 0] < W-edge)*(uv[:, 0] > edge) * \
            (uv[:, 1] < H-edge)*(uv[:, 1] > edge)
        #功能：筛选投影到图像有效区域内的点。：结果,mask 为布尔数组，标记点是否在有效区域内。

        zero_mask = (depths == 0)
        depths[zero_mask] = np.max(depths)
        #将深度图中的无效值（0）替换为当前最大深度值。 深度图中0通常表示无效测量（如传感器噪声或遮挡），替换为最大值后，这些点在后续深度比较时会被排除。

        mask = mask & (0 <= -z[:, :, 0]) & (-z[:, :, 0] <= depths+0.5)#点在相机前方（相机坐标系中z轴向后，实际深度应为正数）,点深度不超过观测深度加0.5米的容差（补偿传感器噪声或配准误差）。
        mask = mask.reshape(-1)

        return np.flatnonzero(mask)

    def keyframe_selection_overlap(self, gt_color, gt_depth, c2w, keyframe_dict, k, N_samples=8, pixels=200):
        """
        Select overlapping keyframes to the current camera observation.

        Args:
            gt_color (tensor): ground truth color image of the current frame.
            gt_depth (tensor): ground truth depth image of the current frame.
            c2w (tensor): camera to world matrix (3*4 or 4*4 both fine).
            keyframe_dict (list): a list containing info for each keyframe.
            k (int): number of overlapping keyframes to select.
            N_samples (int, optional): number of samples/points per ray. Defaults to 16.
            pixels (int, optional): number of pixels to sparsely sample 
                from the image of the current camera. Defaults to 100.
        Returns:
            selected_keyframe_list (list): list of selected keyframe id.
        """
        #从关键帧字典 keyframe_dict 中选择与当前相机观测（gt_color, gt_depth）重叠区域最多的 k 个关键帧。通过将当前帧的 3D 点投影到各关键帧的相机坐标系，计算有效投影点的比例（percent_inside），并根据比例排序筛选关键帧。

        device = self.device
        H, W, fx, fy, cx, cy = self.H, self.W, self.fx, self.fy, self.cx, self.cy

        rays_o, rays_d, gt_depth, gt_color = get_samples(
            0, H, 0, W, pixels,
            fx, fy, cx, cy, c2w, gt_depth, gt_color, self.device, depth_filter=True)
        #从当前帧的 gt_color 和 gt_depth 中随机选择 pixels 个像素点，生成对应光线的原点 rays_o 和方向 rays_d。

        gt_depth = gt_depth.reshape(-1, 1)
        gt_depth = gt_depth.repeat(1, N_samples)
        t_vals = torch.linspace(0., 1., steps=N_samples).to(device)
        near = gt_depth*0.8
        far = gt_depth+0.5
        z_vals = near * (1.-t_vals) + far * (t_vals)
        #对每个采样点的深度值 gt_depth 进行扩展，生成 N_samples 个采样深度值 z_vals，通过线性插值在 [near, far] 区间内分布。

        pts = rays_o[..., None, :] + \
            rays_d[..., None, :] * z_vals[..., :, None]
        vertices = pts.reshape(-1, 3).cpu().numpy()
        #根据光线方程 pts = rays_o + rays_d * z_vals 生成 3D 点，并将结果转换为世界坐标系下的 vertices。
        list_keyframe = []

        for keyframeid, keyframe in enumerate(keyframe_dict):
            c2w = keyframe['est_c2w'].cpu().numpy()
            w2c = np.linalg.inv(c2w)
            #将世界坐标系下的 vertices 通过关键帧的 w2c 矩阵转换到关键帧相机坐标系。

            ones = np.ones_like(vertices[:, 0]).reshape(-1, 1)
            homo_vertices = np.concatenate(
                [vertices, ones], axis=1).reshape(-1, 4, 1)
            #homo_vertices	numpy.ndarray	(pixels*N_samples, 4, 1)	齐次坐标下的 3D 点（世界坐标系），添加齐次坐标维度。
            cam_cord_homo = w2c@homo_vertices
            #cam_cord_homo	numpy.ndarray	(pixels*N_samples, 4, 1)	3D 点转换到关键帧相机坐标系下的齐次坐标。
            cam_cord = cam_cord_homo[:, :3]
            #cam_cord	numpy.ndarray	(pixels*N_samples, 3)	非齐次坐标的 3D 点（关键帧相机坐标系）。
            K = np.array([[fx, .0, cx], [.0, fy, cy],
                         [.0, .0, 1.0]]).reshape(3, 3)
            # flip the x-axis such that the pixel space is u from the left to right, v top to bottom.
            # without the flipping of the x-axis, the image is assumed to be flipped horizontally.
            cam_cord[:, 0] *= -1
            uv = K@cam_cord
            z = uv[:, -1:]+1e-5 #z	numpy.ndarray	(pixels*N_samples, 1)	3D 点在关键帧相机坐标系下的深度值（cam_cord 的 z 坐标）。
            uv = uv[:, :2]/z #uv	numpy.ndarray	(pixels*N_samples, 2)	3D 点投影到关键帧图像平面的像素坐标。
            uv = uv.astype(np.float32)
            edge = 20 #edge	int	标量	图像边界的裁剪宽度（默认 20 像素）。
            mask = (uv[:, 0] < W-edge)*(uv[:, 0] > edge) * \
                (uv[:, 1] < H-edge)*(uv[:, 1] > edge)
            mask = mask & (z[:, :, 0] < 0)
            mask = mask.reshape(-1) #mask	numpy.ndarray	(pixels*N_samples,) (布尔)	标记哪些 3D 点满足投影条件（在图像内且深度有效）。
            percent_inside = mask.sum()/uv.shape[0] #percent_inside	float	标量	有效投影点的比例（mask.sum() / uv.shape[0]）。
            list_keyframe.append(
                {'id': keyframeid, 'percent_inside': percent_inside})

        list_keyframe = sorted(
            list_keyframe, key=lambda i: i['percent_inside'], reverse=True)
        #将 list_keyframe 中的关键帧按 percent_inside（重叠比例）从高到低排序。

        selected_keyframe_list = [dic['id']
                                  for dic in list_keyframe if dic['percent_inside'] > 0.00]
        #过滤掉 percent_inside <= 0.00 的关键帧，仅保留有效重叠的关键帧，并提取其 id

        selected_keyframe_list = list(np.random.permutation(
            np.array(selected_keyframe_list))[:k])
        #对筛选后的关键帧 ID 进行随机排列，然后选择前 k 个。

        return selected_keyframe_list

    def optimize_map(self, num_joint_iters, idx, cur_gt_color, cur_gt_depth, gt_cur_c2w,
                     keyframe_dict, keyframe_list, cur_c2w, color_refine=False):
        """
        Mapping iterations. Sample pixels from selected keyframes,
        then optimize scene representation and camera poses(if local BA enables).

        Args:
            num_joint_iters (int): number of mapping iterations.
            idx (int): the index of current frame
            cur_gt_color (tensor): gt_color image of the current camera.
            cur_gt_depth (tensor): gt_depth image of the current camera.
            gt_cur_c2w (tensor): groundtruth camera to world matrix corresponding to current frame.
            keyframe_dict (list): list of keyframes info dictionary.
            keyframe_list (list): list of keyframe index.
            cur_c2w (tensor): the estimated camera to world matrix of current frame. 
            color_refine (bool): whether to do color refinement (optimize color features with fixed color decoder).
        optimize_map 是 SLAM 系统中负责联合优化场景表示（神经点云）和相机位姿（若启用局部捆集调整 BA）的核心函数。其核心操作包括：

        关键帧选择：根据重叠比例或全局策略选择待优化的关键帧。

        光线采样与点云更新：从当前帧和关键帧中采样光线，向神经点云（NPC）中添加新点。

        联合优化：通过迭代优化几何和颜色特征、解码器参数及相机位姿（若启用 BA），最小化渲染深度和颜色与真实值的差异。

        可视化与结果保存：支持优化过程的可视化、点云保存及性能评估。

        Returns:
            cur_c2w/None (tensor/None): return the updated cur_c2w, return None if no BA
        """

        H, W, fx, fy, cx, cy = self.H, self.W, self.fx, self.fy, self.cx, self.cy
        npc = self.npc
        cfg = self.cfg
        device = self.device
        init = True if idx == 0 else False
        bottom = torch.tensor([0, 0, 0, 1.0], device=self.device).reshape(1, 4)

        if len(keyframe_dict) == 0:
            optimize_frame = []
        else:
            if self.keyframe_selection_method == 'global':
                num = self.mapping_window_size-2
                optimize_frame = random_select(len(self.keyframe_dict)-1, num) #操作：从所有历史关键帧中随机选择 num 个索引。假设 keyframe_dict 包含 5 个关键帧，num = 3，则可能选择 [0, 2, 3]。
            elif self.keyframe_selection_method == 'overlap':
                num = self.mapping_window_size-2
                optimize_frame = self.keyframe_selection_overlap(    #操作：根据当前帧与历史关键帧的重叠比例（percent_inside），选择重叠率最高的 num 个关键帧。
                    cur_gt_color, cur_gt_depth, cur_c2w, keyframe_dict[:-1], num)
        #keyframe_dict	存储所有关键帧信息的字典列表，每个元素包含 est_c2w, depth, color 等字段。
        #keyframe_list	存储关键帧索引的列表，按时间顺序记录（如 [0, 5, 8, 10]）。
        #mapping_window_size	优化窗口大小，决定参与优化的帧总数（包括历史关键帧、最新关键帧和当前帧）。

        #计算重叠率：对每个历史关键帧，计算其与当前帧的 3D 点投影重叠比例。
        #排序与筛选：按重叠率降序排序，选择前 num 个关键帧。
        #排除最新关键帧：keyframe_dict[:-1] 确保不包含最新关键帧（后续单独添加）。

        # optimize_frame 的最终结构,optimize_frame = [2, 5, 3, -1],2, 5：通过 global 或 overlap 方法选择的历史关键帧。
        # 3：最新关键帧（len(keyframe_list) - 1）。
        # -1：当前帧。

        # add the last keyframe and the current frame(use -1 to denote)
        oldest_frame = None
        if len(keyframe_list) > 0:
            optimize_frame = optimize_frame + [len(keyframe_list)-1]
            oldest_frame = min(optimize_frame)
        optimize_frame += [-1]


        if self.save_selected_keyframes_info:
            keyframes_info = []
            for id, frame in enumerate(optimize_frame):
                if frame != -1:
                    frame_idx = keyframe_list[frame]
                    tmp_gt_c2w = keyframe_dict[frame]['gt_c2w']
                    tmp_est_c2w = keyframe_dict[frame]['est_c2w']
                else:
                    frame_idx = idx
                    tmp_gt_c2w = gt_cur_c2w
                    tmp_est_c2w = cur_c2w
                keyframes_info.append(
                    {'idx': frame_idx, 'gt_c2w': tmp_gt_c2w, 'est_c2w': tmp_est_c2w})
            self.selected_keyframes[idx] = keyframes_info
            #目的：记录优化过程中使用的关键帧信息（真实和估计的位姿），用于后续分析或可视化。
            """
        keyframes_info = [
          {'idx': 0, 'gt_c2w': tensor(4x4), 'est_c2w': tensor(4x4)},
          {'idx': 3, 'gt_c2w': tensor(4x4), 'est_c2w': tensor(4x4)},
          {'idx': -1, 'gt_c2w': tensor(4x4), 'est_c2w': tensor(4x4)},  # 当前帧]
            """
        pixs_per_image = self.mapping_pixels//len(optimize_frame)
        #根据总采样像素数 mapping_pixels 和优化帧数 len(optimize_frame)，平均分配每帧采样数。
        #若 mapping_pixels=1000，optimize_frame 含 5 帧，则每帧采样 200 像素。

        decoders_para_list = []
        color_pcl_para = []
        geo_pcl_para = []
        gt_depth = cur_gt_depth.to(device)
        gt_color = cur_gt_color.to(device)

        if idx == 0:
            # 第一帧：根据深度中值调整点数
            add_pts_num = torch.clamp(self.pixels_adding * ((gt_depth.median()/2.5)**2),
                                      min=self.pixels_adding, max=self.pixels_adding*3).int().item()
            #初始帧场景不确定，根据深度中值动态调整新增点数（深场景需更多点），后续帧稳定。点数 = 基准值 * (深度中值 / 2.5)^2，限制在 [基准值, 3*基准值] 之间。
        else:
            add_pts_num = self.pixels_adding
        batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color, i, j = get_samples(
            0, H, 0, W, add_pts_num,
            fx, fy, cx, cy, cur_c2w, gt_depth, gt_color, self.device, depth_filter=True, return_index=True)
        #从当前帧的图像中选取若干像素点，生成对应的光线参数（起点、方向、深度、颜色等）。
        #参数名
        #	采样区域：图像全范围（从左上角 (0,0) 到右下角 (W,H)）。
        #	add_pts_num	需采样的像素数量（由动态公式计算或固定值）。
        #   fx, fy, cx, cy	相机内参：焦距和光心坐标。
        #   cur_c2w	    当前帧的相机到世界坐标变换矩阵。
        #   gt_depth	当前帧的真实/估计深度图。
        #   depth_filter	启用深度过滤，排除无效值（如深度为0或超出传感器范围）。此参数会过滤掉无效深度值（如 0 或超出传感器范围的异常值）
        #   return_index	返回采样像素的坐标 (i,j)，用于后续处理（如动态半径调整）。
        #输出变量
        #   batch_rays_o	光线起点（世界坐标系），形状为 (add_pts_num, 3)。
        #   batch_rays_d	光线方向（单位向量），形状为 (add_pts_num, 3)。
        #   batch_gt_depth	采样点的真实深度值，形状为 (add_pts_num,)。
        #   batch_gt_color	采样点的颜色值（RGB），形状为 (add_pts_num, 3)。
        #   i, j	采样像素的行列索引，形状均为 (add_pts_num,)。

        if not color_refine:
            #标志位控制是否启用颜色细化模块。当 color_refine=False 时，执行以下逻辑：
            frame_pts_add = 0
            #初始化当前帧新增神经点数量计数器。
            _ = self.npc.add_neural_points(batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color,
                                           dynamic_radius=self.dynamic_r_add[j, i] if self.use_dynamic_radius else None)
            print(f'{_} locations to add points.')
            frame_pts_add += _
            #将之前通过 get_samples 采样的光线数据（基于深度中值动态调整的点）添加到神经点云（npc）中。
            #batch_rays_o, batch_rays_d：光线起点和方向。
            #batch_gt_depth, batch_gt_color：采样点的深度和颜色。
            #dynamic_radius：动态半径参数（若启用），根据像素位置 (j,i) 调整点的覆盖范围，用于优化几何细节。

            if self.pixels_based_on_color_grad > 0:
            #IF需要基于颜色梯度采样
                batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color, i, j = get_samples_with_pixel_grad(
                    0, H, 0, W, self.pixels_based_on_color_grad,
                    H, W, fx, fy, cx, cy, cur_c2w, gt_depth, gt_color, self.device,
                    depth_filter=True, return_index=True)
                _ = self.npc.add_neural_points(batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color,
                                               is_pts_grad=True, dynamic_radius=self.dynamic_r_add[j, i] if self.use_dynamic_radius else None)
                print(f'{_} locations to add points based on pixel gradients.')
                frame_pts_add += _
            #从颜色梯度显著的区域（如物体边缘、纹理丰富区域）采样更多光线，提升细节重建质量。

        # clone all point feature from shared npc, (N_points, c_dim)
        npc_geo_feats = self.npc.get_geo_feats()    # 获取地理特征（几何编码）
        npc_col_feats = self.npc.get_col_feats()    # 获取颜色特征（外观编码）
        if self.local_map:
            self.cloud_pos_tensor = npc.cloud_pos_tensor()
            # The OpenCV frustum filter alone needs a CPU view of the positions.
            if self.frustum_feature_selection:
                positions = self.cloud_pos_tensor.cpu().numpy()
        else:
            positions = self.npc.cloud_pos_array()
            self.cloud_pos_tensor = torch.as_tensor(positions, device=device)
        if self.encode_exposure:
            self.exposure_feat = self.exposure_feat_shared[0].clone().requires_grad_()

        if self.frustum_feature_selection:
            indices = self.get_mask_from_c2w(cur_c2w, cur_gt_depth.cpu().numpy(), positions)
            ids = torch.as_tensor(indices, device=device, dtype=torch.long)
            lookup = torch.full((len(positions),), -1, dtype=torch.long, device=device)
            lookup[ids] = torch.arange(ids.numel(), device=device)
            geo_feats = npc_geo_feats.detach()[ids].requires_grad_()
            col_feats = npc_col_feats.detach()[ids].requires_grad_()
            fast_features = cfg['mapping'].get('cuda_features', True)
            render_geo = LocalFeatures(npc_geo_feats, geo_feats, lookup, fast_features)
            render_col = LocalFeatures(npc_col_feats, col_feats, lookup, fast_features)
        else:
            geo_feats = npc_geo_feats.detach().clone().requires_grad_()
            col_feats = npc_col_feats.detach().clone().requires_grad_()
            render_geo, render_col = geo_feats, col_feats
        geo_pcl_para, color_pcl_para = [geo_feats], [col_feats]

        # Excluding parameters from Adam alone does not stop autograd.
        # Feature and pose gradients must still flow through the fixed networks.
        for decoder, fixed in ((self.decoders.geo_decoder, self.fix_geo_decoder),
                               (self.decoders.color_decoder, self.fix_color_decoder)):
            if fixed:
                decoder.requires_grad_(False)
                decoder.zero_grad(set_to_none=True)

        if not self.fix_geo_decoder:
            decoders_para_list += list(
                self.decoders.geo_decoder.parameters())
        if not self.fix_color_decoder:
            decoders_para_list += list(
                self.decoders.color_decoder.parameters())
       #这段代码的作用是 根据配置标志（fix_geo_decoder 和 fix_color_decoder）动态控制是否将几何解码器（geo_decoder）和颜色解码器（color_decoder）的参数添加到优化器的参数列表中
        #冻结解码器参数：若标志为 True，解码器参数不参与优化（即梯度不更新）。
        #允许解码器训练：若标志为 False，解码器参数会被添加到优化器参数列表，参与反向传播和参数更新。

        if self.BA:
            camera_tensor_list = [] # 存储待优化的估计相机位姿（可训练张量）
            gt_camera_tensor_list = []  # 存储真实相机位姿（仅参考，不参与优化）
            for frame in optimize_frame:    # 遍历需要优化的帧
                # the oldest frame should be fixed to avoid drifting
                #  固定最旧帧的位姿，防止累积误差导致的漂移
                if frame != oldest_frame:
                    # 获取当前帧的估计和真实相机位姿
                    if frame != -1:
                        c2w = keyframe_dict[frame]['est_c2w']   # 估计的相机到世界坐标变换
                        gt_c2w = keyframe_dict[frame]['gt_c2w']  # 真实的相机到世界坐标变换
                    else:
                        c2w = cur_c2w   # 当前帧的估计位姿
                        gt_c2w = gt_cur_c2w # 当前帧的真实位姿
                    #  将位姿转换为张量并启用梯度
                    camera_tensor = get_tensor_from_camera(c2w)
                    camera_tensor = Variable(
                        camera_tensor.to(device), requires_grad=True)
                    camera_tensor_list.append(camera_tensor)
                    #  记录真实位姿（仅用于损失计算，不优化）
                    gt_camera_tensor = get_tensor_from_camera(gt_c2w)
                    gt_camera_tensor_list.append(gt_camera_tensor)

        optim_para_list = [{'params': decoders_para_list, 'lr': 0}, # 解码器参数（初始学习率 0）
                           {'params': geo_pcl_para, 'lr': 0}, # 几何点云参数（初始学习率 0）
                           {'params': color_pcl_para, 'lr': 0}] # 颜色点云参数（初始学习率 0）
        #参数组	学习率	说明
        #   decoders_para_list	0	解码器参数（几何/颜色解码器），可能后续通过其他逻辑动态调整学习率
        #   geo_pcl_para	0	几何点云特征（如点位置、法向量等）
        #   color_pcl_para	0	颜色点云特征（如RGB值、材质属性等）
        #   camera_tensor_list	0	BA优化的相机位姿参数（仅在 self.BA=True 时添加）
        #   self.exposure_feat	0.001	曝光相关特征（如光照系数），在 self.encode_exposure=True 时优化

        if self.BA:
            optim_para_list.append({'params': camera_tensor_list, 'lr': 0}) # BA参数（初始学习率 0）
        if self.encode_exposure:
            optim_para_list.append(
                {'params': self.exposure_feat, 'lr': 0.001}) # 曝光参数（学习率 0.001）
        optimizer = torch.optim.Adam(optim_para_list) # 使用Adam优化器，参数列表包含上述分组

        if idx > 0 and not color_refine and cfg['mapping'].get('adaptive_iters', True):
            num_joint_iters = np.clip(int(num_joint_iters*frame_pts_add/300)    # 根据新增点云数缩放迭代次数
                                      , int( self.min_iter_ratio*num_joint_iters),   # 最小迭代次数（避免过少）
                                      2*num_joint_iters)      # 最大迭代次数（避免过多）

        #   color_refine	是否启用颜色精优化（若未启用，则动态调整迭代次数）
        #   frame_pts_add	当前帧新增的点云数量
        #   self.min_iter_ratio	最小迭代次数比例（例如 0.5 表示至少保留原迭代次数的 50%）

        current = dict(depth=gt_depth, color=gt_color, est_c2w=cur_c2w,
                       dynamic_r_query=self.dynamic_r_query, exposure_feat=self.exposure_feat)
        frames = [current if f == -1 else keyframe_dict[f] for f in optimize_frame]
        window = MappingWindow(frames, pixs_per_image, device)
        if self.encode_exposure:
            exposures = [f['exposure_feat'].to(device) for f in frames]

        # One synchronization at each stage boundary gives meaningful wall times.
        def stage_time():
            if torch.device(device).type == 'cuda':
                torch.cuda.synchronize(device)
            return time.perf_counter()

        budget = cfg['mapping'].get('neighbor_cache_mb', 0)
        size, build_seconds = 0, 0.
        if self.local_map and not self.BA and budget > 0:
            cache_start = stage_time()
            size = window.prepare_neighbors(npc, self.decoders, self.renderer,
                                            (fx, fy, cx, cy), num_joint_iters, budget)
            if size:
                build_seconds = stage_time()-cache_start
                print(f'Neighbor table {size/2**20:.2f} MiB, build {build_seconds:.3f}s')
        profile = cfg['mapping'].get('profile_steps', False)
        timings = {'geometry': [], 'color': []}
        start = stage_time()
        color_start = None
        completed = 0
        for joint_iter in range(num_joint_iters):
            if profile:
                sample_start = stage_time()
            tic = time.perf_counter()
            if joint_iter <= (self.geo_iter_first if init else int(num_joint_iters*self.geo_iter_ratio)):
                self.stage = 'geometry'
            else:
                self.stage = 'color'
                #   初始化阶段（如首帧处理）：优先进行几何优化（self.geo_iter_first 次迭代）。
                #   常规阶段（后续帧处理）：按比例分配几何与颜色优化迭代次数（例如前 70% 迭代优化几何，后 30% 优化颜色）。
                #   通过分阶段优化，避免几何与颜色相互干扰，提升收敛稳定性。

            if self.stage == 'color' and color_start is None:
                color_start = stage_time()
            cur_stage = 'init' if init else 'stage'  # 当前阶段标识（初始化/常规）
            optimizer.param_groups[0]['lr'] = cfg['mapping'][cur_stage][self.stage]['decoders_lr']
            optimizer.param_groups[1]['lr'] = cfg['mapping'][cur_stage][self.stage]['geometry_lr']
            if idx == self.n_img-1 and self.color_refine:
                # 最后一帧且启用颜色精优化时特殊调整
                optimizer.param_groups[0]['lr'] = cfg['mapping'][cur_stage]['color']['decoders_lr']
                optimizer.param_groups[1]['lr'] = 0.0
                optimizer.param_groups[2]['lr'] = cfg['mapping'][cur_stage]['color']['color_lr']/10.0
            else:
                optimizer.param_groups[2]['lr'] = cfg['mapping'][cur_stage][self.stage]['color_lr']
            # 初始化阶段（init=True）：使用更高的学习率快速收敛。常规阶段（init=False）：使用较低学习率精细调整。
            #当处理最后一帧（idx == self.n_img-1）且启用颜色精优化（self.color_refine=True）时:解码器参数学习率调整为颜色优化专用值（可能更小) 冻结几何参数（lr=0），避免干扰颜色优化。颜色点云参数学习率降低 10 倍（防止过拟合）。

            if self.BA:
                # when to conduct BA
                if joint_iter >= num_joint_iters*(self.geo_iter_ratio+0.2) and (joint_iter <= num_joint_iters*(self.geo_iter_ratio+0.3)):
                    #   总迭代次数的 (geo_iter_ratio + 0.2) 到 (geo_iter_ratio + 0.3) 之间。例如：若 geo_iter_ratio = 0.7，则触发区间为总迭代次数的 90%~100%（即最后 10% 的迭代）。
                    optimizer.param_groups[3]['lr'] = self.BA_cam_lr
                else:
                    optimizer.param_groups[3]['lr'] = 0.0

            if self.vis_inside:
                self.visualizer.vis(idx, joint_iter, cur_gt_depth, cur_gt_color, cur_c2w, self.npc, self.decoders,
                                    render_geo, render_col, freq_override=False,
                                    dynamic_r_query=self.dynamic_r_query, cloud_pos=self.cloud_pos_tensor,
                                    exposure_feat=self.exposure_feat)
            #idx: 当前迭代索引
            #joint_iter: 联合迭代次数
            #cur_gt_depth: 当前帧的深度图
            #cur_gt_color: 当前帧的彩色图
            #cur_c2w: 当前帧的相机到世界坐标系的变换矩阵
            #self.npc: 神经点云对象
            #self.decoders: 神经网络解码器
            #npc_geo_feats: 神经点云的几何特征
            #npc_col_feats: 神经点云的颜色特征
            #dynamic_r_query: 动态查询半径
            #cloud_pos: 点云位置
            #exposure_feat: 曝光特征
            # 如果启用了内部可视化 (self.vis_inside 为真)
            # 调用可视化器的 vis 方法，传递各种渲染相关参数：

            optimizer.zero_grad(set_to_none=True)
            poses = None
            if self.BA:
                moving = iter(get_camera_from_tensor(torch.stack(camera_tensor_list)))
                poses = torch.stack([window.poses[k] if f == oldest_frame else next(moving)
                                     for k, f in enumerate(optimize_frame)])
            batch = window.sample(fx, fy, cx, cy, poses)
            if batch is None:
                continue
            batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color, r_query_list, rows = batch
            if profile:
                render_start = stage_time()
            ret = self.renderer.render_batch_ray(npc, self.decoders, batch_rays_d, batch_rays_o, device, self.stage,
                                                 gt_depth=batch_gt_depth, npc_geo_feats=render_geo,
                                                 npc_col_feats=render_col, positive_depth=True,
                                                 neighbors=window.cached_neighbors(batch, npc, self.decoders, self.renderer),
                                                 is_tracker=True if self.BA else False,
                                                 cloud_pos=self.cloud_pos_tensor,
                                                 dynamic_r_query=r_query_list,
                                                 exposure_feat=None)
            depth, uncertainty, color, valid_ray_mask = ret
            # 功能：执行神经渲染
            # npc：神经点云（Neural Point Cloud）
            # decoers：解码器网络
            # 光线数据（方向、原点）
            # stage：渲染阶段（可能用于多阶段渲染）
            # gt_depth：真实深度（可能用于指导渲染）
            # npc_col_feats,npc_geo_feats: 点云特征（几何和颜色）
            # is_tracker：是否在跟踪/BA模式下
            # cloud_pos：点云位置
            # dynamic_r_query：动态查询半径

            # depth：预测深度
            # uncertainty：预测不确定性
            # color：预测颜色
            # valid_ray_mask：有效光线掩码

            depth_mask = valid_ray_mask & ~torch.isnan(depth)
            geo_loss = torch.where(depth_mask, (batch_gt_depth-depth).abs(), 0.).sum()
            color_loss = geo_loss.new_zeros(())
            loss = geo_loss
            if self.stage == 'color':
                if self.encode_exposure:
                    # rows still refers to the source frame even if a frame lost all its pixels.
                    affine = self.decoders.color_decoder.mlp_exposure(torch.stack(exposures))[rows]
                    rot = affine[:, :9].reshape(-1, 3, 3)
                    color = torch.sigmoid(torch.bmm(color[:, None], rot).squeeze(1) + affine[:, 9:])
                color_loss = torch.where(depth_mask[:, None], (batch_gt_color-color).abs(), 0.).sum()
                loss = loss + self.w_color_loss * color_loss
            if profile:
                backward_start = stage_time()
            loss.backward()
            if profile:
                step_start = stage_time()
            optimizer.step()
            completed += 1
            if profile:
                timings[self.stage].append((render_start - sample_start, backward_start - render_start,
                                            step_start - backward_start, stage_time() - step_start))
            # Synchronize only on logged iterations during normal operation.
            if joint_iter % 100 == 0 or joint_iter == num_joint_iters - 1:
                toc = stage_time()
            if not self.wandb:
                if joint_iter % 100 == 0:
                    if self.stage == 'geometry':
                        print('iter: ', joint_iter, ', time',
                              f'{toc - tic:0.6f}', ', geo_loss: ', f'{geo_loss.item():0.6f}')
                    else:
                        print('iter: ', joint_iter, ', time', f'{toc - tic:0.6f}',
                              ', geo_loss: ', f'{geo_loss.item():0.6f}', ', color_loss: ', f'{color_loss.item():0.6f}')

            if joint_iter == num_joint_iters-1:
                valid_count = max(1, depth_mask.sum().item())
                print('idx: ', idx.item(), ', time', f'{toc - tic:0.6f}', ', geo_loss_pixel: ', f'{(geo_loss.item()/valid_count):0.6f}',
                      ', color_loss_pixel: ', f'{(color_loss.item()/valid_count):0.4f}')
                if self.wandb:
                    if not self.gt_camera:
                        wandb.log({'idx_map': int(idx.item()), 'time': float(f'{toc - tic:0.6f}'),
                                   'geo_loss_pixel': float(f'{(geo_loss.item()/valid_count):0.6f}'),
                                   'color_loss_pixel': float(f'{(color_loss.item()/valid_count):0.6f}'),
                                   'pts_total': self.npc.index_ntotal()})
                    else:
                        wandb.log({'idx': int(idx.item()), 'time': float(f'{toc - tic:0.6f}'),
                                   'geo_loss_pixel': float(f'{(geo_loss.item()/valid_count):0.6f}'),
                                   'color_loss_pixel': float(f'{(color_loss.item()/valid_count):0.6f}'),
                                   'pts_total': self.npc.index_ntotal()})

                    wandb.log({'idx_map': int(idx.item()),
                               'num_joint_iters': num_joint_iters})

        finish = stage_time()
        elapsed_geo = (color_start or finish) - start
        print(f'Mapping optimization {completed}/{num_joint_iters} steps: '
              f'geometry {elapsed_geo:.3f}s, color {finish-start-elapsed_geo:.3f}s, '
              f'total {finish-start:.3f}s')
        optimizer.zero_grad(set_to_none=True)
        self.runs.append(dict(frame=int(idx), phase='initial' if init else ('refine' if color_refine else 'map'),
                              steps=completed, window=len(frames), nodes=npc.pts_num(),
                              build_s=build_seconds, cached=window.verified, optimization_s=finish-start,
                              geometry_s=elapsed_geo, color_s=finish-start-elapsed_geo))
        del window, optimizer
        for stage, samples in timings.items():
            if samples:
                a, b, c, d = np.mean(samples, axis=0) * 1000
                print(f'Mapping {stage} (ms/step, synchronized): sampling/setup {a:.2f}, '
                      f'render/loss {b:.2f}, backward {c:.2f}, Adam {d:.2f}')
        if self.local_map:
            # Tracking is paused. Commit the local update once, in the storage
            # read by the tracker, checkpoint writer and full-image renderer.
            if self.frustum_feature_selection:
                npc_geo_feats.index_copy_(0, ids, geo_feats.detach())
                npc_col_feats.index_copy_(0, ids, col_feats.detach())
            else:
                npc_geo_feats = npc.geo_feats = geo_feats.detach()
                npc_col_feats = npc.col_feats = col_feats.detach()
        elif self.frustum_feature_selection:
            # Assemble a snapshot for the separate manager process.
            npc_geo_feats = npc_geo_feats.detach().clone()
            npc_col_feats = npc_col_feats.detach().clone()
            npc_geo_feats[ids] = geo_feats.detach()
            npc_col_feats[ids] = col_feats.detach()
        else:
            npc_geo_feats, npc_col_feats = geo_feats.detach(), col_feats.detach()

        if (not self.vis_inside) or idx == 0:
            self.visualizer.vis(idx, self.num_joint_iters-1, cur_gt_depth, cur_gt_color, cur_c2w, self.npc, self.decoders,
                                npc_geo_feats, npc_col_feats, freq_override=True if idx == 0 else False,
                                dynamic_r_query=self.dynamic_r_query,
                                cloud_pos=self.cloud_pos_tensor, exposure_feat=self.exposure_feat,
                                cur_total_iters=num_joint_iters, save_rendered_image=self.save_rendered_image)

        if not self.local_map:
            if self.frustum_feature_selection:
                self.npc.update_geo_feats(geo_feats.detach(), indices=indices)
                self.npc.update_col_feats(col_feats.detach(), indices=indices)
            else:
                self.npc.update_geo_feats(npc_geo_feats)
                self.npc.update_col_feats(npc_col_feats)
        self.npc_geo_feats = npc_geo_feats
        self.npc_col_feats = npc_col_feats
        print('Mapper has updated point features.')

        if self.BA:
            # put the updated camera poses back
            camera_tensor_id = 0
            for id, frame in enumerate(optimize_frame):
                if frame != -1:
                    if frame != oldest_frame:
                        c2w = get_camera_from_tensor(
                            camera_tensor_list[camera_tensor_id].detach())
                        c2w = torch.cat([c2w, bottom], dim=0)
                        camera_tensor_id += 1
                        keyframe_dict[frame]['est_c2w'] = c2w.clone()
                else:
                    c2w = get_camera_from_tensor(
                        camera_tensor_list[-1].detach())
                    c2w = torch.cat([c2w, bottom], dim=0)
                    cur_c2w = c2w.clone()
        if self.encode_exposure:
            self.exposure_feat_shared[0] = self.exposure_feat.detach().clone()
            self.exposure_feat_all.append(self.exposure_feat.detach().cpu())
            torch.save(self.decoders.color_decoder.state_dict(),
                       f'{self.output}/ckpts/color_decoder/{idx:05}.pt')

        if self.BA:
            return cur_c2w
        else:
            return None

    def run(self, time_string, tracked_frames=None):
        cfg = self.cfg
        torch.cuda.synchronize(self.device)
        online_start = time.perf_counter()
        setup_seed(cfg["setup_seed"])
        scene_name = cfg["scene"]
        #获取配置信息
        #设置随机种子保证实验可复现
        #获取当前场景名称
        if self.encode_exposure:
            os.makedirs(f"{self.output}/ckpts/color_decoder", exist_ok=True)
        #如果需要动态半径处理，创建存储动态半径的目录
        #如果需要曝光编码，创建颜色解码器检查点目录
        if self.wandb:
            wandb.init(config=cfg, project=self.project_name, group=f'slam_{scene_name}',
                       name='mapper_'+time_string,
                       settings=wandb.Settings(code_dir="."), dir=self.cfg["wandb_folder"],
                       tags=[scene_name])
            wandb.run.log_code(".")
            wandb.watch((self.decoders.geo_decoder,
                        self.decoders.color_decoder), criterion=None, log="all")
        #初始化WandB（实验跟踪工具）
        self.exposure_feat_all = ([] if self.encode_exposure else None)
        #如果需要曝光编码，初始化空列表存储每帧的曝光特征
        _, gt_color, gt_depth, gt_c2w = self.frame_reader[0]
        self.estimate_c2w_list[0] = gt_c2w.cpu()
        self.gt_c2w_list[0] = gt_c2w.cpu()
        self.prev_c2w = self.estimate_c2w_list[0]
        init = True
        idx = torch.tensor(0)
        while True:
            if not init:
                if tracked_frames is None:
                    # Tracker decides which frames to map, including the last frame.
                    idx = torch.tensor(self.pipe.recv())
                    _, gt_color, gt_depth, gt_c2w = self.frame_reader[idx.item()]
                else:
                    frame = next(tracked_frames, None)
                    if frame is None:
                        raise RuntimeError('Tracking stopped before the last mapping frame')
                    idx, gt_color, gt_depth, gt_c2w, self.dynamic_r_add, self.dynamic_r_query = frame

            if self.verbose:
                print(Fore.GREEN)
                print("Mapping Frame ", idx.item())
                print(Style.RESET_ALL)

            if self.use_dynamic_radius and (init or tracked_frames is None):
                self.dynamic_r_add, self.dynamic_r_query = frame_radii(gt_color, self)

            color_refine = True if (
                idx == self.n_img-1 and self.color_refine) else False
            if not init:
                num_joint_iters = cfg['mapping']['iters'] # 基础迭代次数
                self.mapping_window_size = cfg['mapping']['mapping_window_size']*(
                    2 if self.n_img > 4000 else 1) # 动态调整窗口大小

                # 最后一帧的特殊处理
                if idx == self.n_img-1 and self.color_refine:  # end of SLAM
                    outer_joint_iters = 5 # 外部迭代次数
                    self.mapping_window_size *= 2  # 扩大关键帧窗口
                    self.geo_iter_ratio = 0.0  # 几何迭代比例设为0
                    num_joint_iters *= 2 # 总迭代次数加倍
                    self.fix_color_decoder = True  # 固定颜色解码器
                    self.frustum_feature_selection = False  # 禁用视锥特征选择
                    self.keyframe_selection_method = 'global' # 全局关键帧选择
                else:
                    outer_joint_iters = 1  # 常规外部迭代次数

            else:
                outer_joint_iters = 1  # 外部迭代次数
                num_joint_iters = self.iters_first  # more iters on first run  # 更多迭代次数

            cur_c2w = self.estimate_c2w_list[idx].to(self.device)
            #从估计的位姿列表中获取当前帧的相机到世界坐标系的变换矩阵

            for outer_joint_iter in range(outer_joint_iters):
                # start BA when having enough keyframes
                # 当关键帧数量>4时开启BA优化
                self.BA = (len(self.keyframe_list) >
                           4) and cfg['mapping']['BA']

               # 执行地图优化
                torch.cuda.synchronize(self.device)
                map_start = time.perf_counter()
                _ = self.optimize_map(num_joint_iters, idx, gt_color, gt_depth, gt_c2w,
                                      self.keyframe_dict, self.keyframe_list, cur_c2w, color_refine=color_refine)

                torch.cuda.synchronize(self.device)
                self.runs[-1]['optimize_map_s'] = time.perf_counter()-map_start
                with open(os.path.join(self.output, 'mapping.jsonl'), 'a', encoding='utf8') as out:
                    print(json.dumps(self.runs[-1]), file=out)

               # 如果进行了BA优化，则更新当前帧位姿
                if self.BA:
                    cur_c2w = _ # 优化后的位姿
                    self.estimate_c2w_list[idx] = cur_c2w  # 更新全局位姿列表

            if (idx % self.keyframe_every == 0 or (idx == self.n_img-2)) and (idx not in self.keyframe_list) and (not torch.isinf(gt_c2w).any()) and (not torch.isnan(gt_c2w).any()):
                # 添加到关键帧列表
                self.keyframe_list.append(idx)
                # 构建关键帧信息字典
                dic_of_cur_frame = {'gt_c2w': gt_c2w.detach().cpu(), 'idx': idx, 'color': gt_color.detach().cpu(),
                                    'depth': gt_depth.detach().cpu(), 'est_c2w': cur_c2w.detach().clone()}
                # 可选：添加动态半径信息
                if self.use_dynamic_radius:
                    dic_of_cur_frame.update(
                        {'dynamic_r_query': self.dynamic_r_query.detach().cpu()})
                # 可选：添加曝光特征
                if self.encode_exposure:
                    dic_of_cur_frame.update(
                        {'exposure_feat': self.exposure_feat.detach().cpu()})
                # 添加到关键帧字典
                self.keyframe_dict.append(dic_of_cur_frame)

            init = False
            self.prev_c2w = self.estimate_c2w_list[idx]

            if (self.wandb and idx % 300 == 0) or idx == self.n_img-1:
                # 获取点云数据
                cloud_pos = np.array(self.npc.input_pos())
                cloud_rgb = np.array(self.npc.input_rgb())
                point_cloud = np.hstack((cloud_pos, cloud_rgb))
                npc_cloud = self.npc.cloud_pos_array().astype(np.float64)

                # 最后一帧保存完整点云
                if idx == self.n_img-1:
                    np.save(f'{self.output}/final_point_cloud', point_cloud)
                    np.save(f'{self.output}/npc_cloud', npc_cloud)
                    # 保存为PLY格式
                    import open3d as o3d
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(cloud_pos)
                    pcd.colors = o3d.utility.Vector3dVector(cloud_rgb/255.0)
                    o3d.io.write_point_cloud(
                        f'{self.output}/final_point_cloud.ply', pcd)
                    print('Saved point cloud and point normals.')
                if self.wandb:
                    wandb.log(
                        {f'Cloud/point_cloud_{idx:05d}': wandb.Object3D(point_cloud)})
            #4. 检查点保存
            if (idx > 0 and idx % self.ckpt_freq == 0) or idx == self.n_img-1:
                self.logger.log(idx, self.keyframe_dict, self.keyframe_list,
                                selected_keyframes=self.selected_keyframes
                                if self.save_selected_keyframes_info else None, npc=self.npc,
                                exposure_feat=self.exposure_feat_all
                                if self.encode_exposure else None)

            # mapping of first frame is done, can begin tracking
            # 更新映射进度（通知跟踪线程）
            self.mapping_idx[0] = idx

            # 向管道发送当前处理完成的帧索引（通知跟踪线程）
            if tracked_frames is None:
                self.pipe.send(int(idx))
            elif idx == self.n_img - 1:
                tracked_frames.close()

            # 结束条件：处理完最后一帧
            if idx == self.n_img-1:
                if color_refine:
                    print('Color refinement done.')
                print('Mapper finished.')
                break

            # 低内存模式：清空缓存
            if self.low_gpu_mem:
                torch.cuda.empty_cache()

        torch.cuda.synchronize(self.device)
        summary = dict(device=torch.cuda.get_device_name(), frames=self.n_img,
                       online_s=time.perf_counter()-online_start,
                       map_calls=len(self.runs), training_steps=sum(x['steps'] for x in self.runs),
                       map_s=sum(x['optimize_map_s'] for x in self.runs),
                       training_s=sum(x['optimization_s'] for x in self.runs),
                       build_s=sum(x['build_s'] for x in self.runs),
                       peak_torch_MiB=torch.cuda.max_memory_allocated()/2**20)
        def save_summary():
            with open(os.path.join(self.output, 'summary.json'), 'w', encoding='utf8') as out:
                json.dump(summary, out, indent=2)
        save_summary()
        print('Online SLAM:', summary, flush=True)
        try:
            print('✨ npmvslam finished, evaluating...')
            ate_rmse = subprocess.run([sys.executable, '-X', 'utf8', '-u', 'npmvslam/evaluation/eval_ate.py', str(cfg['config_path']), '--output', str(cfg['data']['output'])],
                                      text=True, encoding='utf8', errors='replace', check=True, capture_output=True)
            print('ate_rmse: ', ate_rmse.stdout)
            ate_rmse = literal_eval(str(ate_rmse.stdout))

            ate_rmse_no_align = subprocess.run([sys.executable, '-X', 'utf8', '-u', 'npmvslam/evaluation/eval_ate.py', str(cfg['config_path']), '--output', str(cfg['data']['output']), '--no_align'],
                                               text=True, encoding='utf8', errors='replace', check=True, capture_output=True)
            print('ate_rmse_wo_align: ', ate_rmse_no_align.stdout)
            ate_rmse_no_align = literal_eval(str(ate_rmse_no_align.stdout))

            if self.wandb:
                wandb.log(
                    {'ate-rmse': ate_rmse["absolute_translational_error.rmse"]})
                wandb.log(
                    {'ate-rmse-no-align': ate_rmse_no_align["absolute_translational_error.rmse"]})
            summary['ate_rmse_m'] = ate_rmse['absolute_translational_error.rmse']
            save_summary()
            print('Successfully evaluated trajectory.')
        except subprocess.CalledProcessError as e:
            print(e.stderr)
            self.save_ckpts = True
            print('Failed to evaluate trajectory.', e.stderr)

        # re-render frames at the end for meshing
        if cfg['dataset'] in cfg["render_datasets"]:
            print('Starting re-rendering frames...')
            render_seconds = 0.0
            render_idx, frame_cnt, psnr_sum, ssim_sum, lpips_sum, depth_l1_render = 0, 0, 0, 0, 0, 0
            os.makedirs(f'{self.output}/rendered_every_frame', exist_ok=True)
            os.makedirs(f'{self.output}/rendered_image', exist_ok=True)
            if self.eval_img:
                from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
                from pytorch_msssim import ms_ssim
                cal_lpips = LearnedPerceptualImagePatchSimilarity(
                    net_type='alex', normalize=True).to(self.device)
            try:
                while render_idx < self.n_img:
                    _, gt_color, gt_depth, gt_c2w = self.frame_reader[render_idx]
                    cur_c2w = self.estimate_c2w_list[render_idx].to(
                        self.device)

                    if self.encode_exposure:
                        try:
                            state_dict = torch.load(f'{self.output}/ckpts/color_decoder/{render_idx:05}.pt',
                                                    map_location=self.device, weights_only=True)
                            self.decoders.color_decoder.load_state_dict(
                                state_dict)
                        except:
                            print(
                                'Color decoder not loaded, will use saved weights in checkpoint.')

                    r_query_frame = frame_radii(gt_color, self, query_only=True) if self.use_dynamic_radius else None


                    torch.cuda.synchronize(self.device)
                    render_start = time.perf_counter()
                    cur_frame_depth, cur_frame_color = self.visualizer.vis_value_only(render_idx, 0, gt_depth, gt_color, cur_c2w, self.npc, self.decoders,
                                                                                      self.npc_geo_feats, self.npc_col_feats, freq_override=True,
                                                                                      dynamic_r_query=r_query_frame, cloud_pos=self.cloud_pos_tensor,
                                                                                      exposure_feat=self.exposure_feat_all[
                                                                                          render_idx // cfg["mapping"]["every_frame"]
                                                                                      ].to(self.device)
                                                                                      if self.encode_exposure else None)
                    torch.cuda.synchronize(self.device)
                    render_seconds += time.perf_counter() - render_start
                    if cfg['dataset'] in cfg['reconstruction_datasets']:
                        np.save(f'{self.output}/rendered_every_frame/depth_{render_idx:05d}',
                                cur_frame_depth.cpu().numpy())
                        np.save(f'{self.output}/rendered_every_frame/color_{render_idx:05d}',
                                cur_frame_color.cpu().numpy())
                    if render_idx % 5 == 0:
                        img = cv2.cvtColor(
                            cur_frame_color.cpu().numpy()*255, cv2.COLOR_BGR2RGB)
                        cv2.imwrite(os.path.join(
                            f'{self.output}/rendered_image', f'frame_{render_idx:05d}.png'), img)
                    if self.eval_img:
                        mse_loss = torch.nn.functional.mse_loss(
                            gt_color[gt_depth > 0], cur_frame_color[gt_depth > 0])
                        psnr_frame = -10. * torch.log10(mse_loss)
                        ssim_value = ms_ssim(gt_color.transpose(0, 2).unsqueeze(0).float(), cur_frame_color.transpose(0, 2).unsqueeze(0).float(),
                                             data_range=1.0, size_average=True)
                        lpips_value = cal_lpips(torch.clamp(gt_color.unsqueeze(0).permute(0, 3, 1, 2).float(), 0.0, 1.0),
                                                torch.clamp(cur_frame_color.unsqueeze(0).permute(0, 3, 1, 2).float(), 0.0, 1.0)).item()
                        psnr_sum += psnr_frame
                        ssim_sum += ssim_value
                        lpips_sum += lpips_value
                        if self.wandb:
                            wandb.log({'idx_frame': render_idx,
                                       'psnr_frame': psnr_frame})
                    depth_l1_render += torch.abs(
                        gt_depth[gt_depth > 0] - cur_frame_depth[gt_depth > 0]).mean().item()
                    render_idx += cfg['mapping']['every_frame']
                    frame_cnt += 1
                    if render_idx % 400 == 0:
                        print(f'frame {render_idx}')

                if self.eval_img:
                    avg_psnr = psnr_sum / frame_cnt
                    avg_ssim = ssim_sum / frame_cnt
                    avg_lpips = lpips_sum / frame_cnt
                    summary.update(psnr_db=float(avg_psnr), ms_ssim=float(avg_ssim), lpips=float(avg_lpips))
                    print(f'avg_ms_ssim: {avg_ssim}')
                    print(f'avg_psnr: {avg_psnr}')
                    print(f'avg_lpips: {avg_lpips}')
                if self.wandb:
                    wandb.log({'avg_ms_ssim': avg_ssim})
                    wandb.log({'avg_psnr': avg_psnr})
                    wandb.log({'avg_lpips': avg_lpips})
                    wandb.log(
                        {'depth_l1_render': depth_l1_render/frame_cnt})
                summary.update(render_frames=frame_cnt, render_s=render_seconds, rendered_depth_l1_m=float(depth_l1_render/frame_cnt))
                save_summary()
                print(f'depth_l1_render: {depth_l1_render/frame_cnt}')

            except Exception as e:
                traceback.print_exception(e)
                raise RuntimeError('Rerendering frames failed.') from e
            print(f'Finished rendering {frame_cnt} frames.')

        # Mesh the rendered color and depth images and evaluate the mesh
        if cfg['dataset'] in cfg["reconstruction_datasets"]:
            try:
                print('Construct Mesh...')
                params_list = [sys.executable, '-X', 'utf8', '-u', 'npmvslam/evaluation/get_mesh_tsdf_fusion.py',
                               str(cfg['config_path']
                                   ), '--output', cfg['data']['output'], '--no_render']
                params_list.extend(['--input_folder', cfg['data']['input_folder']])
                if not cfg['meshing']['eval_rec']:
                    params_list.append('--no_eval')

                try:
                    result_recon_obj = subprocess.run(
                        params_list, text=True, encoding='utf8', errors='replace', check=True, capture_output=True)
                    result_recon = str(result_recon_obj.stdout)
                except subprocess.CalledProcessError as e:
                    print(e.stderr)
                    raise

                # requires only one pair {} inside the printed result
                print(result_recon)
                if cfg['meshing']['eval_rec']:
                    line = next(line for line in reversed(result_recon.splitlines())
                                if line.startswith('RECON_JSON '))
                    result_dict = json.loads(line[len('RECON_JSON '):])
                    summary['reconstruction'] = result_dict
                    save_summary()
                    if self.wandb:
                        wandb.log(result_dict)
                torch.cuda.empty_cache()

            except Exception as e:
                traceback.print_exception(e)
                raise RuntimeError('Meshing failed. Rendered frames retained.') from e

        if os.path.exists(f'{self.output}/rendered_every_frame'):
            shutil.rmtree(f'{self.output}/rendered_every_frame')
        if not self.save_ckpts:
            if os.path.exists(f'{self.output}/ckpts'):
                shutil.rmtree(f'{self.output}/ckpts')
        if self.wandb:
            wandb.finish()
            print('wandb finished.')
