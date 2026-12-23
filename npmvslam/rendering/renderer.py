# Modified for npmvslam. See NOTICE for attribution and changes.
import torch
import warnings
from npmvslam.common import get_rays, raw2outputs_nerf_color


class Renderer(object):
    def __init__(self, cfg, args, slam, points_batch_size=500000, ray_batch_size=3000):
        self.ray_batch_size = ray_batch_size
        self.points_batch_size = points_batch_size

        self.N_surface = cfg['rendering']['N_surface']
        self.near_end_surface = cfg['rendering']['near_end_surface']
        self.far_end_surface = cfg['rendering']['far_end_surface']
        self.sample_near_pcl = cfg['rendering']['sample_near_pcl']

        self.near_end = cfg['rendering']['near_end']

        self.use_dynamic_radius = cfg['use_dynamic_radius']
        self.use_view_direction = cfg['model']['use_view_direction']
        self.crop_edge = 0 if cfg['cam']['crop_edge'] is None else cfg['cam']['crop_edge']

        self.H, self.W, self.fx, self.fy, self.cx, self.cy = slam.H, slam.W, slam.fx, slam.fy, slam.cx, slam.cy

    def eval_points(self, p, decoders, npc, stage='color', device=None,
                    npc_geo_feats=None, npc_col_feats=None,
                    is_tracker=False, cloud_pos=None,
                    pts_views_d=None, ray_pts_num=None,
                    dynamic_r_query=None, exposure_feat=None, neighbors=None):
        """
        Evaluates the occupancy and/or color value for the points.

        Args:
            p (tensor, N*3): Point coordinates.
            decoders (nn.module decoders): Decoders.
            npc (object): Neural point cloud.
            stage (str, optional): 'geometry'|'color', defaults to 'color'.
            device (str, optional): CUDA device.
            npc_geo_feats (tensor): cloned from npc. Contains the optimizable parameters during mapping
            npc_col_feats (tensor): cloned from npc. Contains the optimizable parameters during mapping
            is_tracker (bool, optional): tracker has different gradient flow in eval_points.
            cloud_pos (tensor, optional): positions of all point cloud features, used only when tracker calls.
            pts_views_d (tensor, optional): ray direction for each point
            ray_pts_num (tensor, optional): number of surface samples
            dynamic_r_query (tensor, optional): if use dynamic query, for every ray, its query radius is different.
            exposure_feat (tensor, optional): whether to render with an exposure feature vector. All rays have the same
            exposure feature vector.

        Returns:
            ret (tensor): occupancy (and color) value of input points, (N,)
            valid_ray_mask (tensor): 
        """
        # 确保输入 p 是张量
        assert torch.is_tensor(p)
        # 设置计算设备（默认为点云设备）
        if device == None:
            device = npc.device()
        # 将点云分割成批次处理（避免内存溢出）
        # Cut only between rays. Per-point metadata follows the same slice.
        unit = ray_pts_num or self.N_surface
        chunk = max(1, self.points_batch_size // unit) * unit
        p_split = torch.split(p, chunk)
        rets, ray_masks, point_masks = [], [], []
        for i, pi in enumerate(p_split):
            part = slice(i*chunk, i*chunk + len(pi))
            views = None if pts_views_d is None else pts_views_d[part]
            radius = None if dynamic_r_query is None else dynamic_r_query[part]
            cached = None if neighbors is None else tuple(t[part] for t in neighbors)
            ret, valid_ray_mask, point_mask = decoders(
                pi.unsqueeze(0), npc, stage, npc_geo_feats, npc_col_feats, unit,
                is_tracker, cloud_pos, views, radius, exposure_feat, neighbors=cached)
            if len(p_split) == 1 and ret.ndim == 2:
                return ret, valid_ray_mask, point_mask
            ret = ret.squeeze(0)

            # 处理特殊情况：单点RGBA输出 (确保维度一致性)
            if len(ret.shape) == 1 and ret.shape[0] == 4:
                ret = ret.unsqueeze(0)

            # 存储当前批次结果
            rets.append(ret)
            ray_masks.append(valid_ray_mask)
            point_masks.append(point_mask)

        # 合并所有批次结果
        ret = torch.cat(rets, dim=0)     # 点属性结果 [总点数, 属性维度]
        ray_mask = torch.cat(ray_masks, dim=0)  # 光线掩码 [总光线数?]
        point_mask = torch.cat(point_masks, dim=0)  # 点掩码 [总点数]

        return ret, ray_mask, point_mask

    def surface_depths(self, depth):
        surface = depth.reshape(-1, 1)
        t = torch.linspace(0., 1., self.N_surface, device=depth.device)
        return (self.near_end_surface * surface * (1. - t)
                + self.far_end_surface * surface * t)

    def render_batch_ray(self, npc, decoders, rays_d, rays_o, device, stage, gt_depth=None,
                         npc_geo_feats=None, npc_col_feats=None, is_tracker=False, cloud_pos=None,
                         dynamic_r_query=None, exposure_feat=None, positive_depth=False, neighbors=None):
        """
        Render color, depth, uncertainty and a valid ray mask from a batch of rays.

        Args:
            npc (): Neural point cloud.
            decoders (nn.module): decoders.
            rays_d (tensor, N*3): rays direction.
            rays_o (tensor, N*3): rays origin.
            device (str): device name to compute on.
            stage (str): query stage.
            gt_depth (tensor, optional): sensor depth image. Defaults to None. input (N, )
            npc_geo_feats (tensor): point cloud geometry features, cloned from npc. Optimizable during mapping.
            npc_col_feats (tensor): point cloud color features. Optimizable during mapping.
            is_tracker (bool, optional): tracker has different gradient flow in eval_points.
            cloud_pos (tensor): positions of all point cloud features, used only when tracker calls.
            dynamic_r_query (tensor, optional): if use dynamic query, for every ray, its query radius is different.
            exposure_feat (tensor, optional): whether to render with an exposure feature vector. All rays have the same
            exposure feature vector.

        Returns:
            depth (tensor): rendered depth.
            uncertainty (tensor): rendered uncertainty (can be interpreted as epistemic uncertainty)
            color (tensor): rendered color.
            valid_ray_mask (tensor): filter corner cases.
        """

        N_rays = rays_o.shape[0]  # 获取光线数量

        # Mapper already removed missing depth. Avoid GPU host synchronization
        # and the slow fallback for rays without observations.
        if positive_depth:
            z_vals_surface = self.surface_depths(gt_depth)
        else:
            if gt_depth is not None:
                # 计算合理的远距离渲染范围（避免深度异常值）
                # per ray far rendering distance for pixels that have no depth
                # if the max depth is an outlier, it will be very large. Use 5*mean depth instead then.
                far = torch.minimum(
                    5*gt_depth.mean(), torch.max(gt_depth*1.2)).repeat(rays_o.shape[0], 1).float()

                # 处理深度图数据
                if torch.numel(gt_depth) != 0:
                    gt_depth = gt_depth.reshape(-1, 1) # 重塑为列向量
                else:
                    # 处理深度图为空的异常情况
                    # handle error, gt_depth is empty
                    warnings.warn('tensor gt_depth is empty, info:')
                    print('rays_o', rays_o.shape, 'rays_d', rays_d.shape,
                          'gt_depth', gt_depth, 'is_tracker', is_tracker)
                    gt_depth = torch.zeros(N_rays, 1, device=device)
            else:
                # 无深度信息时的默认设置
                # render over 10 m when no depth is available at all
                far = 10 * \
                    torch.ones((rays_o.shape[0], 1), device=device).float()
                gt_depth = torch.zeros(N_rays, 1, device=device)

            # 创建深度有效掩码（标记有实际深度值的区域）
            gt_non_zero_mask = gt_depth > 0
            gt_non_zero_mask = gt_non_zero_mask.squeeze(-1)

            # 初始化点云附近光线掩码（默认所有光线都在点云附近）
            mask_rays_near_pcl = torch.ones(
                N_rays, device=device).type(torch.bool)

            # 提取有效深度值
            gt_non_zero = gt_depth[gt_non_zero_mask]
            gt_depth_surface = gt_non_zero.repeat(
                1, self.N_surface)

            # 创建表面采样参数
            t_vals_surface = torch.linspace(
                0.0, 1.0, steps=self.N_surface, device=device)

            # 在有效深度值附近生成采样点
            z_vals_surface_depth_none_zero = self.near_end_surface * gt_depth_surface * \
                (1.-t_vals_surface) + self.far_end_surface * gt_depth_surface * \
                (t_vals_surface)

            # 初始化所有光线的采样容器
            z_vals_surface = torch.zeros(
                gt_depth.shape[0], self.N_surface, device=device)
            z_vals_surface[gt_non_zero_mask,
                           :] = z_vals_surface_depth_none_zero

            if gt_non_zero_mask.sum() < N_rays: # 存在无效深度区域
                # determine z_vals_surface values for zero-valued depth pixels
                if self.sample_near_pcl:
                    # 在点云附近进行智能采样
                    # do ray marching from near_end to far, check if there is a line segment close to point cloud
                    # we sample 25 points between near_end and far_end
                    # the mask_not_near_pcl is True for rays that are not close to the npc
                    z_vals_depth_zero, mask_not_near_pcl = npc.sample_near_pcl(rays_o[~gt_non_zero_mask].detach().clone(),
                                                                               rays_d[~gt_non_zero_mask].detach(
                    ).clone(),
                        self.near_end, torch.max(far), self.N_surface)

                    # 更新远离点云的光线标记
                    if torch.sum(mask_not_near_pcl.ravel()):
                        # after ray marching, some rays are not close to the point cloud
                        rays_not_near = torch.nonzero(~gt_non_zero_mask, as_tuple=True)[
                            0][mask_not_near_pcl]
                        # update the mask_rays_near_pcl to False for the rays where mask_not_near_pcl is True
                        mask_rays_near_pcl[rays_not_near] = False # 标记远离点云的光线
                    z_vals_surface[~gt_non_zero_mask, :] = z_vals_depth_zero
                else:
                    # simply sample uniformly  # 简单均匀采样
                    z_vals_surface[~gt_non_zero_mask, :] = torch.linspace(self.near_end, torch.max(
                        far), steps=self.N_surface, device=device).repeat((~gt_non_zero_mask).sum(), 1)

            # 最终采样点参数
        z_vals = z_vals_surface

        # 计算3D采样点位置
        pts = rays_o[..., None, :] + \
            rays_d[..., None, :] * z_vals[..., :, None]
        pointsf = pts.reshape(-1, 3) # 展平为点列表

        # 准备光线方向数据
        ray_pts_num = self.N_surface
        rays_d_pts = (rays_d.repeat_interleave(ray_pts_num, dim=0)
                      if self.use_view_direction else None)

        # 处理动态查询半径
        if neighbors is not None:
            dynamic_r_query = None
        elif self.use_dynamic_radius:
            dynamic_r_query = dynamic_r_query.reshape(
                -1, 1).repeat_interleave(ray_pts_num, dim=0)

        # 评估采样点属性
        raw, valid_ray_mask, point_mask = self.eval_points(
            pointsf, decoders, npc, stage, device, npc_geo_feats,
            npc_col_feats, is_tracker, cloud_pos, rays_d_pts,
            ray_pts_num=ray_pts_num, dynamic_r_query=dynamic_r_query,
            exposure_feat=exposure_feat, neighbors=neighbors)

        # 处理无效点（无点云支持）
        with torch.no_grad():
            raw[..., -1].masked_fill_(~point_mask, -100.0) # 将密度设为极小值

        # 重塑数据为光线结构
        raw = raw.reshape(N_rays, ray_pts_num, -1)
        # 执行体积渲染
        depth, uncertainty, color, weights = raw2outputs_nerf_color(
            raw, z_vals, rays_d, device=device, coef=self.sigmoid_coefficient)

        # filter two cases:
        # 1. ray has no gt_depth and it's not close to the current npc
        # 2. ray has gt_depth, but all its sampling locations have no neighbors in current npc
        # 合并有效光线掩码
        if positive_depth:
            return depth, uncertainty, color, valid_ray_mask
        valid_ray_mask = valid_ray_mask & mask_rays_near_pcl

        # 处理无点云区域的结果
        if not self.sample_near_pcl:
            depth[~gt_non_zero_mask] = 0 # 无深度且无点云区域深度设为0
        return depth, uncertainty, color, valid_ray_mask

    def render_img(self, npc, decoders, c2w, device, stage, gt_depth=None,
                   npc_geo_feats=None, npc_col_feats=None,
                   dynamic_r_query=None, cloud_pos=None, exposure_feat=None):
        """
        Renders out depth, uncertainty, and color images.

        Args:
            npc (): Neural point cloud.
            decoders (nn.module): decoders.
            c2w (tensor): camera to world matrix of current frame.
            device (str): device name to compute on.
            stage (str): query stage.
            gt_depth (tensor, optional): sensor depth image. Defaults to None.
            npc_geo_feats (tensor): point cloud geometry features, cloned from npc. Optimizable during mapping.
            npc_col_feats (tensor): point cloud color features. Optimizable during mapping.
            cloud_pos (tensor): positions of all point cloud features, used only when tracker calls.
            dynamic_r_query (tensor, optional): if use dynamic query, for every ray, its query radius is different.
            exposure_feat (tensor, optional): whether to render with an exposure feature vector. All rays have the same
            exposure feature vector.

        Returns:
            depth (tensor, H*W): rendered depth image.
            uncertainty (tensor, H*W): rendered uncertainty image.
            color (tensor, H*W*3): rendered color image.
        """
        with torch.no_grad():
            H = self.H
            W = self.W
            # for all pixels, considering cropped edges
            rays_o, rays_d = get_rays(
                H, W, self.fx, self.fy, self.cx, self.cy,  c2w, device)
            rays_o = rays_o.reshape(-1, 3)  # (H, W, 3)->(H*W, 3)
            rays_d = rays_d.reshape(-1, 3)
            if self.use_dynamic_radius:
                dynamic_r_query = dynamic_r_query.reshape(-1, 1)

            depth_list = []
            uncertainty_list = []
            color_list = []

            ray_batch_size = self.ray_batch_size
            gt_depth = gt_depth.reshape(-1)

            # run batch by batch
            for i in range(0, rays_d.shape[0], ray_batch_size):
                rays_d_batch = rays_d[i:i+ray_batch_size]
                rays_o_batch = rays_o[i:i+ray_batch_size]
                if gt_depth is None:
                    ret = self.render_batch_ray(
                        npc, decoders, rays_d_batch, rays_o_batch, device, stage,
                        gt_depth=None, npc_geo_feats=npc_geo_feats, npc_col_feats=npc_col_feats,
                        cloud_pos=cloud_pos,
                        dynamic_r_query=dynamic_r_query[i:i +
                                                        ray_batch_size] if self.use_dynamic_radius else None,
                        exposure_feat=exposure_feat)
                else:
                    gt_depth_batch = gt_depth[i:i+ray_batch_size]
                    ret = self.render_batch_ray(
                        npc, decoders, rays_d_batch, rays_o_batch, device, stage,
                        gt_depth=gt_depth_batch, npc_geo_feats=npc_geo_feats, npc_col_feats=npc_col_feats,
                        cloud_pos=cloud_pos,
                        dynamic_r_query=dynamic_r_query[i:i +
                                                        ray_batch_size] if self.use_dynamic_radius else None,
                        exposure_feat=exposure_feat)

                depth, uncertainty, color, valid_ray_mask = ret
                depth_list.append(depth.double())
                uncertainty_list.append(uncertainty.double())
                # list of tensors here
                color_list.append(color)

            # cat to one big tensor
            depth = torch.cat(depth_list, dim=0)
            uncertainty = torch.cat(uncertainty_list, dim=0)
            color = torch.cat(color_list, dim=0)

            depth = depth.reshape(H, W)
            uncertainty = uncertainty.reshape(H, W)
            color = color.reshape(H, W, 3)
            return depth, uncertainty, color
