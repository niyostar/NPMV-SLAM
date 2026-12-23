# Modified for npmvslam. See NOTICE for attribution and changes.
import torch
import numpy as np

from npmvslam.cuda.grid import CudaGrid
from npmvslam.common import setup_seed, clone_kf_dict


class NeuralPointCloud(object):
    def __init__(self, cfg):
        self.cfg = cfg
        # 初始化类实例时，将配置字典 cfg 存储在实例变量中
        self.c_dim = cfg['model']['c_dim']
        # 从配置中获取模型的颜色/特征维度（例如RGB为3，或其他特征维度）
        self.device = cfg['mapping']['device']
        # 设置运行设备（例如 'cuda:0' 或 'cpu'）
        self.cuda_id = torch.device(self.device).index or 0
        # Keep point initialization independent from ray and camera sampling.
        self.feature_rng = torch.Generator(device=self.device).manual_seed(cfg['setup_seed'])
        self.use_dynamic_radius = cfg['use_dynamic_radius']
        # 是否启用动态半径（例如在点云处理中根据场景调整查询半径）
        self.nn_num = cfg['pointcloud']['nn_num']
        # 最近邻搜索时返回的邻近点数量

        self.nlist = cfg['pointcloud']['nlist']
        # Faiss IVF 索引的聚类中心数量（加速最近邻搜索）
        self.radius_add = cfg['pointcloud']['radius_add']
        # 点云添加时的初始半径
        self.radius_min = cfg['pointcloud']['radius_min']
        # 点云处理的最小半径限制（避免过小导致计算不稳定）
        self.radius_query = cfg['pointcloud']['radius_query']
        # 点云查询时的搜索半径
        self.fix_interval_when_add_along_ray = cfg['pointcloud']['fix_interval_when_add_along_ray']
        # 沿射线添加点时是否固定间隔（可能用于体素化或采样）

        self.N_surface = cfg['rendering']['N_surface']
        # 表面采样点数量（用于渲染或重建）
        self.N_add = cfg['pointcloud']['N_add']
        # 每次沿射线添加的点数量
        self.near_end_surface = cfg['pointcloud']['near_end_surface']
        self.far_end_surface = cfg['pointcloud']['far_end_surface']
        # 表面重建的近端和远端截断距离

        self._cloud_pos = torch.empty((0, 3), device=self.device)     # (input_pos) * N_add
        self._input_pos = []     # to save locations of the depth input
        self._input_rgb = []     # to save locations of the rgb input at the depth input
        self._pts_num = 0        # number of points in neural point cloud
        # --------------------------------
        # 点云数据存储
        # --------------------------------
        self.geo_feats = None
        self.col_feats = None
        # 点云的几何特征和颜色特征（可能用于后续网络推理）
        self.keyframe_dict = []
        # 存储关键帧信息的字典（例如相机位姿、时间戳等）


        self.index = CudaGrid(self.device, cfg['pointcloud'].get('grid_cell_size', 0.08))
        setup_seed(cfg["setup_seed"])

    def cloud_pos(self, index=None):
        points = self._cloud_pos if index is None else self._cloud_pos[index]
        return points.tolist() if torch.is_tensor(points) else points  # legacy mesh loader

    def cloud_pos_tensor(self):
        # Local consumers only. Supports legacy list-backed mesh checkpoints.
        return torch.as_tensor(self._cloud_pos, device=self.device, dtype=torch.float32).reshape(-1, 3)

    def cloud_pos_array(self):
        # A contiguous buffer instead of pickling a Python list per point.
        return torch.as_tensor(self._cloud_pos, dtype=torch.float32).cpu().numpy()

    def input_pos(self):
        return self._input_pos

    def input_rgb(self):
        return self._input_rgb

    def pts_num(self):
        return self._pts_num

    def index_train(self, xb):
        assert torch.is_tensor(xb), 'expected a point tensor'
        self.index.train(xb)
        return self.index.is_trained

    def index_ntotal(self):
        return self.index.ntotal

    def get_radius_query(self):
        return self.radius_query

    def get_geo_feats(self):
        return self.geo_feats

    def get_col_feats(self):
        return self.col_feats

    def update_geo_feats(self, feats, indices=None):
        assert torch.is_tensor(feats), 'use tensor to update features'
        if indices is not None:
            self.geo_feats[indices] = feats.detach().clone()
        else:
            assert feats.shape[0] == self.geo_feats.shape[0], 'feature shape[0] mismatch'
            self.geo_feats = feats.detach().clone()

    def update_col_feats(self, feats, indices=None):
        assert torch.is_tensor(feats), 'use tensor to update features'
        if indices is not None:
            self.col_feats[indices] = feats.detach().clone()
        else:
            assert feats.shape[0] == self.col_feats.shape[0], 'feature shape[0] mismatch'
            self.col_feats = feats.detach().clone()

    def add_neural_points(self, batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color,
                          train=False, is_pts_grad=False, dynamic_radius=None):
        """
        Add multiple neural points, will use depth filter when getting these samples.

        Args:
            batch_rays_o (tensor): ray origins (N,3)
            batch_rays_d (tensor): ray directions (N,3)
            batch_gt_depth (tensor): sensor depth (N,)
            batch_gt_color (tensor): sensor color (N,3)
            train (bool): whether to update the FAISS index
            is_pts_grad (bool): the points are chosen based on color gradient
            dynamic_radius (tensor): choose every radius differently based on its color gradient

        """
        #将输入的深度和颜色数据转换为三维点云，并添加到神经点云库中，同时利用 Faiss 索引 管理点云，避免重复添加。
        #代码通过传感器（如RGB-D相机）捕获的深度图，将其有效三维点（pts_gt）沿对应的射线方向，在表面附近的一定范围内（固定或动态间隔）采样生成辅助点，最终将这些点与筛选后的原始点共同构成神经点云，用于场景建模与优化。
        # 这一过程的核心是通过射线参数化和深度引导采样，在表面周围密集分布神经点，以增强场景的几何细节和重建鲁棒性。


        if batch_rays_o.shape[0]:
            mask = batch_gt_depth > 0
            batch_gt_color = batch_gt_color*255
            batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color = \
                batch_rays_o[mask], batch_rays_d[mask], batch_gt_depth[mask], batch_gt_color[mask]

        #作用：过滤无效深度（深度值为0的点），并将颜色值从归一化范围（如[0,1]）转换为整数范围（如[0,255]）。

            pts_gt = batch_rays_o[..., None, :] + batch_rays_d[...,
                                                               None, :] * batch_gt_depth[..., None, None]
            # 公式：通过射线参数方程计算三维点： 点坐标=射线起点+射线方向×深度值
            mask = torch.ones(pts_gt.shape[0], device=self.device).bool()
            #创建全为 True 的布尔掩码：生成一个与 pts_gt 点数相同（pts_gt.shape[0]）的一维张量，所有元素初始化为 True。例如，若 pts_gt 有 100 个点，则 mask 是一个包含 100 个 True 的布尔张量。

            pts_gt = pts_gt.reshape(-1, 3)
            #将 pts_gt 重新调整为 (N, 3) 的形状，其中 N 是点的总数，3 对应三维坐标 (x, y, z)。



            if self.index.is_trained:
                _, _, neighbor_num_gt = self.find_neighbors(
                    pts_gt, step='add', is_pts_grad=is_pts_grad, dynamic_radius=dynamic_radius)
                mask = (neighbor_num_gt == 0)
                #neighbor_num_gt：形状为 (N,) 的张量，表示每个点的邻近点数量。
                #mask:布尔张量（形状 (N,)），通过 neighbor_num_gt == 0 生成。作用：标记哪些点是“新点”（周围无其他点），需添加到点云。
                #输入点去重
                # 通过 Faiss 索引查询当前点云中每个输入点 pts_gt 的邻近点数。若某个点附近已有其他点（neighbor_num_gt > 0），则被过滤掉（mask 对应位置设为 False），确保仅添加新点。

            self._input_pos.extend(pts_gt[mask].tolist())
            self._input_rgb.extend(batch_gt_color[mask].tolist())
            #将未被过滤的原始点（传感器测得的有效点）保存到 _input_pos 和 _input_rgb 列表中，用于后续处理或可视化。仅保留通过 mask 筛选的点，即无邻近点的新点，防止重复添加。

            gt_depth_surface = batch_gt_depth.unsqueeze(
                -1).repeat(1, self.N_add)
            #batch_gt_depth:形状为 (N,) 的张量，表示每条射线（对应每个原始点）的深度测量值（例如从相机到表面的距离）。
            #gt_depth_surface:扩展后的深度张量，形状 (N, self.N_add)作用：为每个原始点生成 self.N_add 个相同的深度值，作为辅助点采样的基准。

            t_vals_surface = torch.linspace(
                0.0, 1.0, steps=self.N_add, device=self.device)
            #在 [0.0, 1.0] 之间均匀采样的 self.N_add 个值，形状 (self.N_add,)。作用：用于动态间隔采样时的插值参数。

            if self.fix_interval_when_add_along_ray:
                # add along ray, interval unrelated to depth
                intervals = torch.linspace(-0.04, 0.04, steps=self.N_add,
                                           device=self.device).unsqueeze(0)
                z_vals = gt_depth_surface + intervals
                #intervals：在 [-0.04, 0.04] 范围内生成 self.N_add 个间隔值，形状 (1, self.N_add)。
                #z_vals：将固定间隔叠加到原始深度值上，形状 (N, self.N_add)。
                #例如，若 depth=2.0，则采样区间为 [1.96, 2.04]。

            else:  # add along ray, interval related to depth
                z_vals_surface = self.near_end_surface*gt_depth_surface * (1.-t_vals_surface) + \
                    self.far_end_surface * \
                    gt_depth_surface * (t_vals_surface)
                z_vals = z_vals_surface
                #self.near_end_surface 和 self.far_end_surface
                #超参数，控制动态采样的范围比例（例如 0.8 和 1.2）

            pts = batch_rays_o[..., None, :] + \
                batch_rays_d[..., None, :] * z_vals[..., :, None]
            pts = pts[mask]  # use mask from pts_gt for auxiliary points
            pts = pts.reshape(-1, 3)
            #通过射线参数方程生成辅助点坐标：

            if not pts.shape[0]:
                return torch.sum(mask)
            if not torch.is_tensor(self._cloud_pos):
                self._cloud_pos = torch.as_tensor(self._cloud_pos, device=self.device).reshape(-1, 3)
            self._cloud_pos = torch.cat((self._cloud_pos, pts.detach().float()))
            self._pts_num += pts.shape[0]
            #整数，记录点云中点的总数。

            shape = (pts.shape[0], self.c_dim)
            geo = torch.empty(shape, device=self.device).normal_(0, 0.1, generator=self.feature_rng)
            col = torch.empty(shape, device=self.device).normal_(0, 0.1, generator=self.feature_rng)
            self.geo_feats = geo if self.geo_feats is None else torch.cat((self.geo_feats, geo))
            self.col_feats = col if self.col_feats is None else torch.cat((self.col_feats, col))

            # Keep IDs in the same order as the two trainable feature arrays.
            self.index.rebuild(self._cloud_pos)
            return torch.sum(mask)
        else:
            return 0

        # --------------------------------
            #   变量名	类型/形状	含义
            #   mask	BoolTensor (N,)	标记哪些原始点是无邻近点的新点
            #   pts_gt	Tensor (N, 3)	传感器捕获的原始点云坐标
            #   neighbor_num_gt	Tensor (N,)	每个原始点的邻近点数量（通过 Faiss 查询得到）
            #   self._input_pos	List	存储筛选后的原始点坐标
            #   self._input_rgb	List	存储筛选后的原始点颜色
            #   batch_gt_depth	Tensor (N,)	每条射线测量的深度值
            #   gt_depth_surface	Tensor (N, K)	扩展后的深度值（每个原始点生成 K 个相同的深度）
            #   t_vals_surface	Tensor (K,)	在 [0.0, 1.0] 均匀采样的插值参数
            #   z_vals	Tensor (N, K)	最终用于生成辅助点的深度值（固定或动态间隔）
            #   batch_rays_o	Tensor (N, 3)	每条射线的起点坐标
            #   batch_rays_d	Tensor (N, 3)	每条射线的方向向量（单位向量）
            #   pts	Tensor (M*K, 3)	生成的辅助点坐标（筛选后展平）
            #   self._cloud_pos	List	存储所有神经点（原始点 + 辅助点）的坐标
            #   self._pts_num	int	神经点云中点的总数
        # --------------------------------

    def find_neighbors(self, pos, step='add', retrain=False, is_pts_grad=False, dynamic_radius=None, *, shared_ray=False):
        """Sorted neighbors. Missing slots have index -1 and distance +inf."""
        if step not in ('add', 'query'):
            raise ValueError(step)
        if retrain:
            self.index.rebuild(self.cloud_pos_tensor())
        radius = self.radius_query if step == 'query' else (
            self.radius_min if is_pts_grad else self.radius_add)
        D, I = self.index.search(pos, self.nn_num, radius, dynamic_radius, shared_ray=shared_ray)
        threshold = radius**2 if dynamic_radius is None else dynamic_radius.reshape(-1, 1)**2
        return D, I, (D < threshold).sum(dim=1).int()

    def sample_near_pcl(self, rays_o, rays_d, near, far, num):
        """
        For pixels with 0 depth readings, preferably sample near point cloud.

        Args:
            rays_o (tensor): rays origin
            rays_d (tensor): rays direction
            near : near end for sampling along this ray
            far: far end
            num (int): sampling num between near and far

        Returns:
            z_vals (tensor): z values for zero valued depth pixels
            invalid_mask (bool): mask for zero valued depth pixels that are not close to neural point cloud
        """
        #方法旨在为深度值为零的像素（即传感器未捕获有效深度的区域）生成沿射线的采样点。这些采样点会优先分布在神经点云附近，以提升重建的几何细节。

        rays_o, rays_d = rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)
        n_rays = rays_d.shape[0]
        intervals = 25
        z_vals = torch.linspace(near, far, steps=intervals, device=self.device)
        pts = rays_o[..., None, :] + \
            rays_d[..., None, :] * z_vals[..., :, None]
        pts = pts.reshape(-1, 3)

        if torch.is_tensor(far):
            far = far.item()
        z_vals_section = np.linspace(near, far, intervals)
        z_vals_np = np.linspace(near, far, num)
        z_vals_total = np.tile(z_vals_np, (n_rays, 1))
        #z_vals_section：粗采样的25个区间端点（用于探测点云分布）。
        #z_vals_np：最终细采样的 num 个均匀深度值（默认策略）。
        #z_vals_total：初始化为所有射线的细采样深度（形状 (N, num)）

        pts_split = torch.split(pts, 65000)
        #pts 是沿所有射线生成的粗采样点集合，形状为 (n_rays * intervals, 3)（例如 n_rays=1000，intervals=25，则总点数为 25,000）。
        Ds, Is, neighbor_nums = [], [], []
        for pts_batch in pts_split:
            D, I, neighbor_num = self.find_neighbors(
                pts_batch, step='query')
            D, I, neighbor_num = D.cpu().numpy(), I.cpu().numpy(), neighbor_num.cpu().numpy()
            #D、I、neighbor_num 从PyTorch Tensor转为NumPy数组，方便后续处理。
            Ds.append(D)
            Is.append(I)
            neighbor_nums.append(neighbor_num)
            # 对每个分块 pts_batch 调用 find_neighbors_faiss 查询：
            # D：形状 (B, K)，当前分块中每个点与 K 个邻近点的平方距离。
            # I：形状 (B, K)，邻近点在点云库中的索引。
            # neighbor_num：形状 (B,)，每个点的有效邻近点数量（根据半径筛选）
        D = np.concatenate(Ds, axis=0)
        I = np.concatenate(Is, axis=0)
        #所有分块结果在 axis=0（行维度）拼接，恢复原始数据顺序：
        #D：形状 (n_rays * intervals, K)
        #分块处理不会改变点的顺序，合并后与原始 pts 完全对应。

        neighbor_num = np.concatenate(neighbor_nums, axis=0)
        neighbor_num = neighbor_num.reshape((n_rays, -1))
        #将 neighbor_num 从 (n_rays * intervals) 转换为 (n_rays, intervals)

        # a point is True if it has at least one neighbor
        neighbor_num_bool = neighbor_num.astype(bool)
        #将 neighbor_num（整数）转换为布尔值：True：该粗采样点至少有一个邻近点（neighbor_num >= 1）。False：无邻近点（neighbor_num = 0）。
        # a ray is invalid if it has less than two True points along the ray
        invalid = neighbor_num_bool.sum(axis=-1) < 2
        #条件 <2 的合理性：如果一条射线上只有一个有效点，可能该点是一个孤立的噪声点，不足以确定点云的分布区间。需要至少两个有效点才能形成一个区间（例如起始和结束），从而进行动态细采样.标记为无效的射线将使用均匀采样（而非点云附近的密集采样）。

        if invalid.sum(axis=-1) < n_rays:
            #invalid 是一个布尔数组，invalid.sum() 表示无效射线的总数。若该值小于 n_rays，说明存在有效射线需要处理
            # select, for the valid rays, a subset of the 25 points along the ray (num points = 5)
            # that are close to the surface.

            r, c = np.where(neighbor_num[~invalid].astype(bool))
            #np.where 返回有效点的行列索引：r：行索引（对应有效射线的编号）。c：列索引（对应粗采样点的位置，范围 [0, intervals-1]）。
            #[[3, 0, 2, 1, 0],  # 有效射线0的邻近数   [[True, False, True, True, False],  # 有效射线0的有效点位置为0, 2, 3
            #[0, 1, 0, 0, 2]]  # 有效射线1的邻近数    [False, True, False, False, True]] # 有效射线1的有效点位置为1, 4
            #此时 r = [0,0,0,1,1]，c = [0,2,3,1,4]。

            idx = np.concatenate(
                ([0], np.flatnonzero(r[1:] != r[:-1])+1, [r.size]))
            out = [c[idx[i]:idx[i+1]] for i in range(len(idx)-1)]
            #射线0的有效列索引：c[0:3] → [0,2,3] 射线1的有效列索引：c[3:5] → [1,4]

            z_vals_valid = np.asarray([np.linspace(
                z_vals_section[item[0]], z_vals_section[item[1]], num=num) for item in out])
            #对每条有效射线，根据其有效列索引的最小值 item[0] 和最大值 item[-1]，确定动态采样区间：若 item = [0,2,3]，则区间为 z_vals_section[0] 到 z_vals_section[4],在该区间内均匀生成 num 个细采样点（如 num=64）。
            z_vals_total[~invalid] = z_vals_valid
            #将有效射线对应的初始均匀采样 z_vals_total[~invalid] 替换为动态生成的细采样 z_vals_valid。
            #z_vals_total：形状 (n_rays, num)，初始为均匀采样。z_vals_valid：形状 (n_valid_rays, num)，动态调整后的采样。

        invalid_mask = torch.from_numpy(invalid).to(self.device)
        return torch.from_numpy(z_vals_total).float().to(self.device), invalid_mask
        #将 invalid（NumPy 数组）转换为 PyTorch 张量，并移至指定设备（如 GPU）。将 z_vals_total 转换为 PyTorch 张量，确保数据类型和设备一致。

