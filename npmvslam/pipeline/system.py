# Modified for npmvslam. See NOTICE for attribution and changes.
import os

import torch
from npmvslam import config
from npmvslam.pipeline.handoff import isolated_tracking
from npmvslam.mapping.mapper import Mapper
from npmvslam.tracking.tracker import Tracker
from npmvslam.data.datasets import get_dataset
from npmvslam.rendering.renderer import Renderer
from npmvslam.mapping.cloud import NeuralPointCloud
from npmvslam.common import setup_seed




class NPMVSLAM():
    """
    npmvslam main class.
    Allocate a shared GPU map for the local Windows pipeline.
    """

    def __init__(self, cfg, args, share_npc=True, share_decoders=True, time_string=None):

        self.cfg = cfg
        self.args = args
        #将传入的配置字典 cfg 和参数 args 存储为实例变量。

        self.low_gpu_mem = cfg['low_gpu_mem']
        self.verbose = cfg['verbose']
        self.dataset = cfg['dataset']
        #设置是否启用低显存模式、是否启用详细日志输出、数据集名称等配置项。

        self.time_string = time_string
        #存储时间字符串，用于生成唯一的输出目录。

        if args.output is None:
            cfg["data"]["output"] = os.path.join(
                cfg["data"]["output"], time_string) if time_string else cfg["data"]["output"]
            self.output = cfg['data']['output']
        else:
            args.output = os.path.join(
                args.output, time_string) if time_string else args.output
            cfg['data']['output'] = args.output
            self.output = args.output

        #根据命令行参数 args.output 和配置文件中的输出目录，确定最终的输出目录。
        #如果 args.output 未指定，则使用配置文件中的输出目录，并在目录名后附加时间字符串（如果有）。
        #否则，使用命令行参数指定的输出目录，并同样附加时间字符串（如果有）

        if args.wandb:
            cfg['wandb'] = True
        elif args.no_wandb:
            cfg['wandb'] = False
        if args.input_folder:
            cfg["data"]["input_folder"] = args.input_folder

        #如果命令行参数中指定了 --wandb，则启用 Weights and Biases。
        #如果命令行参数中指定了 --no_wandb，则禁用 Weights and Biases。
        #如果命令行参数中指定了输入目录 --input_folder，则更新配置文件中的输入目录。
    
        self.cfg = cfg
        if cfg.get("wandb"):
            raise ValueError("Use --no_wandb with the native Windows single-process runner.")
        if cfg["tracking"]["device"] != cfg["mapping"]["device"]:
            raise ValueError("Set tracking and mapping to the same CUDA device.")
        self.local_map = True
        self.ckptsdir = os.path.join(self.output, 'ckpts')
        os.makedirs(self.output, exist_ok=True)
        os.makedirs(self.ckptsdir, exist_ok=True)
        os.makedirs(f'{self.output}/mesh', exist_ok=True)
        if cfg['mapping']['save_rendered_image']:
            os.makedirs(f'{self.output}/rendered_image', exist_ok=True)
        #创建检查点目录、网格目录和渲染图像目录（如果配置中启用了保存渲染图像）。

        self.H, self.W, self.fx, self.fy, self.cx, self.cy = cfg['cam']['H'], cfg['cam'][
            'W'], cfg['cam']['fx'], cfg['cam']['fy'], cfg['cam']['cx'], cfg['cam']['cy']
        #从配置文件中读取相机的内参（图像高度、宽度、焦距、主点坐标）。
        self.update_cam()
        #调用 update_cam 方法更新相机参数（如裁剪边缘或调整尺寸）

        model = config.get_model(cfg)
        # 使用配置文件中的信息获取模型实例。
        self.shared_decoders = model
        # 将模型实例存储为共享解码器，供跟踪和映射进程共享

        # self.load_pretrain(cfg)
        #调用 load_pretrain 方法加载预训练模型的权重到共享解码器中。

        self.frame_reader = get_dataset(cfg, args, device=cfg['mapping']['device'])
        self.n_img = len(self.frame_reader)
        if self.n_img < 1:
            raise RuntimeError(f"No RGB-D frames in {cfg['data']['input_folder']}")
        print(f"Windows CUDA grid | {self.n_img} frames | {torch.cuda.get_device_name()}")

        self.estimate_c2w_list = torch.zeros((self.n_img, 4, 4))
        self.gt_c2w_list = torch.zeros_like(self.estimate_c2w_list)
        self.idx = torch.zeros(1, dtype=torch.int32)
        self.mapping_idx = torch.zeros_like(self.idx)
        self.exposure_feat = torch.zeros((1, cfg['model']['exposure_dim'])).normal_(
            mean=0, std=0.01).to(cfg['mapping']['device'])
        if share_decoders:
            self.shared_decoders.to(cfg['mapping']['device'])

        self.npc = NeuralPointCloud(cfg)
        self.renderer = Renderer(cfg, args, self)
        self.mapper = Mapper(cfg, args, self)
        self.tracker = Tracker(cfg, args, self)
        self.print_output_desc()
        #初始化渲染器、映射器和跟踪器：

    def print_output_desc(self):
        print("")
        print(f"⭐️ INFO: The output folder is {self.output}")
        if 'Demo' in self.output:
            print(
                f"⭐️ INFO: The GT, generated and residual depth/color images can be found under " +
                f"{self.output}/vis/")
        else:
            print(
                f"⭐️ INFO: The GT, generated and residual depth/color images can be found under " +
                f"{self.output}/tracking_vis/ and {self.output}/mapping_vis/")
        print(f"⭐️ INFO: The mesh can be found under {self.output}/mesh/")
        print(
            f"⭐️ INFO: The checkpoint can be found under {self.output}/ckpts/")

    def update_cam(self):
        """
        Update the camera intrinsics according to pre-processing config, 
        such as resize or edge crop.
        """
        if 'crop_size' in self.cfg['cam']:
            crop_size = self.cfg['cam']['crop_size']
            sx = crop_size[1] / self.W
            sy = crop_size[0] / self.H
            self.fx = sx*self.fx
            self.fy = sy*self.fy
            self.cx = sx*self.cx
            self.cy = sy*self.cy
            self.W = crop_size[1]
            self.H = crop_size[0]

        if self.cfg['cam']['crop_edge'] > 0:
            self.H -= self.cfg['cam']['crop_edge']*2
            self.W -= self.cfg['cam']['crop_edge']*2
            self.cx -= self.cfg['cam']['crop_edge']
            self.cy -= self.cfg['cam']['crop_edge']

    def load_pretrain(self, cfg):
        """
        Load parameters of pretrained ConvOnet checkpoints to the decoders.

        Args:
            cfg (dict): parsed config dict
        """

        ckpt = torch.load(cfg['pretrained_decoders']['middle_fine'],
                          map_location=cfg['mapping']['device'])
        middle_dict = {}
        fine_dict = {}
        for key, val in ckpt['model'].items():
            if ('decoder' in key) and ('encoder' not in key):
                if 'coarse' in key:
                    key = key[8+7:]
                    middle_dict[key] = val
                elif 'fine' in key:
                    key = key[8+5:]
                    fine_dict[key] = val
        self.shared_decoders.geo_decoder.load_state_dict(
            middle_dict, strict=False)

    def run(self):
        setup_seed(self.cfg["setup_seed"])
        print('npmvslam Windows: local CUDA grid + tiny-cuda-nn HashGrid')
        frames = self.tracker.mapping_frames(self.time_string)
        self.mapper.run(self.time_string, tracked_frames=isolated_tracking(
            frames, self.cfg['mapping']['device']))
