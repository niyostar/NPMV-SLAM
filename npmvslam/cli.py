# Modified for npmvslam. See NOTICE for attribution and changes.
import argparse
import os
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.setdefault('PYTHONUTF8', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf8',errors='replace')
from datetime import datetime

from npmvslam import config
from npmvslam.pipeline.system import NPMVSLAM
from npmvslam.common import setup_seed



def main():
    parser = argparse.ArgumentParser(
        description='npmvslam | RGB-D mapping and camera tracking'
    )
    parser.add_argument('config', type=str, help='Path to config file.')
    parser.add_argument('--input_folder', type=str,
                        help='input folder, this have higher priority, can overwrite the one in config file')
    parser.add_argument('--output', type=str,
                        help='output folder, this have higher priority, can overwrite the one in config file')
    parser.add_argument('--execution', choices=['auto','local'],default='local')
    parser.add_argument('--no-refine', action='store_true', help='Skip final color refinement only')
    parser.add_argument('--render', action='store_true', help='Render the sequence even for TUM/ScanNet')
    parser.add_argument('--mesh', action='store_true', help='Render and integrate a TSDF mesh')
    parser.add_argument('--no-mesh', action='store_true', help='Skip mesh integration')
    parser.add_argument('--no-mesh-eval', action='store_true', help='Keep the TSDF mesh, skip full scene 3D metrics')
    parser.add_argument('--no-metrics', action='store_true', help='Skip LPIPS, MS-SSIM and PSNR')
    parser.add_argument('--torch-features', action='store_true',
                        help='Reference PyTorch local feature gather instead of CUDA kernels')
    parser.add_argument('--bf16-neighbors', action='store_true',
                        help='Use BF16 for the two neighbor color linear layers during mapping')
    parser.add_argument('--profile', action='store_true', help='Synchronized training phase timings')
    parser.add_argument('--neighbor-cache-mb', type=int,
                        help='GPU budget (MiB) for fixed-pose neighbor tables, 0 disables')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--no_wandb', action='store_true')

    def optional_int(string):
        return None if string == "None" else int(string)
    parser.add_argument("--stop", "--frames", type=optional_int,
                        help="stop after n frames")

    args = parser.parse_args()

    cfg = config.load_config(args.config, 'configs/defaults.yaml')

    if args.neighbor_cache_mb is not None:
        if args.neighbor_cache_mb < 0:
            parser.error('--neighbor-cache-mb must be nonnegative')
        cfg['mapping']['neighbor_cache_mb'] = args.neighbor_cache_mb
    if args.execution:
        cfg['mapping']['execution'] = args.execution
    setup_seed(cfg["setup_seed"])

    if args.stop is not None and args.stop < 1:
        parser.error('--frames must be a positive integer')
    if args.no_refine:
        cfg['mapping']['color_refine'] = False
    cfg['mapping']['cuda_features'] = not args.torch_features
    if args.bf16_neighbors:
        import torch
        if not torch.cuda.is_bf16_supported():
            parser.error('--bf16-neighbors requires CUDA BF16 support')
        cfg['mapping']['bf16_neighbors'] = True
    if args.profile:
        cfg['mapping']['profile_steps'] = True
    if args.mesh and args.no_mesh:
        parser.error('Choose either --mesh or --no-mesh')
    if args.render or args.mesh:
        cfg['render_datasets'] = [cfg['dataset']]
    if args.mesh:
        cfg['reconstruction_datasets'] = [cfg['dataset']]
    if args.no_mesh:
        cfg['reconstruction_datasets'] = []
    if args.no_mesh_eval:
        cfg['meshing']['eval_rec'] = False
    if args.no_metrics:
        cfg['rendering']['eval_img'] = False
    time_string = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    slam = NPMVSLAM(cfg, args, time_string=time_string)

    import json
    with open(os.path.join(slam.output, 'run_config.json'), 'w', encoding='utf8') as stream:
        json.dump({'arguments':vars(args), 'configuration':cfg}, stream, indent=2, ensure_ascii=False)
    slam.run()
    print("Results:", os.path.abspath(slam.output))


if __name__ == '__main__':
    main()
