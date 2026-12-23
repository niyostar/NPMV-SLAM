# NPMV-SLAM

**Dense RGB-D SLAM Based on a Hybrid Representation of Neural Point Clouds and Multi-Resolution Voxels**

[![Paper](https://img.shields.io/badge/Paper-ISPRS%20IJGI-245a81)](https://doi.org/10.3390/ijgi15050210) [![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)](environment.yml) [![PyTorch 2.4](https://img.shields.io/badge/PyTorch-2.4-EE4C2C)](environment.yml) [![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1-76B900)](environment.yml) [![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

## Overview

NPMV-SLAM combines **neural point-cloud features** with **learnable multi-resolution hash positional encoding** for dense RGB-D SLAM. Neural points anchor local geometry and appearance, while the hash grid encodes continuous spatial features at multiple scales. The decoder combines these features to predict geometry and color. Differentiable RGB-D rendering provides residuals for camera tracking and online mapping.

![NPMV-SLAM system overview](assets/pipeline.png)

*System overview from Figure 1 of [Huang et al. (2026)](https://doi.org/10.3390/ijgi15050210), CC BY 4.0.*

## Experiments on Replica

### Qualitative comparison

<a href="assets/replica_comparison.png"><img src="assets/replica_comparison.png" width="960" alt="Qualitative rendering comparison on Replica Room 0, Office 0, and Room 1"></a>

The comparison highlights the window grid in Room 0, the tablet display in Office 0, and the wooden cabinet in Room 1.

### Quantitative rendering results

Published results on Replica from [Table 3 of the NPMV-SLAM paper](https://www.mdpi.com/2220-9964/15/5/210#table_body_display_ijgi-15-00210-t003).

| Method | Metric | Room 0 | Room 1 | Office 0 | Average |
|---|---|---:|---:|---:|---:|
| **NPMV-SLAM** | PSNR ↑ | **34.33** | **36.37** | **37.45** | **36.05** |
| | SSIM ↑ | **0.987** | **0.977** | **0.985** | **0.983** |
| | LPIPS ↓ | **0.127** | **0.109** | **0.096** | **0.111** |
| Point-SLAM | PSNR ↑ | 31.21 | 33.99 | 35.21 | 33.47 |
| | SSIM ↑ | 0.932 | 0.973 | 0.971 | 0.959 |
| | LPIPS ↓ | 0.135 | 0.149 | 0.119 | 0.134 |
| E-SLAM | PSNR ↑ | 27.54 | 29.55 | 29.83 | 28.97 |
| | SSIM ↑ | 0.880 | 0.884 | 0.886 | 0.883 |
| | LPIPS ↓ | 0.189 | 0.183 | 0.181 | 0.184 |
| NICE-SLAM | PSNR ↑ | 19.26 | 21.63 | 21.46 | 20.78 |
| | SSIM ↑ | 0.789 | 0.779 | 0.783 | 0.784 |
| | LPIPS ↓ | 0.241 | 0.250 | 0.247 | 0.246 |

Across these three scenes, NPMV-SLAM improves average PSNR over Point-SLAM by **2.58 dB**.

### Tracking accuracy

Replica ATE RMSE in cm from [Table 1](https://www.mdpi.com/2220-9964/15/5/210#table_body_display_ijgi-15-00210-t001).

| Method | Room 0 | Room 1 | Room 2 | Office 0 | Office 1 | Office 2 | Office 3 | Office 4 | Avg. ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NPMV-SLAM** | 0.34 | 0.56 | 0.22 | 0.34 | 0.44 | 0.50 | 0.48 | 0.83 | **0.46** |
| E-SLAM | 0.71 | 0.87 | 1.21 | 0.56 | 0.57 | 0.56 | 0.70 | 0.60 | 0.72 |
| Point-SLAM | 0.54 | 0.96 | 1.24 | 0.52 | 0.69 | 0.97 | 1.66 | 1.47 | 1.01 |
| Co-SLAM | 0.77 | 0.89 | 1.27 | 0.57 | 0.63 | 2.08 | 1.51 | 0.72 | 1.06 |
| NICE-SLAM | 2.95 | 1.81 | 2.17 | 1.05 | 1.00 | 1.99 | 4.19 | 7.46 | 2.83 |

### 3D reconstruction

Replica averages from [Table 4](https://www.mdpi.com/2220-9964/15/5/210#table_body_display_ijgi-15-00210-t004).

| Method | Depth L1 (cm) ↓ | Precision (%) ↑ | Accuracy (cm) ↓ |
|---|---:|---:|---:|
| **NPMV-SLAM** | **0.45** | **97.5** | **0.51** |
| Point-SLAM | 0.82 | 88.4 | 0.71 |
| E-SLAM | 1.20 | 63.6 | 0.84 |
| Co-SLAM | 1.45 | 29.8 | 2.00 |
| NICE-SLAM | 2.83 | 15.32 | 3.40 |

## Windows setup

1. Install a compatible CUDA toolkit with nvcc and Visual Studio Build Tools with the C++ workload. In the Visual Studio x64 Developer Command Prompt, create the Conda environment from the repository root.

   ~~~cmd
   conda env create -f environment.yml
   conda activate npmvslam
   ~~~

   The environment uses Python 3.10 and PyTorch 2.4.0+cu121.
2. With the Conda environment active, set CUDA_HOME to the toolkit directory if needed and set TCNN_CUDA_ARCHITECTURES to your GPU compute capability without the decimal point.
3. From the repository root, run the following command with the path to the tiny-cuda-nn source checkout. This builds the HashGrid encoder and the project CUDA extensions.

~~~cmd
native\rebuild.cmd C:\path\to\tiny-cuda-nn
~~~

The Windows reference runs used Python 3.10 and PyTorch 2.4.0+cu121, with the native extensions built using Visual Studio 2022 Build Tools.

## Run NPMV-SLAM

Extract Room0 to `datasets/Replica/room0`. Run from the repository root with the Conda environment activated.

**Quick test (26 frames)**

~~~powershell
.\run_windows.cmd configs/Replica/room0.yaml --frames 26 --no-refine --no-mesh
~~~

**Full Room0 sequence (2,000 frames)**

~~~powershell
.\run_windows.cmd configs/experiments/room0_track_full.yaml --mesh --no-mesh-eval --neighbor-cache-mb 0
~~~

The full run writes trajectory and rendering metrics and a TSDF mesh to a timestamped output directory. It uses the released Windows experiment preset. The tables above report the published experiments, which use their own settings and evaluation protocol. For mesh scoring, download the [culled Replica reference meshes](https://github.com/cvg/nice-slam#reconstruction-error), place `room0.ply` in `cull_replica_mesh/`, and omit `--no-mesh-eval`.

The released presets initialize the scene model without `pretrained/middle_fine.pt`. That path is reserved for the legacy decoder-loading helper. Use `--input_folder` if your dataset is stored elsewhere.

## Datasets

Download datasets separately and comply with their respective research terms:

- [Replica Dataset and research terms](https://github.com/facebookresearch/Replica-Dataset). The rendered RGB-D Replica sequences used by this project are available through the [NICE-SLAM data instructions](https://github.com/cvg/nice-slam#replica). Cite the data source as requested there.
- [TUM RGB-D dataset downloads](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download).
- [ScanNet official dataset and access instructions](https://github.com/ScanNet/ScanNet). ScanNet requires an access agreement.

A copy of the Replica room0 RGB-D sequence and trajectory is provided in the [room0 release](https://github.com/niyostar/NPMV-SLAM/releases/tag/room0-data-v1). Review the included research terms before use.

For Replica room0, set --input_folder to the directory containing traj.txt and results/ with frame*.jpg and depth*.png.

## Project layout

- npmvslam/tracking and npmvslam/mapping contain the SLAM pipeline.
- npmvslam/networks and npmvslam/rendering contain field decoding and volume rendering.
- npmvslam/cuda and native contain CUDA interfaces and kernels.
- configs/experiments contains experiment configurations.
- tests contains functional and CUDA validation scripts.

## Verification

After completing Windows setup, run these commands separately from the repository root.

~~~powershell
python -m unittest discover -s tests -p "test_*.py" -v
python tests/verify_windows.py
python tests/decoder_layout.py
~~~

The first command runs the unit tests. The other commands check the compiled CUDA extensions and decoder layouts on an NVIDIA GPU.

## Citation

~~~bibtex
@article{huang2026npmvslam,
  author  = {Huang, Qicheng and Zhang, Ruiju and Wang, Jian},
  title   = {Dense {SLAM} System Based on Hybrid Representation of Neural Point Cloud and Multi-Resolution Voxel ({NPMV-SLAM})},
  journal = {ISPRS International Journal of Geo-Information},
  year    = {2026},
  volume  = {15},
  number  = {5},
  pages   = {210},
  doi     = {10.3390/ijgi15050210}
}
~~~

## Acknowledgements and license

Thanks to the authors of [Point-SLAM](https://github.com/eriksandstroem/Point-SLAM), [NICE-SLAM](https://github.com/cvg/nice-slam), and [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code license and attribution. For questions or bug reports, please open a [GitHub issue](https://github.com/niyostar/NPMV-SLAM/issues).
