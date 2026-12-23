# NPMV-SLAM

**Dense RGB-D SLAM Based on a Hybrid Representation of Neural Point Clouds and Multi-Resolution Voxels**

[Paper · ISPRS International Journal of Geo-Information](https://doi.org/10.3390/ijgi15050210) · [Apache 2.0](LICENSE)

## Overview

NPMV-SLAM combines **neural point-cloud features** with **learnable multi-resolution hash positional encoding** for dense RGB-D SLAM. Neural points anchor local geometry and appearance, while the hash grid encodes continuous spatial features at multiple scales. The decoder combines these features to predict geometry and color. Differentiable RGB-D rendering provides residuals for camera tracking and online mapping.

## Experiments on Replica

### Qualitative comparison

<a href="assets/replica_comparison.svg"><img src="assets/replica_comparison.svg" width="960" alt="Qualitative rendering comparison on Replica Room 0, Office 0, and Room 1"></a>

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

A clean-machine build has yet to be verified.

## Run NPMV-SLAM

After setup, download a dataset from the links below. Run this Room0 smoke test from the repository root with the Python environment active.

~~~powershell
.\run_windows.cmd configs/Replica/room0.yaml --input_folder 'D:\Replica\room0' --frames 26 --no-refine --no-mesh
~~~

For the full sequence, omit the three options at the end. The launcher uses the active Python interpreter, with an optional override through NPMVSLAM_PYTHON. Results are saved in a timestamped subdirectory of the configured output path.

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

## Citation and license

Please cite NPMV-SLAM using the publication metadata at the DOI above. The source tree contains an Apache-2.0 license and attribution details in NOTICE. Third-party dependencies, datasets, pretrained models and build tools have their own terms.
