# NPMV-SLAM

NPMV-SLAM is an RGB-D dense SLAM research project combining neural point-cloud features and multi-resolution hash encoding for tracking, mapping and differentiable rendering.

The method is described in [the NPMV-SLAM paper](https://doi.org/10.3390/ijgi15050210). See NOTICE and LICENSE for source attribution and license information.

## Core features

The main contribution is a **hybrid neural scene representation**. NPMV-SLAM combines local features interpolated from neural points with continuous multi-resolution voxel features from a spatial hash grid. The combined features predict geometry and color. Differentiable RGB-D rendering then provides residuals for camera tracking and online mapping.

## Windows setup

1. Prepare a Python environment with the project dependencies. The reference environment uses Python 3.10 and PyTorch 2.4.0+cu121. Install a compatible CUDA toolkit with nvcc and Visual Studio Build Tools with the C++ workload.
2. Open the Visual Studio x64 Developer Command Prompt and activate your Python environment. Set CUDA_HOME to the toolkit directory if needed and set TCNN_CUDA_ARCHITECTURES to your GPU compute capability without the decimal point.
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
