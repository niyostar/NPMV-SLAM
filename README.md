# NPMV-SLAM

NPMV-SLAM is an RGB-D dense SLAM research project combining neural point-cloud features and multi-resolution hash encoding for tracking, mapping and differentiable rendering. This Windows CUDA source draft is exported from Git commit 9554996.

The method is described in [the NPMV-SLAM paper](https://doi.org/10.3390/ijgi15050210). See NOTICE and LICENSE for source attribution and license information.

## Core features

The main contribution is a **hybrid neural scene representation**. NPMV-SLAM combines local features interpolated from neural points with continuous multi-resolution voxel features from a spatial hash grid. The combined features predict geometry and color. Differentiable RGB-D rendering then provides residuals for camera tracking and online mapping.

## Release status

This is a source-only research snapshot. Dependencies, datasets, pretrained weights and compiled CUDA extensions are excluded. Installation on a clean machine has not been verified. Review RELEASE_CHECKLIST.md before publication.

## Reported Room0 experiment

The full 2000-frame experiment used configs/experiments/room0_track_full.yaml, a two-block decoder and adaptive tracking. It recorded 2399.59 seconds online, 0.4638 cm ATE RMSE, 34.02 dB PSNR, 0.9817 MS-SSIM and 0.0728 LPIPS. These figures describe a single run. Online time includes tracking and mapping and excludes final rendering and evaluation. Input data, seed, evaluation protocol and environment must match for reproducibility. Experiment outputs are not included.

The default Replica configuration uses a five-block decoder. Select the experiment configuration explicitly to reproduce the reported setup.

## Getting started

The original environment used Windows, Python 3.10, PyTorch 2.4.0+cu121. A compatible CUDA toolkit, Visual Studio Build Tools, tiny-cuda-nn source and other project dependencies are required. From the Visual Studio x64 Developer Command Prompt, activate your Python environment, set CUDA_HOME if needed, and run `native\rebuild.cmd C:\path\to\tiny-cuda-nn`. Set TCNN_CUDA_ARCHITECTURES to your GPU compute capability without a decimal point. Dependencies and build steps still need clean-machine verification.

Set NPMVSLAM_PYTHON to your Python interpreter and pass the path to Replica room0.

~~~powershell
$env:NPMVSLAM_PYTHON = 'C:\path\to\python.exe'
.\run_windows.cmd configs/experiments/room0_track_full.yaml --input_folder 'D:\Replica\room0' --frames 26 --no-refine --no-mesh --neighbor-cache-mb 0
~~~

Omit --frames 26, --no-refine and --no-mesh for a full sequence with refinement and mesh generation. See run.py --help and docs/tracking-experiment.md. Results are saved in timestamped directories under the configured output path.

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

## Running tests

Run from the repository root in the active Python environment.

~~~bash
python -m unittest discover -s tests -p "test_*.py" -v
~~~

After building the native CUDA extensions and installing tiny-cuda-nn:

~~~bash
python tests/verify_windows.py
python tests/decoder_layout.py
~~~

These checks cover CUDA neighbor search, gradient behavior and decoder layouts. For the optional shared-ray experiment, build the surface extension with `native/build_surface.cmd` and run `python -m tests.verify_surface <checkpoint.tar>` with a trusted checkpoint.

## Citation and license

Please cite NPMV-SLAM using the publication metadata at the DOI above. The source tree contains an Apache-2.0 license and attribution details in NOTICE. Third-party dependencies, datasets, pretrained models and build tools have their own terms.
