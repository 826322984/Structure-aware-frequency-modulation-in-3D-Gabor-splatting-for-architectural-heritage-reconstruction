# Structure-aware frequency modulation in 3D Gabor splatting for architectural heritage reconstruction

[Installation](#installation) · [Data preparation](#data-preparation) · [Usage](#usage) · [Acknowledgements](#acknowledgements) · [License](#license)

This repository contains the PyTorch and CUDA implementation of **Structure-aware frequency modulation in 3D Gabor splatting for architectural heritage reconstruction**.

We reconstruct architectural heritage sites from multi-view photographs using 3D Gabor primitives. Our method modulates the frequency response of each primitive according to its projection in the image plane and uses structural cues to guide the reconstruction of fine details such as roof tiles and carved ornaments.

## Installation

The implementation requires Linux, an NVIDIA GPU, a CUDA toolkit with `nvcc`, and a compatible C++ compiler. Install PyTorch and torchvision for your CUDA environment before building the extensions.

```bash
python -m pip install -r requirements.txt
source activate.sh
bash build_extensions.sh
```

The [Gabor rasterizer](submodules/diff-gabor-rasterization) and [simple-knn](submodules/simple-knn) are included in this repository. Mesh extraction additionally requires Open3D.

## Data preparation

We use the same COLMAP scene layout as [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting#processing-your-own-scenes). Each scene contains undistorted photographs, camera parameters and a sparse reconstruction.

```text
scene/
├── images/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

## Usage

- [train.py](train.py) reconstructs a scene from registered images and sparse points.
- [render.py](render.py) renders a saved model and supports mesh extraction.
- [metrics.py](metrics.py) evaluates rendered images against reference views using PSNR, SSIM and LPIPS.

## Acknowledgements

Our work builds on [3D Gabor Splatting](https://github.com/haato-w/3d-gabor-splatting), [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). We thank the authors for making their implementations available.

## License

This code is provided for non-commercial research and evaluation under the [project license](LICENSE.md). See also the licenses for the [Gabor rasterizer](submodules/diff-gabor-rasterization/LICENSE.md), [simple-knn](submodules/simple-knn/LICENSE.md) and [GLM](submodules/diff-gabor-rasterization/third_party/glm/copying.txt).
