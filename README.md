<h1 align="center">Geo-ODGS</h1>

<p align="center">
  <strong>Geodesic Gaussian Splatting for 3D Scene Reconstruction from Omnidirectional Images</strong>
</p>

<p align="center">
  Dahyun Kang · Jiyeop Kim · Jongwoo Lim<br>
  Robot Vision Lab, Seoul National University
</p>

<p align="center">
  <a href="docs/Geo-ODGS.pdf"><strong>Paper (PDF)</strong></a>
  · <a href="#method">Method</a>
  · <a href="#results">Results</a>
  · <a href="#getting-started">Getting Started</a>
  · <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/kernel-contours.webp" width="960" alt="A spherical footprint beside the ERP kernel contours of Geo-ODGS and ODGS at three latitudes.">
  <br><sub><strong>Figure 2. Kernel contours in ERP coordinates.</strong> The difference between Geo-ODGS and ODGS increases with latitude.</sub>
</p>

## Abstract

Geo-ODGS reconstructs 3D scenes from registered 360° panoramas and synthesizes novel views with a differentiable CUDA rasterizer. Equirectangular projection (ERP) distorts the footprint of a Gaussian, particularly near the poles and for large splats. Geo-ODGS maps each pixel ray via the spherical logarithmic map and projects the Gaussian covariance into the same local tangent frame.

## Method

<p align="center">
  <img src="assets/method-overview.webp" width="960" alt="Geo-ODGS rasterizer: exact culling removes non-contributing tiles and pixels, and the spherical logarithmic kernel evaluates each Gaussian in the tangent plane at its mean ray; gradients of the photometric loss flow back to the Gaussians.">
</p>

- **Spherical log-map rasterization.** The log map preserves the angular distance from each pixel ray to the Gaussian's mean ray. The rasterizer evaluates the Gaussian in this tangent frame using a latitude-dependent low-pass covariance that accounts for ERP sampling.
- **Exact culling.** An orthographic lower bound rejects non-contributing pixel–Gaussian pairs before log-map evaluation. Opacity-aware geodesic bounds narrow the set of candidate tiles row by row. For a fixed model, culling produces bit-identical renders.
- **Distance-aware training.** The distance to each Gaussian's nearest training camera controls the split threshold and scales the position learning rate.

## Results

Quality, rendering speed, and training time are averaged over the **50 scenes** completed by all five configurations. The last column reports completion across **all 54 scenes** on a single RTX 4090 with 24 GB of VRAM. Each run uses 30,000 training iterations and full-resolution ERP images.

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | FPS ↑ | Train time ↓ (min) | Completed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360-GS | 21.41 | 0.779 | 0.321 | 35 | 44.5 | 54/54 |
| ODGS | 25.40 | 0.812 | 0.284 | 34 | 40.3 | 52/54 |
| OmniGS | 26.73 | 0.853 | 0.222 | **202** | **15.7** | 54/54 |
| Geo-ODGS† | 27.10 | 0.860 | 0.212 | 20 | 62.7 | 50/54 |
| **Geo-ODGS** | **27.40** | **0.863** | **0.197** | 170 | 17.9 | 54/54 |

Geo-ODGS† uses the spherical rasterizer with the shared ODGS training configuration. In the ablation, enabling exact culling alone gives a **5.2× rendering speedup** and **2.9× faster training**. The 360-GS benchmark uses the shared SfM initialization with its room-layout prior disabled. See Tables 2–4 and 6 in the paper for the reported comparisons.

### Qualitative comparison

<p align="center">
  <img src="assets/qualitative-comparison.webp" width="960" alt="Ground-truth panoramas and magnified crops from 360-GS, ODGS, OmniGS, and Geo-ODGS for OmniBlender, OmniPhotos, OmniScenes, 360Roam, and Ricoh360.">
</p>

Each row shows one test view from the paper. Red boxes identify the magnified regions, and PSNR is measured on the full panorama.

## Getting Started

### Installation

The provided [Conda environment](environment.yaml) targets Linux with Python 3.10 and PyTorch 2.1.2. To compile the CUDA extensions, use an NVIDIA GPU, the CUDA 11.8 toolkit with `nvcc`, and a compatible C++ compiler.

```bash
git clone https://github.com/dahyunk-snu/Geo-ODGS.git
cd Geo-ODGS

conda env create -f environment.yaml
conda activate geo-odgs
python -m pip install --no-build-isolation ./submodules/simple-knn ./submodules/geo-odgs-gaussian-rasterization
```

### Data

The benchmark uses ODGS-prepared data for **OmniBlender**, **OmniPhotos**, **OmniScenes**, **360Roam**, and **Ricoh360**. See the upstream instructions for downloads and 360Roam access. [ODGS dataset instructions](https://github.com/esw0116/ODGS#dataset)

Place each scene under `data/<dataset>/<scene>/`. Keep the ERP images, OpenMVG camera files, SfM point cloud, and train/test split files together.

```text
data/OmniPhotos/Coast/
├── images/
├── data_extrinsics.json
├── data_views.json
├── train.txt
├── test.txt
└── colorized.ply
```

The loader also accepts `pcd.ply` as the initial point cloud.

### Train, render, and evaluate

```bash
python train.py -s data/OmniPhotos/Coast -m output/Coast --eval -r 1
python render.py -m output/Coast --skip_train
python evaluate.py -m output/Coast
```

`--eval` holds out the views in `test.txt`, and `-r 1` preserves full resolution. Rendering and evaluation load the latest saved iteration by default. The evaluation writes PSNR, SSIM, VGG LPIPS, FPS, and Gaussian count to `output/Coast/results/results.tsv`.

To train and evaluate a whole dataset and aggregate its scene metrics, run its corresponding script in [`scripts/`](scripts/). This example processes every scene in `data/OmniPhotos/` and saves the summary to `output/OmniPhotos/results.tsv`.

```bash
python scripts/omniphotos_run.py -r 1
```

## Citation

```bibtex
@misc{kang2026geoodgs,
  title  = {Geo-ODGS: Geodesic Gaussian Splatting for 3D Scene Reconstruction from Omnidirectional Images},
  author = {Kang, Dahyun and Kim, Jiyeop and Lim, Jongwoo},
  year   = {2026},
  url    = {https://github.com/dahyunk-snu/Geo-ODGS}
}
```

## Acknowledgments and licenses

Geo-ODGS builds on the ODGS training pipeline and prepared datasets and the original 3D Gaussian Splatting rasterizer. [ODGS](https://github.com/esw0116/ODGS) · [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)

See the repository and rasterizer license files for their respective terms. [ODGS license](LICENSE) · [Inria/MPII Gaussian Splatting license](submodules/geo-odgs-gaussian-rasterization/LICENSE.md)
