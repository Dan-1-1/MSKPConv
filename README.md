# MSKPConv

**MSKPConv: ICESat-2 Photon Classification for Sentinel-2 Shallow-Water DEM Reconstruction**

This repository provides the code, trained models, labeled photon profiles, and experiment records for an end-to-end shallow-water bathymetry workflow. It combines ICESat-2 photon classification and physical corrections with Sentinel-2 feature matching and regional bathymetric inversion.

## What is included

- **Photon-classification data:** 220 labeled ATL03 CSV profiles used in the experiments, 17 preserved historical source/alias CSV files, and four labeled external-test ATL24 files. The exact experimental file membership and split are recorded in `splits/photon_classification/`.
- **Classification code and weights:** MSKPConv preprocessing, training, evaluation, and prediction code, plus baseline model implementations and checkpoints under `code/mskpconv/`, `code/baseline_classification/`, and `models/classification/`.
- **Physical correction and matching code:** ICESat-2 refraction-correction utilities in `code/photon_correction/`; NOAA tide normalization, Sentinel-2 scene selection, and ICESat-2-to-image matching utilities in `code/image_matching/`.
- **Bathymetric inversion:** the ten-region experiment workflows, configurations, regional-adaptation and model-selection analyses, and ConvexBlend inference code under `code/ten_region_bathymetry/`.
- **Reproducibility records:** exact photon-file and inversion-row splits, fold assignments, experiment configurations, model-weight manifests, and release checks in `splits/`, `models/WEIGHTS_MANIFEST.json`, and `docs/REPRODUCIBILITY.md`.
- **Trained inversion models:** the ConvexBlend metadata and smaller base-model weights are in `models/convexblend/`. The complete final ConvexBlend bundle, including its large random-forest checkpoint, is available from the [v2.0.0 GitHub Release](https://github.com/Dan-1-1/MSKPConv/releases/tag/v2.0.0).

## Results at a glance

### ICESat-2 photon classification

Representative along-track profiles from the ten study regions show the classified land, sea-surface, seabed, and noise photons, together with corrected seabed returns.

<p align="center">
  <img src="assets/icesat2_photon_classification_examples.png" alt="Representative MSKPConv photon classification profiles across ten study regions" width="820">
</p>

### Sentinel-2 bathymetric reconstruction

The maps compare Sentinel-2 scenes, CUDEM reference depths, and ConvexBlend-predicted depths across the ten study regions.

<p align="center">
  <img src="assets/ten_region_bathymetry_reconstruction.png" alt="Sentinel-2 scenes, CUDEM reference depths, and ConvexBlend-predicted bathymetry across ten study regions" width="900">
</p>

## Repository layout

```text
code/
  mskpconv/                    MSKPConv preprocessing, training, and inference
  baseline_classification/     Classification baselines and ablation experiments
  photon_correction/           ICESat-2 refraction correction and validation
  image_matching/              Tide normalization and ICESat-2/Sentinel-2 matching
  ten_region_bathymetry/       Regional inversion, ConvexBlend, and evaluation workflows
data/
  Train/ Val/ Test/             Labeled ATL03 photon profiles
  ATL24_Test/                   Labeled ATL24 external-test profiles
models/
  classification/               MSKPConv and baseline checkpoints
  convexblend/                  ConvexBlend metadata and released model files
splits/                        Classification and inversion split manifests
docs/                          Reproducibility and data-availability notes
assets/                        Figures displayed in this README
```

## Installation

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on Linux/macOS), then install and verify the release:

```bash
python -m pip install -r requirements.txt
python scripts/download_convexblend_weights.py
python scripts/verify_release.py
```

For CUDA, install a PyTorch build compatible with the local CUDA driver. The default dependency installation may select a CPU build.

## Run photon-classification inference

```bash
python code/mskpconv/evaluate_mskpconv.py \
  --checkpoint models/classification/mskpconv/mskpconv_best.pth \
  --test-dir data/Test
```

The train/validation/test file allocation is recorded in `splits/photon_classification/files.csv`, including file sizes, row counts, and SHA-256 hashes.

## Run ConvexBlend inference

The inference script accepts a CSV or Parquet feature table and an aligned NumPy array of Sentinel-2 image patches. The patch array has shape `[N, 4, 11, 11]` in B02/B03/B04/B08 order. The output table contains each base-model prediction and the final convex combination.

```bash
python code/ten_region_bathymetry/predict_convexblend.py \
  --input features.parquet \
  --patches sentinel2_patches.npy \
  --output predictions.parquet
```

The tabular input must contain `B02`, `B03`, `B04`, `B08`, `NDWI`, `Blue_Green_LogRatio`, `Blue_Red_LogRatio`, and `Green_Red_LogRatio`.

## Reproduce the main experiment

The archived configuration is under `code/ten_region_bathymetry/experiment_1_main/config.yaml`. On a new machine, update only `workspace_root`, `data_root`, `output_root`, and `model_output_root`; retain the documented seeds, folds, spatial buffer, features, and model hyperparameters to reproduce the reported protocol.

```bash
python code/ten_region_bathymetry/experiment_1_main/run.py qc --run-id RUN_ID
python code/ten_region_bathymetry/experiment_1_main/run.py prepare --run-id RUN_ID
python code/ten_region_bathymetry/experiment_1_main/run.py split --run-id RUN_ID
python code/ten_region_bathymetry/experiment_1_main/run.py train --run-id RUN_ID
python code/ten_region_bathymetry/experiment_1_main/run.py report --run-id RUN_ID
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for split provenance, model-weight provenance, and input-data requirements.

## Data not included in this repository

Large upstream products are not duplicated here: raw ATL03/ATL24 HDF5 files, Sentinel-2 imagery, reference DEM rasters, and derived full-scene GeoTIFF products. These products must be obtained from their original providers or the sources documented in the reproducibility notes. The repository contains the code and manifests needed to identify the experimental photon files, splits, model configuration, and released weights.
