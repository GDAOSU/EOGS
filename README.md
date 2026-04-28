# EOGS

List of tools and scripts developped while prepping a Gaussian-splatting version of EO-NeRF

## How to install

* Create a conda environment
```bash
conda create -n eogs python=3.10
conda activate eogs
```
* Install pytorch and torchvision
```bash
pip install torch torchvision
```
* Install packages in `requirements.txt` 
```bash
pip install -r requirements.txt
```
* Install 3DGS CUDA kernels
```bash
pip install src/gaussiansplatting/submodules/diff-gaussian-rasterization
pip install src/gaussiansplatting/submodules/simple-knn
```

## How to create dataset
Download the dataset from the GitHub Release page: [dataset_v01](https://github.com/mezzelfo/EOGS/releases/download/dataset_v01/data.zip)

Extract the dataset in the `data` folder (`unzip -q data.zip -d data`). The structure should look like this:
```
EOGS/
├── data/
│   ├── images/
│   │   ├── JAX_004/
│   │   │   ├── JAX_004_006_RGB.tif
│   │   │   ├── JAX_004_007_RGB.json
│   │   │   ...
|   │   ├── JAX_068/
|   │   ...
│   ├── rpcs/
│   │   ├── JAX_004/
│   │   │   ├── JAX_004_006_RGB.json
│   │   │   ├── JAX_004_007_RGB.json
│   │   │   ...
│   │   │   ├── test.txt
│   │   │   └── train.txt
|   │   ├── JAX_068/
|   │   ...
│   ├── truth/
│   │   ├── JAX_004/
│   │   │   ├── JAX_004_CLS.tif
│   │   │   ├── JAX_004_DSM.txt (optional)
│   │   │   └── JAX_004_DSM.tif
|   │   ├── JAX_068/
|   │   ...
│   ├── README.md/
```

Copy the dataset DFC2019 and root_dir in a _datasets_ folder. Then run the following commands to create the affine approximations of the camera models:
```bash
python scripts/dataset_creation/to_affine.py --scene_name JAX_004
python scripts/dataset_creation/to_affine.py --scene_name JAX_068
python scripts/dataset_creation/to_affine.py --scene_name JAX_214
python scripts/dataset_creation/to_affine.py --scene_name JAX_260
python scripts/dataset_creation/to_affine.py --scene_name IARPA_001
python scripts/dataset_creation/to_affine.py --scene_name IARPA_002
python scripts/dataset_creation/to_affine.py --scene_name IARPA_003
```

## How to reproduce the results
Run the following command to reproduce the results of Table 1 in the [paper](https://arxiv.org/pdf/2412.13047) (be aware that different initial random seeds in `src/gaussiansplatting/utils/general_utils.py/safe_state` will lead to potentially different results):
```bash
bash train.sh reproduceMain
```

## SatSplat experiment harness

This fork keeps local research instrumentation inside the EOGS submodule. The default config preserves vendored EOGS behavior:

```bash
python src/gaussiansplatting/train.py --source_path data/affine/JAX_004 --model_path output/JAX_004
```

Typed experiment config can be supplied with `--experiment_config`:

```bash
python src/gaussiansplatting/train.py \
  --source_path data/affine/JAX_004 \
  --model_path output/JAX_004_gsplat_probe \
  --experiment_config configs/experiment/gsplat_projection_probe.json
```

The active resolved config is written to `experiment_config.json` under the run output directory. The config schema currently has four sections:

* `render`: backend selection. `diff_gaussian` is the default; `gsplat` is opt-in and imports gsplat only when selected.
* `camera`: camera/shadow semantic variants under study. `vendored` keeps original EOGS behavior; `chart`, `reprojection`, and `invert_z` enable chart/reprojection experiments. Shadow modes include `vendored`, `roundtrip_guard`, `invertz_basis_only`, and `satsplat_invert_z`.
* `diagnostics`: step-gated JSONL/PT outputs for loss schedule, render support, prune-boundary, and support-trace experiments. `loss_schedule.jsonl` records each loss term's active state, raw value, weight, weighted contribution, and total-loss residual.
* `pruning`: typed prune controls. The default keeps the vendored opacity-logit threshold of `-6.0`.
* `loss_schedule`: typed start/weight overrides for EOGS loss terms.

Environment overrides are supported for compatibility with older probes: `EOGS_EXPERIMENT_CONFIG`, `EOGS_RENDER_BACKEND`, `EOGS_GSPLAT_PATH`, `EOGS_GSPLAT_PROJECTION_DIAGNOSTICS`, `EOGS_CAMERA_SEMANTICS`, `EOGS_CAMERA_SEMANTIC_SWAPS`, `EOGS_SHADOW_SEMANTICS`, `EOGS_DIAGNOSTICS`, `EOGS_DIAGNOSTIC_STEPS`, `EOGS_DIAGNOSTICS_DIR`, `EOGS_RENDER_DIAGNOSTICS`, `EOGS_PRUNE_DIAGNOSTICS`, `EOGS_SUPPORT_TRACE`, `EOGS_PRUNE_LOGIT_THRESHOLD`, `EOGS_PRUNE_START_ITER`, `EOGS_PRUNE_STOP_AFTER_ITER`, and `EOGS_DISABLE_PRUNE`. Legacy names such as `EOGS_RENDER_DIAG_STEPS`, `EOGS_PRUNE_BOUNDARY_DIAG_STEPS`, and `EOGS_SUPPORT_TRACE_DIAG_STEPS` are mapped into the same typed diagnostics config.

### Local 30k DSM trajectory run

The SatSplat-local 30k DSM trajectory scripts live under `local_scripts/` so the
experiment platform stays scoped to this EOGS submodule. From the SatSplat repo
root, a dry run can be inspected with:

```bash
pixi run -e eogs python thirdparty/EOGS/local_scripts/run_30k_dsm_trajectory.py --dry-run --no-smoke-first
```

The full gsplat-only run writes to `ignore/EOGS_runs/eogs_gsplat30k_<timestamp>/`:

```bash
pixi run -e eogs python thirdparty/EOGS/local_scripts/run_30k_dsm_trajectory.py
```

After or during a resumable run, rebuild the summary products with:

```bash
pixi run -e eogs python thirdparty/EOGS/local_scripts/collect_30k_metrics.py --run-root ignore/EOGS_runs/<run>
pixi run -e eogs python thirdparty/EOGS/local_scripts/make_dsm_animation.py --run-root ignore/EOGS_runs/<run>
pixi run -e eogs python thirdparty/EOGS/local_scripts/make_30k_report.py --run-root ignore/EOGS_runs/<run>
```

# FAQ

> [!TIP]
> if `No module named 'torch'` when install: `submodules/diff-gaussian-rasterization`, `pip install --upgrade setuptools wheel packaging`
 
> [!TIP]
> if `KeyError: 'centerofscene_ECEF` while running the code: regenerate the camera models (see [dataset creation](#how-to-create-dataset))

> [!TIP]
> When using uv: if `No module named 'torch'` when install: `submodules/diff-gaussian-rasterization`, `--no-build-isolation` (recommended by the latest uv version)
