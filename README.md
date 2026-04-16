# Misused Land Detector - Design Decisions

## Overview

This project detects misused land (surface parking lots, vacant lots) in Chicago wards from satellite imagery. It fetches Google Static Maps tiles for a given ward, runs detection, and exports results as KML for visualization in Google Earth.

## Architecture

### Two Detection Algorithms

The system supports two detection backends, selected via `APPLY_ALGORITHM`:

- **`claude_vision`** - Sends each tile to Claude Sonnet 4 via AWS Bedrock. Good for prototyping and zero-shot detection. Expensive at scale due to per-tile API cost and rate limits.
- **`sam`** - Fine-tuned SAM2 (Segment Anything Model 2) segmentation model. Runs locally or on GPU. Much faster and cheaper at scale once trained.

Both expose the same `detect()` interface returning `Detection` objects (label + polygon), so the rest of the pipeline is algorithm-agnostic.

### Tile-Based Processing

Satellite imagery is divided into fixed-size tiles at zoom level 18 (~0.6m/pixel at Chicago's latitude). Each tile is processed independently. This keeps memory bounded and parallelizes well. Tile coordinates map to lat/lng via Web Mercator projection for KML export.

## SAM2 Model Design

### Base Model: `sam2_hiera_tiny`

We use the smallest SAM2 variant (Hiera Tiny) rather than small/base/large. The tiny model is significantly faster for both training and inference with acceptable accuracy for this task. The model name is configured via `SAM2_MODEL_NAME` in `.env` so it can be swapped without code changes.

### Fine-Tuning Strategy

- **Encoder**: SAM2's Hiera image encoder, pretrained on SA-1B.
- **Frozen layers**: Stages 0 and 1 are frozen to preserve low-level feature extraction learned during pretraining.
- **Unfrozen layers**: Stages 2 and 3 are trainable so higher-level features can adapt to aerial/satellite imagery of urban land use.
- **Segmentation head**: A custom lightweight head (3x Conv2d + BatchNorm + ReLU layers) added on top of the encoder's multi-scale FPN features. Per-level 1x1 projections fuse FPN outputs by summation before the segmentation head decodes them.

This results in ~935K trainable parameters out of ~28M total (3.3%), keeping training fast while allowing meaningful adaptation.

### Loss Function: BCE + Dice

We use a combined loss of binary cross-entropy and Dice loss. Plain BCE alone causes the model to predict all-background on sparse masks (our masks typically cover <1% of pixels). Dice loss normalizes by the predicted + ground truth area, providing strong gradients even for small mask regions. This was validated empirically: BCE-only training produced a model that predicted empty masks everywhere despite low reported loss.

### Training at 1024x1024

SAM2's native image size is 1024x1024. We resize dataset images to this resolution during training so the encoder's positional embeddings and patch sizes operate as designed. An earlier attempt training at 640x640 produced models that failed completely at inference (which runs at 1024). The resolution mismatch between training and inference is not recoverable through post-processing.

### Training Infrastructure

Training runs on Google Colab (free T4 GPU) rather than locally on Mac M1 MPS. Key reasons:

- **MPS backward pass bug**: PyTorch's MPS backend has a known bug ([pytorch/pytorch#142344](https://github.com/pytorch/pytorch/issues/142344)) where channels-last tensors cause `RuntimeError: view size is not compatible` during Conv2d backward. We work around this with `.contiguous()` calls, but CUDA is more reliable.
- **Mixed precision**: `torch.autocast` with float16 works on CUDA but crashes on MPS during backward through SAM2's Hiera backbone. CUDA training uses float16 autocast + GradScaler for ~2x speedup.
- **Speed**: 60 epochs on a T4 takes ~80 minutes. The same run on M1 MPS (at float32, no autocast) would take ~10+ hours.

The Colab notebook (`colab_training.ipynb`) is self-contained. A helper script (`build_colab_zip.py`) reads the dataset JSONs, discovers all referenced image/mask files, and bundles them into a zip for upload. Path rewriting in the notebook converts absolute Mac paths to Colab working directory paths.

### MPS Compatibility Fix

For local inference on Mac, the Hiera encoder outputs feature maps via `permute(0, 3, 1, 2)` which creates channels-first views with channels-last memory layout. MPS Conv2d backward fails on these. The fix is a `.contiguous()` call on feature maps before they enter the Conv2d projection layers in `model.py`.

## Post-Processing Pipeline

Raw model output is a probability mask. Post-processing converts this into clean, usable polygons:

1. **Threshold** at 0.5 to produce binary mask.
2. **Morphological closing** (3 iterations with 8-connectivity structuring element) bridges small gaps between fragmented predictions.
3. **Hole filling** via `binary_fill_holes` produces solid regions.
4. **Small component removal**: Connected components below `VIZ_MIN_AREA_SQFT` (default 500 sq ft) are discarded. At zoom 18 / 41.8N latitude, each pixel is ~4 sq ft.
5. **Minimum-area rotated rectangle**: Each remaining component is replaced by its `cv2.minAreaRect` bounding box. Land parcels are almost always rectilinear, so this produces much cleaner geometry than the raw segmentation boundary.

### Cross-Tile Polygon Merge (Inference)

After per-tile detections are reprojected to geo coordinates, polygons are merged per label in geo-space before final KML output. This reduces seam fragmentation when one parking/vacant lot spans multiple adjacent tiles.

- Merge is controlled by `KML_MERGE_DISTANCE_METERS` (default `6.0`).
- Touching and near-touching polygons across tile seams are unioned into single geometries.

## Dataset

### Structure

Training data is a JSON list of `{"image": "/abs/path.png", "mask": "/abs/path.png"}` pairs. Images are 640x640 satellite tiles. Masks are binary (white = misused land, black = background). The dataset spans multiple wards (44, 48, 49) and is split into `train.json` (729 samples) and `val.json` (181 samples).

### Preprocessing Pipeline

The `algorithms/sam/preprocessing/` directory contains scripts for the full data prep pipeline:

- `prepare_masks.py` - Generates binary mask PNGs from polygon annotations
- `prepare_dataset.py` - Converts raw tiles + annotations into normalized dataset entries
- `merge_datasets.py` - Combines data from multiple wards/sources
- `split_dataset.py` - Creates train/val splits

## Configuration

All configuration is via environment variables (loaded from `.env`):

| Variable | Purpose | Default |
|---|---|---|
| `SAM2_MODEL_NAME` | Base model architecture | `sam2_hiera_tiny` |
| `TRAIN_EPOCHS` | Number of training epochs | `30` |
| `TRAIN_BATCH_SIZE` | Batch size for training | `8` |
| `TRAIN_LR` | Learning rate | `1e-4` |
| `VIZ_MAX_SAMPLES` | Samples to visualize | `5` |
| `VIZ_MIN_AREA_SQFT` | Min polygon area filter | `500` |
| `WARD_NUMBER` | Ward to process | - |
| `TILE_ZOOM` | Google Maps zoom level | `18` |
| `APPLY_ALGORITHM` | Detection backend | `sam` |

## Updating the Training Dataset

Adding new training data follows a five-step pipeline. Each step has a corresponding script in `algorithms/sam/preprocessing/`.

### 1. Fetch tiles for a new ward

Set `WARD_NUMBER` in `.env` to the new ward, then run `fetch_tiles.py`. This downloads 640x640 satellite tiles into `output/ward_<N>/tiles/`.

### 2. Annotate in Google Earth

Open the tiles in Google Earth (or any GIS tool) and draw polygons around misused land parcels. Export the annotations as a KML file and save it to `output/ward_<N>/training_data/training_data.kml`. This KML is the source of truth for labels.

### 3. Generate binary masks

```bash
python -m algorithms.sam.preprocessing.prepare_masks
```

Reads the KML polygons and rasterizes them into binary mask PNGs (white = misused land, black = background). One mask per tile, saved to `output/ward_<N>/tiles/masks/`.

### 4. Add negative masks (1 negative per 2 positives by default)

```bash
python -m algorithms.sam.preprocessing.augment_negative_masks
```

This step selects unannotated tiles and creates all-black masks (`0 = background`) so
the model learns true negatives. Selection order is:

1. hard negatives first (park/marina/lakefront/dense residential-like tiles)
2. random unannotated tiles to fill the remaining quota

Default ratio is `0.5` (`1:2` negatives:positives). Override as needed:

```bash
python -m algorithms.sam.preprocessing.augment_negative_masks --negative-to-positive-ratio 0.75
```

### 5. Build and split the dataset

```bash
python -m algorithms.sam.preprocessing.prepare_dataset
python -m algorithms.sam.preprocessing.split_dataset
```

`prepare_dataset` pairs each tile with its mask into `output/ward_<N>/tiles/dataset.json`. `split_dataset` shuffles and splits into `train.json` and `val.json` (80/20 by default, configurable via `VAL_SPLIT_RATIO`).

`split_dataset` is class-aware: it stratifies by mask type (`positive` vs `empty/negative`) so both train and val preserve class balance. It also writes an audit report to:

- `output/ward_<N>/tiles/split_audit.json`

The audit includes seed, ratio, total class counts, and per-ward/per-class counts for full/train/val splits.

### 6. Merge across wards

```bash
python -m algorithms.sam.preprocessing.merge_datasets
```

Discovers all wards that have train/val splits and concatenates them into the final training files at `algorithms/sam/training_data/train.json` and `val.json`. These are what `train.py` and the Colab notebook consume.

### Retraining

After merging, rebuild the Colab zip and retrain:

```bash
python build_colab_zip.py
```

`build_colab_zip.py` now bundles:

- `train.json` / `val.json` (rewritten to `/content/...` paths)
- optional `probe_set.json` (also path-rewritten)
- all referenced images and masks
- Python source under `algorithms/`, `inference/`, and core helpers

Use `--dry-run` to validate contents quickly:

```bash
python build_colab_zip.py --dry-run
```

Upload `colab_data.zip` to Colab and run the notebook (`colab_training.ipynb`).

The notebook now includes:

- fixed probe-gate evaluation after training
- stratified visual QA generation
- optional ratio-ablation cell (`0.25`, `0.5`, `1.0`)

Download the best checkpoint back to `algorithms/sam/checkpoints/finetuned/sam2_finetuned.pt`.

## Fixed Probe Gate (Recommended Before/After Every Training Run)

To avoid being fooled by aggregate IoU, use a fixed probe set that includes:

- Positive validation tiles
- Hard negatives from one ward: parks, marinas, lakefront, dense residential

### 1. Build/lock the probe set once

```bash
python -m algorithms.sam.training.build_probe_set
```

Default output: `algorithms/sam/training_data/probe_set.json`.
This file is deterministic (`seed=42`) and should be treated as your experiment gate.

### 2. Evaluate any checkpoint against the probe gate

```bash
python -m algorithms.sam.training.evaluate_probe_set
```

Primary gate metrics:

- `neg_any_post_rate` (false-positive tile rate on empty/hard-negative tiles)
- `neg_post_px_mean` (average number of predicted positive pixels on hard negatives)
- `pos_post_iou_mean` (mean IoU on fixed positive validation probes)

Optional threshold gating (non-zero exit if failed):

```bash
python -m algorithms.sam.training.evaluate_probe_set \
  --max-neg-any-post-rate 0.60 \
  --max-neg-post-px-mean 3000 \
  --min-pos-post-iou-mean 0.38 \
  --min-pos-post-recall-mean 0.50
```

## Ratio Ablations (Training Stability)

To compare negative sampling ratios while keeping the loss unchanged (BCE+Dice in `train.py`), run:

```bash
python -m algorithms.sam.training.run_ratio_ablations
```

Defaults:

- Ratios: `0.25,0.5,1.0`
- Acceptance gates before adoption:
  - `neg_any_post_rate` must drop by at least 40% from baseline
  - `pos_post_recall_mean` must not drop by more than 5% from baseline
- Optional extra guardrail: `--max-pos-iou-drop-frac`
- Runs stratified visual QA on the selected ratio (`50` samples by default) unless `--skip-visual-qa` is set

Outputs are written to:

- `algorithms/sam/checkpoints/ablations/`
  - per-ratio checkpoints + probe metrics
  - selected-run visual QA directory
  - `ablation_summary.json` with the selected ratio + acceptance status

If no ratio meets acceptance gates, the command exits non-zero by default. Use `--allow-acceptance-miss` to keep a fallback selection for debugging.

## Visual QA (50+ Stratified Samples)

Before adopting a run, generate at least 50 stratified QA triptychs (positives + hard negatives):

```bash
python -m algorithms.sam.training.visual_qa_stratified \
  --total-samples 50 \
  --positive-samples 25
```

Outputs:

- Triptychs in `algorithms/sam/checkpoints/finetuned/visual_qa/`
- `qa_summary.json` with category counts and core metrics

## Dependencies

- **PyTorch** + **sam2**: Model and training
- **scipy**: Morphological post-processing (closing, fill, connected components)
- **opencv-python-headless**: Contour detection and minimum-area rectangle fitting
- **Pillow**: Image I/O
- **Fiona/Shapely/GeoPandas**: Geospatial operations (KML parsing, tile intersection)
- **requests**: Google Static Maps API tile fetching
- **boto3**: AWS Bedrock client (for claude_vision algorithm)
