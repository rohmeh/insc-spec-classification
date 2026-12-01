# INSC-SPEC: Specimen-Level Insect Species Recognition from Multi-View Images and Videos

[Rohan Mehra](https://rohmeh.github.io/),
[Daphné Demazier](https://fr.linkedin.com/in/daphne-demazier),
[Barthélémy Serres](https://www.researchgate.net/profile/Barthelemy-Serres),
[Sébastien Moreau](https://www.researchgate.net/profile/Sebastien-Moreau-4),
[Gilles Venturini](https://sites.google.com/view/gilles-venturini/)

*Under review at a journal.*

---

## Overview

INSC-SPEC is a complete pipeline for **specimen-level insect species recognition**. A specimen is represented by several photos and/or videos. For further details about the methodology and experiments, please refer to the paper (will be released soon).

Four classification architectures are supported:

- `ResNet-101`
- `ConvNeXt-Tiny` 
- `EfficientNetV2-S` 
- `Swin-Tiny`

> 📦 **Datasets:** will be released shortly.
> 📦 **Trained checkpoints:** will be released shortly.

---

## Table of Contents

- [Installation](#installation)
- [Hugging Face Authentication](#hugging-face-authentication)
- [Command-Line Usage](#command-line-usage)
- [Phase 1: Data Preparation (`prep`)](#phase-1-data-preparation-prep)
- [Phase 2: Training (`train`)](#phase-2-training-train)
- [Phase 3: Inference (`infer`)](#phase-3-inference-infer)
- [Web Interface (Inference Only)](#web-interface-inference-only)
- [Citation](#citation)

---

## Installation

Clone the repository and move into its directory:

```bash
git clone https://github.com/rohmeh/insc-spec-classification.git
cd insc-spec-classification
```

(Optional but recommended) create a virtual environment:

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for SAM3 detection and model training.

All commands in the sections below are run from the root of the repository.

---


## Hugging Face Authentication

SAM3 is loaded from the Hugging Face Hub, so a Hugging Face account and an access token are required.

1. Create an account at [huggingface.co](https://huggingface.co).
2. Request access to the **[SAM3 model](https://huggingface.co/facebook/sam3)** on Hugging Face (the model is gated, so access must be granted before it can be downloaded).
3. Create an access token in **Settings → Access Tokens** (a *read* token is enough).
4. Provide the token in one of the following ways:

**Option A: environment variable (recommended)**

```bash
# Linux / macOS
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"

# Windows (PowerShell)
setx HF_TOKEN "hf_xxxxxxxxxxxxxxxxxxxx"
```

**Option B: interactive prompt**

If `HF_TOKEN` is not set, `main.py` asks for the token when you launch it.

**Option C: web interface**

The inference web interface has an authentication box (see [Web Interface](#web-interface-inference-only)). The token is only kept in memory in the running Python process.

---

## Command-Line Usage

All phases are run through `main.py`:

```bash
python main.py --phase {prep,train,all,infer} [options]
```

| `--phase` | Description |
|---|---|
| `prep`  | Build the train/test image pools from raw photos and videos |
| `train` | Train the selected architectures using cross-validation, compute performance metrics, and generate evaluation analyses |
| `all`   | Run `prep` followed by `train` (default), including cross-validation, metric computation, and evaluation analyses |
| `infer` | Run inference on new specimens with trained checkpoints |

List all available options with:

```bash
python main.py --help
```

---

## Phase 1: Data Preparation (`prep`)

### Expected input structure

```
Extracted-Dataset/                  # --input-dir
├── filtered_metadata.xlsx          # --metadata-path
├── <Date>/                         # raw photos and videos, located using the
│   ├── photo_001.jpg               # "Date" and "File_name" metadata columns
│   ├── video_001.mp4
│   └── ...
└── ...
```

The metadata file (`.xlsx`) must contain **one row per photo/video file** with at least the following columns:

| Column | Description |
|---|---|
| `Specimen`  | Unique specimen identifier |
| `Specie`    | Species label of the specimen |
| `Technique` | `Photo` or `Video` |
| `File_name` | File name of the photo/video |
| `Date`      | Acquisition date, used together with `File_name` to locate the file inside `--input-dir` |

Any additional columns are preserved in the output metadata.

> 📦 **Datasets:** The datasets used in the study, organised in this format, will be released shortly.

### What the phase does

1. **Specimen-level split.** Specimens are assigned to `--cv-folds` folds (default 5), all media of a specimen always end up in the same fold and species are balanced across folds.
2. **SAM3 detection and cropping.** Insects are detected with a text prompt (`--sam-text-prompt`, default `insect`) and cropped with a small padding.
3. **Two image pools are built for every specimen:**
   - **Test pool (S2):** all detected crops, with no cap, no clustering and no augmentation. Video frame sampling is adaptive to video length.
   - **Train pool (S1):** frames sampled every `--frame-interval` frames. Detections touching the image border are rejected, with a relaxed-confidence fallback if nothing passes. A diverse subset of at most `--limit` crops per specimen is then selected with `--selection-method`.
4. **Optional augmentation** of data-poor specimens (`--aug-floor`, `--aug-target-mult`, `--aug-cap`).

**Diversity selection methods (`--selection-method`):** `kmeans`, `tsne_kmeans`, `random`, `weighted_random`, `fps` (farthest point sampling on SAM3 embeddings, default).

### Example

```bash
python main.py --phase prep \
    --input-dir Extracted-Dataset \
    --metadata-path Extracted-Dataset/filtered_metadata.xlsx \
    --output-dir CV-Dataset \
    --cv-folds 5 \
    --limit 5 \
    --selection-method fps \
    --sam-text-prompt insect
```

### Main options

| Option | Default | Description |
|---|---|---|
| `--limit` | `5` | Max train-pool images per specimen |
| `--selection-method` | `fps` | Diversity selection strategy |
| `--frame-interval` | `5` | Process every N-th video frame (train pool) |
| `--sam-text-prompt` | `insect` | SAM3 text prompt (e.g. `bee`, `hoverfly`, `fly`) |
| `--sam-confidence` | `0.80` | SAM3 threshold for video frames |
| `--photo-confidence` | `0.50` | SAM3 threshold for photos |
| `--relaxed-confidence` | `0.70` | Fallback threshold if no frame passes |
| `--padding-factor` | `0.02` | Relative padding around the detected box |
| `--smoke-test` | off | Tiny end-to-end test on a small, balanced subset |

### Output

```
CV-Dataset/
├── Train-Pool/            # selected (and augmented) training crops
├── Test-Pool/             # all test crops
├── pool_metadata.csv      # one row per crop (species, specimen, fold, pool, path, ...)
└── fold_summary.csv       # image counts per fold / pool / species
```

---

## Phase 2: Training (`train`)

Requires the output of the `prep` phase (`pool_metadata.csv`).

### Protocol

For each fold `f`:

- **Train** on Train-Pool images of the specimens from folds ≠ `f` (a part of these specimens is held out as an inner validation set, `--inner-val-folds`).
- **Test** on Test-Pool images of the specimens in fold `f`.

The whole procedure is repeated `--num-runs` times (default 5), each with a different specimen→fold seed (`random_state + run_idx`). Several evaluation strategies are available through `--eval-strategy` (`mixed`, `s1_only`, `s2_only`).

Training details:

- Loss: focal loss with class-weighted alpha (`--loss-type focal`) or weighted cross-entropy, with label smoothing.
- Checkpoint selection and early stopping: EMA-smoothed combination of specimen-level and image-level macro-F1 (`--selection-level combined`, `--spec-weight`, `--metric-ema-alpha`, `--warmup-epochs`, `--patience`).
- Specimen-level aggregation: `weighted` (sum of softmax probabilities) or `majority` vote. A top-K confidence vote is also reported.

### Example

```bash
python main.py --phase train \
    --output-dir CV-Dataset \
    --train-output-dir CV-Train-Outputs \
    --models ResNet-101 ConvNeXt-Tiny EfficientNetV2-S Swin-Tiny \
    --cv-folds 5 \
    --num-runs 5 \
    --img-size 308 \
    --batch-size 128 \
    --num-epochs 250
```

To run the full pipeline (prep, then train) in one command:

```bash
python main.py --phase all
```

### Main options

| Option | Default | Description |
|---|---|---|
| `--models` | 4 architectures | Models to train |
| `--num-runs` | `5` | Number of repeated CV runs |
| `--run-selection-metric` | `spec_f1` | Metric used to identify the best run |
| `--val-source` | `test_pool` | Where validation images come from |
| `--loss-type` | `focal` | `focal` or `weighted_ce` |
| `--focal-gamma` | `1.5` | Focal-loss gamma |
| `--specimen-agg` | `weighted` | Specimen-level aggregation |
| `--img-size` | `308` | Input image size |
| `--batch-size` | `128` | Training batch size |
| `--num-epochs` | `250` | Maximum number of epochs |
| `--patience` | `25` | Early-stopping patience |
| `--exclude-species` | none | Species to exclude from training |

### Output

```
CV-Train-Outputs/
├── label_map.json
├── run0_seed42/                       # one directory per run (if --num-runs > 1)
│   ├── checkpoints/
│   │   └── <Model>/fold_<k>/best_model.pth
│   ├── results_per_fold.csv
│   ├── results_aggregate.csv
│   ├── results_specimen_level.csv
│   ├── report_<Model>_fold<k>.txt
│   ├── cm_<Model>_fold<k>.png         # confusion matrices
│   └── curves_<Model>_fold<k>.png     # training curves
├── run1_seed43/
├── ...
└── (cross-run mean/std summaries)
```

With `--num-runs 1` the files are written directly in `CV-Train-Outputs/` and the `Fold` column already present in `pool_metadata.csv` is used.

---

## Phase 3: Inference (`infer`)

Inference classifies new specimens from raw photos and videos. SAM3 detects and crops the insect, and **every fold/run checkpoint** of the chosen architecture is applied as an ensemble.

### Expected input structure

Every folder that directly contains supported files is treated as **one specimen** (the specimen ID is its relative path). Photos and videos can be mixed.

```
Inference-Input/
├── specimen_A/
│   ├── photo_1.jpg
│   ├── photo_2.png
│   └── video_1.mp4
├── specimen_B/
│   └── video_1.mov
└── ...
```

Files placed directly in the root folder form a single specimen named after the root folder.

- Images: `.jpg .jpeg .png .bmp .tif .tiff .webp`
- Videos: `.mp4 .avi .mov .mkv .mpeg .mpg .m4v`

### Example

```bash
python main.py --phase infer \
    --inference-input-dir Inference-Input \
    --inference-model ConvNeXt-Tiny \
    --inference-checkpoint-dir CV-Train-Outputs \
    --inference-output-dir CV-Inference-Outputs \
    --inference-specimen-aggregation weighted
```

`--inference-checkpoint-dir` must contain `label_map.json` and the `checkpoints/<Model>/fold_<k>/best_model.pth` files (directly or inside `run*_seed*/` folders). Once released, the pretrained checkpoints can be placed there.

### How predictions are made

1. Insects are detected and cropped from every photo and sampled video frame.
2. Each crop is classified by every checkpoint.
3. Checkpoint predictions are combined per crop (majority vote, ties resolved by mean probability).
4. Crop predictions are aggregated into a **specimen prediction** (`majority` vote or `weighted` mean probability).

### Main options

| Option | Default | Description |
|---|---|---|
| `--inference-input-dir` | `Inference-Input` | Root folder of specimens |
| `--inference-model` | `ConvNeXt-Tiny` | `ResNet-101`, `ConvNeXt-Tiny`, `EfficientNetV2-S` or `Swin-Tiny` |
| `--inference-checkpoint-dir` | `--train-output-dir` | Folder with checkpoints and `label_map.json` |
| `--inference-output-dir` | `CV-Inference-Outputs` | Folder for the predictions |
| `--inference-frame-interval` | `5` | Process one video frame every N frames |
| `--inference-batch-size` | `32` | Classification batch size |
| `--inference-specimen-aggregation` | `majority` | `majority` or `weighted` |
| `--sam-text-prompt`, `--photo-confidence`, `--sam-confidence`, `--padding-factor`, `--img-size` | see above | SAM3 and preprocessing settings |

### Output

```
CV-Inference-Outputs/
├── frame_predictions.csv       # one row per detected crop (source file, frame index,
│                               # detection score, predicted species, per-species probabilities)
└── specimen_predictions.csv    # one row per specimen (predicted species, confidence,
                                # number of frames, per-species probabilities, status)
```

Specimens in which no insect is detected are reported with the status `No detections`.

---

## Web Interface (Inference Only)

A lightweight local web interface is provided for **inference only**. Data preparation and training must be run from the terminal.

### Launch

```bash
pip install flask huggingface_hub
python web_interface.py
```

Then open **http://127.0.0.1:5000** in your browser. The server only listens on `127.0.0.1`, so it is not exposed to the network.

### Usage

1. **Hugging Face authentication:** paste your token and click **Authenticate**. The token is validated against Hugging Face and kept only in memory.
2. **Pipeline phase:** keep **Inference** selected. The *Data Preparation* and *Model Training* cards only show the corresponding terminal command.
3. **Inference configuration:**
   - *Directories*: input folder, checkpoint folder (with `label_map.json`) and output folder.
   - *Classification model*: architecture and image size.
   - *Video and classification settings*: frame interval, batch size, specimen aggregation (majority voting or mean probability).
   - *SAM3 detection settings*: text prompt, photo/video confidence thresholds and crop padding.
4. Click **START INFERENCE**. Live logs appear in the **Execution Console**.
5. When the run completes, the **specimen-level results** (species, confidence, number of frames, status) are shown in a table, and `specimen_predictions.csv` and `frame_predictions.csv` can be downloaded.

Only one inference job can run at a time. Default values in the interface match those of the command line.

---

## Citation

The paper citation is not yet available. In the meantime, if you use this code, please cite the repository:

```bibtex
@misc{mehra2026inscspec,
  title        = {INSC-SPEC: Specimen-Level Insect Species Recognition from Multi-View Images and Videos},
  author       = {Mehra, Rohan and Demazier, Daphn{\'e} and Serres, Barth{\'e}l{\'e}my and Moreau, S{\'e}bastien and Venturini, Gilles},
  year         = {2026},
  howpublished = {\url{https://github.com/rohmeh/insc-spec-classification}},
  note         = {GitHub repository}
}
```

