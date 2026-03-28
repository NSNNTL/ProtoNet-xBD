# ProtoNet-xBD: Prototypical Networks for Building Damage Classification

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for the IEEE paper:

> **Prototypical Networks for Building Damage Classification from Satellite Imagery: Application to the xBD Dataset**  
> First Author, Second Author, Third Author  
> IEEE Transactions on Geoscience and Remote Sensing, 2025

---

## Overview

This repository contains the complete pipeline for building damage classification
using Prototypical Networks (ProtoNets) on the [xBD dataset](https://xview2.org/dataset).
Key features:

- **Siamese ResNet-34 encoder** processing paired pre/post-disaster satellite patches
- **Change-difference fusion** (`[h_pre ‖ h_post ‖ |h_post − h_pre|]`) → 512-d embedding
- **Episodic balanced sampling** to counter xBD's 60% no-damage class imbalance
- **Few-shot inference** — 5-shot achieves F1_total = 0.55; full-supervised = 0.61
- Scripts for dataset preparation, training, evaluation, and figure generation

---

## Results

| Model | F1-loc | F1-cls | F1-total |
|---|---|---|---|
| xBD Baseline (official) | 0.66 | 0.27 | 0.27 |
| **ProtoNet 5-shot (ours)** | 0.72 | 0.48 | 0.55 |
| **ProtoNet 10-shot (ours)** | 0.74 | 0.51 | 0.58 |
| **ProtoNet full-supervised (ours)** | **0.76** | **0.54** | **0.61** |
| ChangeOS (ResNet-34) | 0.80 | 0.75 | 0.77 |
| MambaCD 2024 | 0.83 | 0.80 | 0.814 |

Per-class F1 (full-supervised):

| Class | Baseline | ProtoNet 5-shot | ProtoNet Full | Δ |
|---|---|---|---|---|
| No damage | 0.52 | 0.71 | **0.77** | +0.25 |
| Minor damage | 0.06 | 0.22 | **0.28** | +0.22 |
| Major damage | 0.04 | 0.19 | **0.24** | +0.20 |
| Destroyed | 0.46 | 0.62 | **0.68** | +0.22 |

---

## Repository Structure

```
ProtoNet-xBD/
├── configs/
│   ├── train_5shot.yaml        # 5-shot episodic training config
│   ├── train_10shot.yaml       # 10-shot episodic training config
│   └── train_fullsup.yaml      # Full-supervised config
├── data/
│   ├── xbd_dataset.py          # PyTorch Dataset for xBD patches
│   ├── episode_sampler.py      # Balanced N-way K-shot episode sampler
│   └── augmentations.py        # Training augmentation pipeline
├── models/
│   ├── encoder.py              # Siamese ResNet-34 encoder
│   ├── fusion.py               # Change-difference fusion + MLP head
│   └── protonet.py             # Full ProtoNet model
├── training/
│   ├── train.py                # Main training entry point
│   ├── episodic_trainer.py     # Episodic training loop
│   └── losses.py               # Prototypical loss function
├── inference/
│   ├── predict.py              # Full inference pipeline
│   ├── localization.py         # U-Net building localization wrapper
│   └── prototype_bank.py       # Reference prototype computation
├── evaluation/
│   ├── metrics.py              # xView2 F1 metrics (loc + cls)
│   └── evaluate.py             # Evaluation script
├── figures/
│   ├── gen_figures.py          # Reproduces all paper figures (Figs 1-4)
│   └── plot_utils.py           # Shared plotting utilities
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_training_demo.ipynb
│   └── 03_results_analysis.ipynb
├── requirements.txt
├── setup.py
└── README.md
```

---

## Installation

```bash
git clone https://github.com/nsnntl/ProtoNet-xBD.git
cd ProtoNet-xBD
pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

---

## Dataset Setup

1. Register and download the xBD dataset from [xview2.org/dataset](https://xview2.org/dataset)
2. Extract to a local directory (e.g., `/data/xbd/`)
3. Convert JSON annotations to PNG masks:

```bash
python data/xbd_dataset.py --xbd_root /data/xbd/ --output_dir /data/xbd_processed/
```

Expected structure after processing:

```
/data/xbd_processed/
├── train/
│   ├── images/          # pre_*.png and post_*.png tiles
│   └── targets/         # localization_*.png and damage_*.png masks
├── test/
└── holdout/
```

---

## Training

### 5-shot episodic training

```bash
python training/train.py --config configs/train_5shot.yaml \
    --data_root /data/xbd_processed/ \
    --output_dir ./checkpoints/protonet_5shot/
```

### Full-supervised training

```bash
python training/train.py --config configs/train_fullsup.yaml \
    --data_root /data/xbd_processed/ \
    --output_dir ./checkpoints/protonet_full/
```

Key config parameters:

| Parameter | Default | Description |
|---|---|---|
| `encoder` | `resnet34` | CNN backbone (`resnet34`, `resnet50`, `efficientnet_b4`) |
| `embedding_dim` | `512` | Final embedding dimension |
| `n_way` | `4` | Number of damage classes per episode |
| `k_shot` | `5` | Support examples per class |
| `n_query` | `15` | Query examples per class |
| `episodes_per_epoch` | `64` | Training episodes per epoch |
| `epochs` | `200` | Total training epochs |
| `lr` | `1e-3` | MLP head learning rate |
| `backbone_lr_factor` | `0.1` | Backbone LR multiplier |
| `distance` | `euclidean` | Distance metric (`euclidean`, `cosine`) |

---

## Inference

Run the full inference pipeline on a pre/post image pair:

```bash
python inference/predict.py \
    --checkpoint checkpoints/protonet_full/best.pth \
    --pre_image /path/to/pre_disaster.png \
    --post_image /path/to/post_disaster.png \
    --output_dir ./results/ \
    --reference_dir /data/xbd_processed/train/
```

This outputs:
- `damage_map.png` — color-coded damage prediction overlay
- `predictions.json` — per-building polygon predictions in xView2 format

---

## Evaluation

Evaluate against the xView2 metric on the holdout set:

```bash
python evaluation/evaluate.py \
    --predictions_dir ./results/ \
    --targets_dir /data/xbd_processed/holdout/targets/ \
    --output_json ./results/scores.json
```

Output format:
```json
{
  "localization_f1": 0.76,
  "damage_f1": 0.54,
  "total_f1": 0.61,
  "per_class_f1": {
    "no_damage": 0.77,
    "minor_damage": 0.28,
    "major_damage": 0.24,
    "destroyed": 0.68
  }
}
```

---

## Reproducing Paper Figures

All four paper figures can be reproduced with:

```bash
python figures/gen_figures.py --output_dir ./paper_figures/
```

| Figure | Content |
|---|---|
| `fig1_architecture.pdf` | ProtoNet architecture diagram |
| `fig2_dataset.pdf` | xBD class distribution + disaster type stats |
| `fig3_perclass.pdf` | Per-class F1 comparison across models |
| `fig4_comparison.pdf` | Overall model ranking + few-shot curve |

---

## Pretrained Checkpoints

| Model | F1-total | Download |
|---|---|---|
| ProtoNet 5-shot | 0.55 | _Coming soon_ |
| ProtoNet 10-shot | 0.58 | _Coming soon_ |
| ProtoNet full-supervised | 0.61 | _Coming soon_ |

---

## Citation

If you use this code or the paper, please cite:

```bibtex
@article{author2025protonetxbd,
  author    = {First Author and Second Author and Third Author},
  title     = {Prototypical Networks for Building Damage Classification
               from Satellite Imagery: Application to the xBD Dataset},
  journal   = {IEEE Transactions on Geoscience and Remote Sensing},
  year      = {2025},
  doi       = {10.1109/TGRS.2025.XXXXXXX}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

The xBD dataset is licensed under Creative Commons Attribution 4.0 International.

---

## Acknowledgments

- [xView2 Challenge](https://xview2.org) and the DIU/CMU SEI team for releasing xBD
- [Snell et al. 2017](https://arxiv.org/abs/1703.05175) for the Prototypical Networks framework
- [timm](https://github.com/huggingface/pytorch-image-models) for pretrained ResNet-34 weights
