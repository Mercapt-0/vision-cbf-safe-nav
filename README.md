# Vision-CBF: Semantic Segmentation and Vision-derived Control Barrier Functions for Safe Navigation of Mobile Robots

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![CARLA 0.9.13+](https://img.shields.io/badge/CARLA-0.9.13+-green.svg)](https://carla.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A vision-based perception pipeline for safety-aware mobile robot navigation using semantic segmentation, depth fusion, and Control Barrier Function (CBF) constraint formulation — evaluated in the CARLA autonomous driving simulator.

> **Course:** CSE 6367 — Computer Vision, University of Texas at Arlington, Spring 2026

## Authors

| Name | UTA ID | Email | Role |
|------|--------|-------|------|
| **Devarsh C. Soni** | 1002333944 | dxs3944@mavs.uta.edu | Phase 1: Data Collection & Semantic Segmentation |
| **Param D. Salunkhe** | 1002074691 | pxs4691@mavs.uta.edu | Phase 2: Occupancy/Safety Map & CBF Formulation |

## Overview

This project develops a CARLA-based perception pipeline that converts RGB camera images into safety-aware representations for mobile robot navigation:

1. **Semantic Segmentation** — A DeepLabV3+ model with ResNet-101 backbone classifies every pixel into 9 semantic classes (road, vehicle, building, etc.)
2. **Safety Map Construction** — Segmentation outputs are fused with depth information to build free-space masks, occupancy maps, and safety overlays
3. **CBF Constraint Formulation** — The safety overlay provides corridor width and obstacle distance for deriving local Control Barrier Function constraints

<p align="center">
  <img src="figures/pipeline.png" alt="Pipeline Overview" width="90%"/>
</p>

## Results

### Segmentation Performance

| Metric | Value |
|--------|-------|
| Pixel Accuracy | **96.12%** |
| Mean IoU | **73.94%** (83.1% excl. unlabeled) |
| Mean Dice | **79.78%** |
| Mean Precision | **85.98%** |
| Mean Recall | **82.22%** |

### Per-Class IoU

| Class | IoU | Dice | Precision | Recall |
|-------|-----|------|-----------|--------|
| Road | 98.9% | 99.5% | 99.9% | 99.0% |
| Sky | 96.1% | 98.0% | 99.1% | 97.0% |
| Sidewalk | 92.6% | 96.2% | 95.0% | 97.4% |
| Building | 90.9% | 95.2% | 95.3% | 95.2% |
| Vehicle | 90.2% | 94.8% | 94.9% | 94.7% |
| Vegetation | 88.5% | 93.9% | 93.8% | 94.0% |
| Wall/Fence | 61.9% | 76.4% | 73.0% | 80.3% |
| Pole/Sign | 45.8% | 62.9% | 51.1% | 81.8% |

### Safety Overlay Performance

| Metric | Value |
|--------|-------|
| Free-space IoU | **0.9875** |
| Strict-corridor IoU | **0.9933** |
| Dynamic-obstacle IoU | **0.7163** |
| Available-width MAE | **0.1299 m** |

<p align="center">
  <img src="figures/segmentation_result.png" alt="Segmentation Result" width="90%"/>
</p>

## Repository Structure

```
vision-cbf-safe-nav/
│
├── data_collection/
│   └── collect_data.py              # CARLA data collection with autopilot,
│                                      # weather cycling, and walker spawning
│
├── phase1_segmentation/
│   ├── train.py                     # Training pipeline (Google Colab)
│   │                                  # DeepLabV3+ ResNet-101, Dice+CE loss,
│   │                                  # two-phase fine-tuning, TTA evaluation
│   └── inference.py                 # Run trained model on new images,
│                                      # save predictions + color previews
│
├── phase2_safety_pipeline/
│   ├── batch_processing.py          # Occupancy map, free-space mask,
│   │                                  # safety corridor, safety overlay
│   └── metrics_analysis.py          # GT vs prediction comparison,
│                                      # safety decision accuracy, IoU metrics
│
├── docs/
│   └── final_report.pdf             # Full project report (CVPR format)
│
├── figures/                          # Result images for README
│
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
└── README.md                         # This file
```

## Setup

### Prerequisites

- Python 3.9+
- NVIDIA GPU with CUDA support (for training)
- CARLA Simulator 0.9.13+ (for data collection only)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/vision-cbf-safe-nav.git
cd vision-cbf-safe-nav
pip install -r requirements.txt
```

## Usage

### Phase 1: Data Collection (requires CARLA)

```bash
# Start CARLA server first
./CarlaUE4.sh

# Collect diverse dataset (run once per town)
# Edit CURRENT_TOWN and START_INDEX in the script for each run
cd data_collection/
python collect_data.py
```

**Collection plan for diverse dataset:**
| Run | Town | START_INDEX | TARGET_FRAMES | Mode |
|-----|------|-------------|---------------|------|
| 1 | Town01 | 0 | 3000 | train |
| 2 | Town03 | 3000 | 3000 | train |
| 3 | Town04 | 6000 | 3000 | train |
| 4 | Town05 | 9000 | 3000 | train |
| 5 | Town07 | 12000 | 3000 | train |
| 6 | Town02 | 0 | 1500 | val |
| 7 | Town10HD | 1500 | 1500 | val |

### Phase 1: Training (Google Colab recommended)

1. Upload dataset to Google Drive
2. Open `phase1_segmentation/train.py` in Colab
3. Copy each `CELL` section into separate Colab cells
4. Set GPU runtime: `Runtime → Change runtime type → GPU`
5. Run all cells in order

**Training details:**
- Model: DeepLabV3+ with ResNet-101 (pretrained on COCO)
- Loss: Combined Dice + CrossEntropy
- Two-phase training: head-only (epochs 1-5), full fine-tuning (epochs 6+)
- Resolution: 512 × 768
- Early stopping with patience 25

### Phase 1: Inference

```bash
cd phase1_segmentation/
python inference.py
```

Generates predicted semantic labels and color preview images for all test frames.

### Phase 2: Safety Pipeline

```bash
# Generate occupancy maps and safety overlays
cd phase2_safety_pipeline/
python batch_processing.py

# Compare GT-based vs prediction-based safety outputs
python metrics_analysis.py
```

## Methodology

### Semantic Segmentation (Phase 1)

- **Architecture:** DeepLabV3+ with ResNet-101 backbone, ASPP module for multi-scale feature extraction
- **9 Semantic Classes:** unlabeled, building, wall/fence, pole/sign, road, sidewalk, vegetation, vehicle, sky
- **Training Strategy:** Two-phase fine-tuning — freeze backbone for 5 epochs (head LR: 5e-4), then unfreeze with discriminative LR (backbone: 5e-6, head: 5e-5)
- **Loss Function:** Dice + CrossEntropy combined loss for handling severe class imbalance (road: 39% vs vehicle: 0.3%)
- **Data Augmentation:** Random crops, flips, color jitter, blur, noise, coarse dropout
- **Dataset Diversity:** 15K+ images across 5 CARLA towns, 8 weather conditions, with pedestrian and vehicle traffic

### Occupancy and Safety Map (Phase 2)

- Semantic labels mapped to traversable/non-traversable categories
- Depth fusion for metric obstacle distance estimation
- Free-space mask and strict corridor extraction
- Safety overlay with available width and nearest obstacle distance
- CBF constraint formulation: h(x) = min(w_avail - w_req, d_obs - δ)

## Key Findings

1. **Dataset diversity > dataset size:** 15K diverse images (5 towns, 8 weathers) outperformed 20K images from a single town by 28% mIoU
2. **Dice + CE loss** improved small-class performance significantly over CE alone
3. **Two-phase training** prevented catastrophic forgetting of pretrained features
4. **Safety-critical classes** (road, vehicle, building) all achieve 90%+ IoU
5. **Free-space corridor** is reliably preserved (98.75% IoU) despite segmentation imperfections

## Citation

If you use this work, please cite:

```bibtex
@misc{salunkhe2026visioncbf,
  title={Semantic Visual Segmentation and Vision-derived Control Barrier Functions for Safe Navigation of Mobile Robots},
  author={Salunkhe, Param D. and Soni, Devarsh C.},
  year={2026},
  institution={University of Texas at Arlington}
}
```

## References

1. Abdi et al., "Safe Control using V-CBF," ICRA 2023
2. Ames et al., "Control Barrier Functions: Theory and Applications," ECC 2019
3. Chen et al., "Rethinking Atrous Convolution for Semantic Image Segmentation," 2017
4. Dosovitskiy et al., "CARLA: An Open Urban Driving Simulator," CoRL 2017
5. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
