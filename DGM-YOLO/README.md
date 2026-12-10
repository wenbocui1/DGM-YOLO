# LWDPCB-YOLO

Few-shot detection of micro-defects on printed circuit boards, with a progressive
frequency-preserved refinement head.

Reference implementation for *Progressive Frequency-Preserved Refinement for
Few-Shot Micro-Defect Detection in PCBs* (IET Cyber-Systems and Robotics, 2026).

[![Python](https://img.shields.io/badge/python-3.10-3776ab)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.2-ee4c2c)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/ultralytics-8.3.0-0b7285)](https://github.com/ultralytics/ultralytics)

## Overview

```
image ─ backbone (wavelet pooling) ─ neck (64 ch) ─ shared stem ─┬─ prior head
                                                                └─ DCNv3-DH
        prior head ─ top-100 routing ─ DCBG ÷4 ─ rescoring on the DCNv3-DH map
```

The backbone follows the YOLO26-Nano graph and swaps every stride-2 3×3
convolution for a Haar wavelet pooling block. The neck projects the three
backbone levels to a common width of 64 channels. The detection head is a shared
convolutional stem with two branches: a dense prior head that proposes boxes, and
a DCNv3-DH branch whose classification map scores the boxes after refinement.
DCBG refines the top 100 proposals with four deterministic DDIM steps. Box
regression uses the SADF loss.

A standalone YOLO26-N configuration is included for cost comparison; the two
models are instantiated separately.

## Repository layout

```
configs/
  full.yaml          the model above
  baseline.yaml      YOLO26-N from its upstream definition
  splits.json        class names and indices for the three splits
  env.lock           versions and hardware
lwdpcb/
  models/            backbone, neck, dcnv3dh, dcbg, assigner, detector, common, baseline
  losses/            sadf, focal
  data/              pcb, support, sampler, episodes, augment
  eval/metrics.py    nAP50, nAP75, mAP@[0.50:0.95]
  utils/             boxops, profiling
pretrain.py          episodic pre-training on FSOD
train.py             k-shot fine-tuning, one JSON record per run
eval.py              evaluation with per-image detections dumped
profile.py           parameters, FLOPs and latency for both models
analysis/            interaction_stats, spectral_retention
tools/               make_episode_manifest, export_support_list
weights/             released checkpoints
tests/               smoke_test
```

## Installation

```bash
git clone https://github.com/wenbocui1/DGM-YOLO.git
cd DGM-YOLO
pip install -r requirements.txt
```

`configs/env.lock` is the authority for versions: Python 3.10.13, PyTorch 2.2.0
(CUDA 12.1), torchvision 0.17.2, Ultralytics 8.3.0, NumPy 1.26.4, OpenCV 4.9.0,
SciPy 1.11.4, on Ubuntu 22.04 with 4× RTX 4090 and a Xeon Gold 6330.
`requirements.txt` gives a working range.

The backbone and the neck are initialised from the `yolo26n` checkpoint shipped
with Ultralytics 8.3.0; the detection head is rebuilt for the base categories.

## Data

Both datasets keep their own on-disk layout; `--root` points at the dataset root and
`--split` names the subdirectory that holds one part of the data.

```
PKU-Market-PCB/            DeepPCB/
  train/                     train/
    images/*.jpg               *.jpg
    Annotations/*.xml          *.txt        # x1 y1 x2 y2 class
  test/                      test/
```

PKU annotations are VOC-style XML; DeepPCB annotations are one text file per
image. Class order is fixed in `lwdpcb/data/pcb.py` and mirrored in
`configs/splits.json`, so an index means the same thing in the sampler, the loss
and the evaluation script.

`configs/splits.json` defines the three splits by class name, not by list
position. Split 3 of PKU holds *missing hole* and *short*, indices 0 and 3.

Support sets are drawn by `lwdpcb/data/support.py`: exactly *k* boxes per novel
class, and only those boxes are kept. `tools/export_support_list.py` writes the
actual indices of a run.

## Training

```bash
# 0) episode manifest from an FSOD-format directory
python tools/make_episode_manifest.py --root /path/FSOD --episodes 2000 --out fsod_episodes.json

# 1) pre-training: 14K / 12K / 10K iterations at 5e-3 / 5e-4 / 5e-5, batch 8, SGD 0.9
python pretrain.py --episodes fsod_episodes.json --seed 0

# 2) fine-tuning: frozen backbone, AdamW 1e-3, cosine, 300 epochs, batch 16
python train.py --data pku --root /path/PCB_DATASET --split 3 --shot 10 \
                --seed 0 --init runs/pretrain_seed0.pt
```

`train.py` checks the number of novel boxes per class before the first iteration
and stops if it disagrees with `--shot`. Each run writes seed, split, shot,
support indices, loss trace and final metrics to `runs/`.

## Evaluation and cost

```bash
python eval.py --data pku --root /path/PCB_DATASET --split 3 --shot 10 \
               --seed 0 --ckpt weights/pku_s3_10shot_seed0.pt

python profile.py --what full     --config configs/full.yaml
python profile.py --what baseline --config configs/baseline.yaml
```

Evaluation reports nAP50, nAP75 and mAP over 0.50:0.05:0.95, and dumps per-image
detections so thresholds and matching rules can be re-scored offline. Profiling
counts one complete forward pass at 640×640 through hooks on Conv, Linear and the
deformable convolution; multiply-accumulate pairs count once.

## Analysis

```bash
python analysis/interaction_stats.py --mode marginal
python analysis/interaction_stats.py --mode paired --csv runs/table10_seeds.csv
python analysis/spectral_retention.py
```

`marginal` works from per-configuration means and standard deviations; `paired`
takes one value per (configuration, seed) and analyses the contrasts directly.
`spectral_retention.py` uses the orthonormal DFT, averages per-channel ratios, and
defines the high-frequency band as normalised frequency ≥ 0.25 in either axis.

## Weights

Checkpoints follow `{dataset}_{split}_{shot}shot_seed{seed}.pt`, one per cell of
the few-shot tables, with the matching training record at `runs/{same}.json`:

```
weights/pku_s3_10shot_seed0.pt
runs/pku_s3_10shot_seed0.json
```

Pre-trained weights are named `{dataset}_pretrain_seed{seed}.pt` and feed
`train.py --init`.

## Tests

```bash
python tests/smoke_test.py
```

Covers the k-shot support set, the split indices, the SADF weight orientation, the
one-to-one matcher and the invariance of the band-retention ratio; with torch
installed it also runs one forward and one training step on the small backbone.

## Citation

```bibtex
@article{lwdpcb2026,
  title   = {Progressive Frequency-Preserved Refinement for Few-Shot
             Micro-Defect Detection in PCBs},
  journal = {IET Cyber-Systems and Robotics},
  year    = {2026}
}
```
