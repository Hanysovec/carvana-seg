# Carvana car segmentation from scratch (PyTorch)

Binary semantic segmentation of cars on the [Carvana Image Masking Challenge](https://www.kaggle.com/c/carvana-image-masking-challenge) dataset, written in plain PyTorch **without pretrained weights**. The project was built step by step for the Machine Learning course at VŠB – Technical University of Ostrava: first a simple encoder–decoder baseline, then a residual U-Net, a set of controlled experiments (scheduler, loss, augmentation, regularization, attention), and finally a one-off evaluation on a held-out test split.

**Final model:** residual U-Net with ~0.51 M parameters, BCE + Dice + boundary-weighted loss.
**Test Dice 0.9924 / IoU 0.9849** at 256×384 (full-resolution Dice 0.9924), trained in about 16 minutes on a MacBook Air (Apple MPS).

![Worst test predictions of the final model](slides_figures/test_worst5.png)
*The five hardest test images for the final model. Rows: input, ground truth, prediction, errors (red = false positive, blue = false negative). Even the worst cases score Dice above 0.98. The errors sit on thin structures such as running boards, antennas and the gaps between wheel spokes.*

## Highlights

- **Leakage-free split by car ID.** Each car has 16 photos taken from different angles. The 318 cars are split 222 / 48 / 48 (train / val / test), so no car appears in more than one split ([`splits/split_v1.json`](splits/split_v1.json)).
- **Everything from scratch:** dataset and DataLoader, models, losses, augmentations, LR schedules and the training loop. No `segmentation_models_pytorch`, no ImageNet weights.
- **Config-driven, reproducible experiments.** Every run is described by a JSON config with a fixed seed and logs its config, environment (torch version, git commit, dirty flag) and per-epoch metrics to `runs/`.
- **GPU-side batch augmentation:** horizontal flip, random scale/shift, color jitter, random erasing, CutMix.
- **Test set touched once.** All model selection was done on validation; [`scripts/eval_test.py`](scripts/eval_test.py) evaluates only the three shortlisted models.

## Data

![Sample image and mask](slides_figures/02_sample_image_mask.png)

5,088 RGB photos (1918×1280) of 318 cars on a turntable, each with a binary mask. The images are downscaled to 256×384 for training.

## Models

| Model | Description | Params |
|---|---|---|
| `BaselineSegNet` ([`src/model.py`](src/model.py)) | Plain conv encoder–decoder (Conv + ReLU + MaxPool, transposed conv upsampling), channels 16→256, no skip connections | 567 k |
| `ResUNet` ([`src/unet.py`](src/unet.py)) | U-Net with residual blocks + BatchNorm, skip connections, optional DropPath, Dropout, Squeeze-and-Excitation and attention gates, channels 8→128 | 509 k |

Losses ([`src/optim.py`](src/optim.py)): BCE, BCE + soft Dice, and BCE + Dice with **boundary weighting**, where pixels within a 2 px band around the mask edge get 5× weight. The band is computed on the fly with max-pool dilation and erosion.

## Experiments

All runs: 15 epochs, batch 16, Adam (lr 1e-3), 256×384, seed 0 unless noted. Best validation Dice per run:

| Run | Change vs. previous | Val Dice |
|---|---|---|
| `baseline` | BaselineSegNet, BCE | 0.9852 |
| `r1-cosine` | + cosine LR with warmup | 0.9816 |
| `r2-cosine-dice` | + BCE + Dice | 0.9803 |
| `u1-resunet` | ResUNet, BCE, constant LR | 0.9925 |
| `u2-cosine` | + cosine LR | 0.9924 |
| `u3-cosine-dice` | + BCE + Dice | 0.9927 |
| `a1-geo` | + geometric augmentation (flip, scale/shift) | 0.9926 |
| `a2-full` | + color jitter, random erasing, CutMix | 0.9916 |
| `w1-adamw` | a1 with AdamW, weight decay 0.05 | 0.9925 |
| `w2-reg` | + DropPath 0.1, Dropout 0.1 | 0.9903 |
| `c1-se` | a1 + Squeeze-and-Excitation | 0.9921 |
| `c2-attn` | a1 + attention gates | 0.9921 |
| **`b1-boundary`** | **a1 + boundary-weighted loss** | **0.9931** |

Seed robustness (seeds 0 / 1 / 2): `a1-geo` 0.9926 / 0.9918 / 0.9922, `b1-boundary` 0.9931 / 0.9931 / 0.9933. The boundary loss is consistently better.

Key takeaways:

- **Skip connections matter most.** Moving from the plain encoder–decoder to the U-Net cut the segmentation error (1 − Dice) roughly in half with fewer parameters.
- **Heavier augmentation and regularization hurt** at this training budget. The model underfits rather than overfits, and validation Dice was still rising at epoch 15 in almost all runs.
- **Errors are concentrated at the edges**, which motivated the boundary-weighted loss. It gave the only improvement that held across all three seeds.

![Augmentation examples](slides_figures/06_augmentation_full.png)
*Batch with the full augmentation pipeline (flip, scale/shift, color jitter, random erasing, CutMix), mask overlaid in red.*

## Test results

Evaluated once on 48 held-out cars (768 images):

| Model | Test Dice | Test IoU |
|---|---|---|
| `baseline` | 0.9843 | 0.9692 |
| `a1-geo` | 0.9919 | 0.9840 |
| **`b1-boundary`** | **0.9924** | **0.9849** |

Error analysis of the final model:

- 86% of all wrong pixels lie within 1 px of the true mask boundary, and 99% within 4 px.
- 57% of the errors are false positives and 43% are false negatives.
- Dice is nearly uniform across the 16 view angles (0.991 to 0.993). The front view (01) and the rear view (09) are slightly harder.

![Dice by view angle](slides_figures/test_angles.png)

## Project structure

```
configs/          JSON configs of all experiments
src/
  dataset.py      CarvanaDataset (resize + normalization)
  data.py         listing images, split by car ID
  model.py        BaselineSegNet, build_model()
  unet.py         ResUNet, ResBlock, DropPath, SE, attention gate
  optim.py        losses, optimizers, warmup + cosine scheduler
  augment.py      batch-level GPU augmentations
  engine.py       train / eval loops, metrics
  trainer.py      config-driven training
  runlog.py       run directory, env + metrics logging
  analysis.py     per-image stats, boundary / angle analysis, plots
train.py          training entry point
scripts/eval_test.py   final test-set evaluation
notebooks/        development notebook with explanations (in Czech)
runs/             configs, environment info and metrics of every run
slides_figures/   figures used in the presentation
```

## Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `train.zip` and `train_masks.zip` from the [Kaggle competition](https://www.kaggle.com/c/carvana-image-masking-challenge/data) and unzip them to `data/train/` and `data/train_masks/`.

Train a model from a config (uses MPS if available, otherwise CPU):

```bash
python train.py --config configs/b1-boundary.json
```

Each run creates `runs/<name>-<timestamp>/` with `config.json`, `env.json`, `metrics.csv` and the best checkpoint `best.pt`. The checkpoints are not committed. Evaluate the shortlisted runs on the test split:

```bash
python scripts/eval_test.py
```

The notebook [`notebooks/carvana_segmentation.ipynb`](notebooks/carvana_segmentation.ipynb) walks through the whole development process: data inspection, DataLoader benchmarks, overfit sanity checks and the experiments. It is written in Czech.

Tested with Python 3.14 and PyTorch 2.15 on macOS (Apple Silicon).

## Author

Jan Solar, VŠB – Technical University of Ostrava
