# Official implementation of 2.5D Context Encoding with Latent-Space Variational Diffusion for CBCT-to-CT Synthesis

**Yeson Su Park**<sup>1</sup>, **Ji Hye Won**<sup>1, 2*</sup>

---
## Architectures

![image](assets/fig1.png)

## Environment Setup

```bash
conda create -n cbct2ct python=3.10 -y
conda activate cbct2ct
pip install -r requirements.txt
```

---

## Pipeline Overview

```
data/preprocess.py  →  train/stage1_vqvae.py  →  train/stage2_vdm.py  →  eval/eval_gen.py  →  eval/eval_full.py
```

The key parameter controlling 2D vs. 2.5D is `--n_slices` / `--in_channels`:

| Mode | n_slices | in_channels |
|------|----------|-------------|
| **2D**  | `1` | `1` |
| **2.5D** | `5` (or 3, 7, 9) | `5` (or 3, 7, 9) |

---

## Step 1 — Preprocessing (`data/preprocess.py`)

Converts raw SynthRad2025 volumes into per-slice `.npy` patches.

**2D**
```bash
python -m data.preprocess \
  --data_root /path/to/synthrad2025 \
  --output_root /path/to/preprocessed \
  --n_slices 1 \
  --modality cbct ct \
  --anatomy AB HN TH
```

**2.5D**
```bash
python -m data.preprocess \
  --data_root /path/to/synthrad2025 \
  --output_root /path/to/preprocessed \
  --n_slices 5 \
  --modality cbct ct \
  --anatomy AB HN TH
```

Key options:
- `--spatial_size` — patch size in pixels (default: `128`)
- `--val_ratio` — validation split ratio (default: `0.2`)
- `--hu_min` / `--hu_max` — HU clipping range (default: `-1024` / `3071`)

---

## Step 2 — Stage 1: VQ-VAE (`train/stage1_vqvae.py`)

Trains separate VQ-VAE encoders for CBCT and CT. Run once per modality.

**2D** (`--in_channels 1`)
```bash
# CT
python -m train.stage1_vqvae \
  --data_root /path/to/preprocessed \
  --modality ct \
  --in_channels 1 \
  --exp_name vqvae_ct_n1_cpr4

# CBCT
python -m train.stage1_vqvae \
  --data_root /path/to/preprocessed \
  --modality cbct \
  --in_channels 1 \
  --exp_name vqvae_cbct_n1_cpr4
```

**2.5D** (`--in_channels 5`)
```bash
# CT
python -m train.stage1_vqvae \
  --data_root /path/to/preprocessed \
  --modality ct \
  --in_channels 5 \
  --exp_name vqvae_ct_n5_cpr4

# CBCT
python -m train.stage1_vqvae \
  --data_root /path/to/preprocessed \
  --modality cbct \
  --in_channels 5 \
  --exp_name vqvae_cbct_n5_cpr4
```

Key options:
- `--compress_ratio` — spatial compression factor: `2`, `4`, or `8` (default: `4`)
- `--checkpoint_dir` — where to save checkpoints (default: `checkpoints/stage1_vqvae`)
- `--num_epochs` — number of training epochs (default: `1000`)

---

## Step 3 — Stage 2: VDM (`train/stage2_vdm.py`)

Trains the latent-space variational diffusion model conditioned on the CBCT latent.

**2D** (`--in_channels 1`)
```bash
python -m train.stage2_vdm \
  --data_root /path/to/preprocessed \
  --in_channels 1 \
  --ct_ckpt   checkpoints/stage1_vqvae/vqvae_ct_n1_cpr4/best.pt \
  --cbct_ckpt checkpoints/stage1_vqvae/vqvae_cbct_n1_cpr4/best.pt \
  --exp_name vdm_uvit_n1_cpr4
```

**2.5D** (`--in_channels 5`)
```bash
python -m train.stage2_vdm \
  --data_root /path/to/preprocessed \
  --in_channels 5 \
  --ct_ckpt   checkpoints/stage1_vqvae/vqvae_ct_n5_cpr4/best.pt \
  --cbct_ckpt checkpoints/stage1_vqvae/vqvae_cbct_n5_cpr4/best.pt \
  --exp_name vdm_uvit_n5_cpr4
```

Key options:
- `--backbone` — diffusion backbone: `uvit` or `unet` (default: `uvit`)
- `--compress_ratio` — must match Stage 1 (default: `4`)
- `--num_steps` — total training steps (default: `50000`)
- `--checkpoint_dir` — where to save checkpoints (default: `checkpoints/stage2_vdm`)

---

## Step 4 — Generate Predictions (`eval/eval_gen.py`)

Runs inference and saves generated CT volumes to disk.

**2D** (key: `uvit_n1_cpr4`)
```bash
python -m eval.eval_gen \
  --data_root /path/to/preprocessed \
  --keys uvit_n1_cpr4
```

**2.5D** (key: `uvit_n5_cpr4`)
```bash
python -m eval.eval_gen \
  --data_root /path/to/preprocessed \
  --keys uvit_n5_cpr4
```

Multiple configs can be generated at once:
```bash
python -m eval.eval_gen \
  --data_root /path/to/preprocessed \
  --keys uvit_n1_cpr4 uvit_n3_cpr4 uvit_n5_cpr4 uvit_n7_cpr4 uvit_n9_cpr4
```

Available keys: `uvit_n1_cpr4`, `uvit_n3_cpr4`, `uvit_n5_cpr4`, `uvit_n7_cpr4`, `uvit_n9_cpr4`, `uvit_n5_cpr2`, `uvit_n5_cpr8`, `unet_n5_cpr4`

Key options:
- `--output_dir` — where to save generated volumes (default: `eval_results/gen`)
- `--n_sample_steps` — DDPM sampling steps (default: `200`)
- `--overwrite` — re-generate even if output already exists

---

## Step 5 — Evaluate Metrics (`eval/eval_full.py`)

Computes PSNR, SSIM, and MSE across all generated results and saves summary statistics.

**2D**
```bash
python -m eval.eval_full \
  --data_root /path/to/preprocessed \
  --gen_dir eval_results/gen
```

**2.5D** (same command — reads all configs present in `--gen_dir`)
```bash
python -m eval.eval_full \
  --data_root /path/to/preprocessed \
  --gen_dir eval_results/gen
```

Outputs saved to `--output_dir` (default: `eval_results/`):
- `raw_metrics.csv` — per-sample PSNR / SSIM / MSE
- `summary_stats.csv` — mean ± std per model × anatomy

Key options:
- `--no_fid` — skip FID computation (faster)
- `--n_sample_steps` — sampling steps used during eval (default: `200`)

---

## Acknowledgements

This codebase is heavily inspired by and builds upon
[synthrad2025-vardifformer](https://github.com/relyativist/synthrad2025-vardifformer).
Key architectural components (VQ-VAE training pipeline, latent VDM framework,
and evaluation structure) were adapted from that repository.
