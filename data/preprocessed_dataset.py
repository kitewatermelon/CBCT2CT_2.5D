"""preprocessed_dataset.py — Dataset backed by pre-saved .npy slice files.

Reads .npy slices pre-saved by data/preprocess.py.
Each __getitem__ loads a single file via np.load, eliminating DataLoader stalls.

Example:
    from data.preprocessed_dataset import PreprocessedDataset, build_preprocessed_transforms

    train_ds = PreprocessedDataset(
        preprocessed_root = "/data/prof2/mai/s2025/dataset/preprocessed",
        split     = "train",
        n_slices  = 9,
        modality  = ["cbct", "ct"],
        transform = build_preprocessed_transforms(augment=True),
    )
    val_ds = PreprocessedDataset(
        preprocessed_root = "/data/prof2/mai/s2025/dataset/preprocessed",
        split     = "val",
        n_slices  = 9,
        modality  = ["cbct", "ct"],
        transform = build_preprocessed_transforms(augment=False),
    )
"""
from __future__ import annotations

import pathlib
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from monai.transforms import Compose, RandAdjustContrastd, RandAffined
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Transforms (augment only — resize is already done during preprocessing)
# ---------------------------------------------------------------------------

def build_preprocessed_transforms(
    modality: List[str] = ("cbct", "ct"),
    augment: bool = False,
) -> Optional[Callable]:
    """Transform for pre-resized slices (no resize, augmentation only)."""
    image_keys = [m for m in modality if m in ("cbct", "ct")]
    all_keys   = image_keys + ["mask"]

    if not augment:
        return None

    return Compose([
        RandAdjustContrastd(keys=image_keys, prob=0.5, gamma=(0.5, 1.5)),
        RandAffined(
            keys=all_keys,
            prob=0.5,
            rotate_range   =[(-0.0873, 0.0873)] * 3,
            translate_range=[(-1, 1)]            * 3,
            scale_range    =[(-0.05,  0.05)]     * 3,
            mode           =["bilinear" if k != "mask" else "nearest"
                             for k in all_keys],
            padding_mode   ="zeros",
        ),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PreprocessedDataset(Dataset):
    """Dataset backed by pre-saved .npy slice files.

    Args:
        preprocessed_root: --output_root path from data/preprocess.py.
        split:             "train" | "val"
        n_slices:          1 | 3 | 5 | 7 | 9
        modality:          List of modalities to load, e.g. ["cbct"] or ["cbct", "ct"].
                           mask is always loaded.
        transform:         Per-slice augmentation (dict → dict).
                           Use build_preprocessed_transforms().

    __getitem__ returns:
        {
            "subj_id"  : str,
            "slice_idx": int,
            "cbct"     : FloatTensor (n_slices, H, W),   # if included in modality
            "ct"       : FloatTensor (n_slices, H, W),   # if included in modality
            "mask"     : FloatTensor (n_slices, H, W),
        }
    """

    def __init__(
        self,
        preprocessed_root: str | pathlib.Path,
        split: str,
        n_slices: int,
        modality: List[str],
        transform: Optional[Callable] = None,
    ) -> None:
        self.preprocessed_root = pathlib.Path(preprocessed_root)
        self.split    = split
        self.n_slices = n_slices
        self.modality = modality
        self.transform = transform

        split_dir = self.preprocessed_root / split / f"n{n_slices}"
        if not split_dir.exists():
            raise FileNotFoundError(
                f"{split_dir} not found. Run data/preprocess.py first."
            )

        anchor = modality[0] if modality else "cbct"
        self._samples: List[Tuple[pathlib.Path, str, int]] = []

        for subj_dir in sorted(split_dir.iterdir()):
            if not subj_dir.is_dir():
                continue
            subj_id = subj_dir.name
            for f in sorted(subj_dir.glob(f"{anchor}_*.npy")):
                try:
                    center = int(f.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                self._samples.append((subj_dir, subj_id, center))

        if len(self._samples) == 0:
            raise RuntimeError(
                f"No {anchor}_*.npy files found in {split_dir}."
            )

        n_subjects = len({s[1] for s in self._samples})
        print(f"[PreprocessedDataset] split={split} n_slices={n_slices} | "
              f"subjects: {n_subjects} | slices: {len(self._samples):,}")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        subj_dir, subj_id, center = self._samples[idx]

        data: dict = {
            "subj_id"  : subj_id,
            "slice_idx": center,
        }

        mask_path = subj_dir / f"mask_{center:04d}.npy"
        data["mask"] = torch.from_numpy(np.load(str(mask_path)))

        for m in self.modality:
            npy_path = subj_dir / f"{m}_{center:04d}.npy"
            data[m] = torch.from_numpy(np.load(str(npy_path)))

        if self.transform:
            data = self.transform(data)

        return data

    @property
    def subject_dirs(self) -> List[str]:
        return sorted({s[1] for s in self._samples})
