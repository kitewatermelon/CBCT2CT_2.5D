"""dataset.py — SynthRad2025 dataset class."""
from __future__ import annotations
 
import pathlib
from typing import Callable, List, Optional, Tuple, Union
 
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from monai.transforms import (
    Compose,
    RandAdjustContrastd,
    RandAffined,
)
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import DataLoader, random_split

def build_transforms(
    modality: List[str],
    spatial_size: Tuple[int, int] = (128, 128),
    augment: bool = False,
) -> Callable:
    """Return preprocessing transforms matching the paper pipeline.

    Steps:
      1. HU clipping [-1024, 3071]  → handled in Dataset._load()
      2. Body mask applied           → handled in Dataset.__getitem__()
      3. [0, 1] normalization        → handled in Dataset._load()
      4. Resize H×W → spatial_size (default 128×128, D axis preserved)
      5. (train only) RandAdjustContrast: gamma ∈ [0.5, 1.5]
      6. (train only) RandAffine: ±5° rotation / ±1 px translation / ±5% scale

    Args:
        modality:     Image key list, e.g. ["cbct", "ct"].
        spatial_size: Resize target (H, W). Default (128, 128).
        augment:      Add augmentation when True (train only).

    Returns:
        dict → dict transform (Compose).
    """
    image_keys = [m for m in modality if m in ("cbct", "ct")]
    all_keys   = image_keys + ["mask"]
 
    def resize_hw(data: dict) -> dict:
        for key in all_keys:
            if key not in data:
                continue
            img = data[key]
            if not isinstance(img, torch.Tensor):
                img = torch.as_tensor(img)
            
            mode  = "nearest" if key == "mask" else "bilinear"
            align = None      if key == "mask" else False

            if img.ndim == 2:
                img = img.unsqueeze(0)

            # img: (D, H, W)
            resized_slices = []
            for d in range(img.shape[0]):
                sl   = img[d].unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
                sl_r = F.interpolate(sl, size=spatial_size, mode=mode, align_corners=align)
                resized_slices.append(sl_r.squeeze(0).squeeze(0))  # (tH, tW)

            data[key] = torch.stack(resized_slices, dim=0)  # (D, tH, tW)
        return data    
    transforms = [resize_hw]
 
    if augment:
        transforms.append(
            RandAdjustContrastd(
                keys=image_keys,
                prob=0.5,
                gamma=(0.5, 1.5),
            )
        )
        transforms.append(
            RandAffined(
                keys=all_keys,
                prob=0.5,
                rotate_range   =[(-0.0873, 0.0873)] * 3,
                translate_range=[(-1, 1)]            * 3,
                scale_range    =[(-0.05,  0.05)]     * 3,
                mode           =["bilinear" if k != "mask" else "nearest"
                                 for k in all_keys],
                padding_mode   ="zeros",
            )
        )
 
    return Compose(transforms)
 
 
class SynthRad2025(Dataset):
    """SynthRad2025 per-subject 3D volume dataset.

    Args:
        root:        Data root path (with anatomy subdirectories) or
                     a list of subject directory paths.
        modality:    List of modalities to load, e.g. ["cbct", "ct"].
        anatomy:     Anatomy types to search when using root path,
                     e.g. ["AB", "HN", "TH"]. None searches all subdirectories.
        transform:   Callable transform (dict → dict).
        hu_min:      CT HU clipping lower bound.
        hu_max:      CT HU clipping upper bound.
        apply_mask:  Zero-fill outside body mask when True.

    Each item:
        {
            "subj_id": str,
            "cbct"  : FloatTensor (D, H, W),   # if included in modality
            "ct"    : FloatTensor (D, H, W),   # if included in modality
            "mask"  : FloatTensor (D, H, W),
        }
    """
 
    def __init__(
        self,
        root: Union[str, pathlib.Path, List[Union[str, pathlib.Path]]],
        modality: List[str],
        anatomy: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        hu_min: float = -1024.0,
        hu_max: float = 3071.0,
        apply_mask: bool = True,
    ) -> None:
        self.modality = modality
        self.transform = transform
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.apply_mask = apply_mask
 
        subject_dirs = self._resolve_subject_dirs(root, anatomy)
        self.subject_dirs, skipped = self._validate(subject_dirs)
 
        if skipped:
            print(f"[SynthRad2025] {skipped} subjects skipped (missing files)")
        print(f"[SynthRad2025] valid subjects: {len(self.subject_dirs)} | "
              f"modality: {self.modality}")
  
    def _resolve_subject_dirs(
        self,
        root: Union[str, pathlib.Path, List],
        anatomy: Optional[List[str]],
    ) -> List[pathlib.Path]:
        if isinstance(root, list):
            return [pathlib.Path(d) for d in root]
 
        root = pathlib.Path(root)
        if anatomy:
            dirs = []
            for anat in [a.upper() for a in anatomy]:
                anat_path = root / anat
                if anat_path.exists():
                    dirs.extend(sorted(p for p in anat_path.iterdir() if p.is_dir()))
                else:
                    print(f"[SynthRad2025] warning: {anat_path} not found")
            return dirs
        return sorted(p for p in root.iterdir() if p.is_dir())
 
    def _validate(
        self, dirs: List[pathlib.Path]
    ) -> Tuple[List[pathlib.Path], int]:
        valid, skipped = [], 0
        for d in dirs:
            has_mod  = all((d / f"{m}.mha").exists() for m in self.modality)
            has_mask = (d / "mask.mha").exists()
            if has_mod and has_mask:
                valid.append(d)
            else:
                skipped += 1
        return valid, skipped

    def _load(self, path: Union[str, pathlib.Path], modality: str) -> torch.Tensor:
        """Load mha → float32 Tensor.
        CT:   HU clipping [-1024, 3071] then [0, 1] normalization.
        CBCT: volume-level min-max normalization without clipping.
        """
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)
        if modality == "ct":
            arr = np.clip(arr, self.hu_min, self.hu_max)
            arr = (arr - self.hu_min) / (self.hu_max - self.hu_min)
        else:  # cbct
            lo, hi = arr.min(), arr.max()
            if hi > lo:
                arr = (arr - lo) / (hi - lo)
        return torch.from_numpy(arr)
 
    def _load_mask(self, path: Union[str, pathlib.Path]) -> torch.Tensor:
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)
        return torch.from_numpy(arr)

    def __len__(self) -> int:
        return len(self.subject_dirs)
 
    def __getitem__(self, idx: int) -> dict:
        d = self.subject_dirs[idx]
        mask = self._load_mask(d / "mask.mha")
 
        data: dict = {"subj_id": d.name, "mask": mask}
        for m in self.modality:
            img = self._load(d / f"{m}.mha", modality=m)
            data[m] = img * mask if self.apply_mask else img
 
        if self.transform:
            data = self.transform(data)
        return data

if __name__ == "__main__":
    ROOT = "/home/dministrator/s2025"
    train_ds = SynthRad2025(
        root=f"{ROOT}/dataset/train/n9",
        modality= ["cbct", "ct"],
        anatomy=["AB", "HN", "TH"],
        transform=build_transforms( ["cbct", "ct"], spatial_size=(128, 128), augment=True),
    )
    val_ds = SynthRad2025(
        root=f"{ROOT}/dataset/val/n9",
        modality= ["cbct"],
        anatomy=["AB", "HN", "TH"],
        transform=build_transforms(["cbct"], spatial_size=(128, 128), augment=False),
    )

    sample = train_ds[0]
    print(sample["subj_id"])
    print("cbct:", sample["cbct"].shape, sample["cbct"].min().item(), sample["cbct"].max().item())
    print("ct:", sample["ct"].shape, sample["ct"].min().item(), sample["ct"].max().item())
    print("mask:", sample["mask"].shape)

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True,  num_workers=0, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(train_loader))
    print("batch cbct:", batch["cbct"].shape)