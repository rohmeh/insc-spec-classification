# training/data.py
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.v2 as T
from torchvision.transforms import InterpolationMode
from sklearn.model_selection import StratifiedGroupKFold


def print_fold_class_distribution(train_idx, val_idx, test_idx, global_cache, 
                                   class_names, model_name, fold_idx):
    """Print train/val/test class distribution for this fold."""
    
    def count_classes(indices):
        counts = Counter(global_cache.samples[i][1] for i in indices)
        return counts
    
    train_counts = count_classes(train_idx)
    val_counts   = count_classes(val_idx)
    test_counts  = count_classes(test_idx)
    
    print(f"\n{'─'*80}")
    print(f"  CLASS DISTRIBUTION — {model_name} | fold {fold_idx}")
    print(f"{'─'*80}")
    print(f"  {'Class':<20} {'Train':>10} {'Val':>10} {'Test':>10} {'Total':>10}")
    print(f"  {'-'*80}")
    
    total_train, total_val, total_test = 0, 0, 0
    for sp in class_names:
        tr = train_counts.get(sp, 0)
        vl = val_counts.get(sp, 0)
        te = test_counts.get(sp, 0)
        tot = tr + vl + te
        print(f"  {sp:<20} {tr:>10} {vl:>10} {te:>10} {tot:>10}")
        total_train += tr
        total_val   += vl
        total_test  += te
    
    print(f"  {'-'*80}")
    print(f"  {'TOTAL':<20} {total_train:>10} {total_val:>10} {total_test:>10} "
          f"{total_train + total_val + total_test:>10}")
    print(f"{'─'*80}\n")

class PadToSquare:
    def __init__(self, fill=0):
        self.fill = fill
    def __call__(self, img):
        import torchvision.transforms.functional as F
        w, h = img.size
        diff = abs(w - h)
        pad_before = diff // 2
        pad_after  = diff - pad_before
        padding = (pad_before, 0, pad_after, 0) if w < h else (0, pad_before, 0, pad_after)
        return F.pad(img, padding, fill=self.fill)

def build_transforms(img_size):
    cache_tf = T.Compose([
        PadToSquare(fill=0),
        T.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
    ])
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    gpu_aug = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(15),
        T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.90, 1.10)),
        T.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05, hue=0.01),
        normalize,
    ])
    return cache_tf, normalize, gpu_aug


# ─── Global image cache ───────────────────────────────────────────────────────

class GlobalImageCache:
    """Loads and transforms every image exactly once at startup."""
    def __init__(self, samples, cache_transform):
        self.samples = samples
        n = len(samples)
        print(f"\nBuilding global image cache for {n} images …")
        t0 = time.time()
        self.tensors = []
        for i, (path, *_) in enumerate(samples):
            img = Image.open(path).convert("RGB")
            self.tensors.append(cache_transform(img))
            if (i + 1) % 500 == 0 or (i + 1) == n:
                print(f"  cached {i+1}/{n}  ({time.time()-t0:.1f}s)")
        print(f"✅ Cache ready — {n} images in {time.time()-t0:.1f}s\n")

    def __len__(self):
        return len(self.tensors)


# ─── Dataset ──────────────────────────────────────────────────────────────────

class BeeDataset(Dataset):
    def __init__(self, global_cache, indices, species2idx):
        self.cache       = global_cache
        self.indices     = indices
        self.species2idx = species2idx

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        gi = self.indices[idx]
        tensor = self.cache.tensors[gi]
        path, species, specimen = self.cache.samples[gi]
        return tensor, self.species2idx[species], species, specimen, str(path)


# ─── Metadata loading ─────────────────────────────────────────────────────────

def _clean(x):
    return "" if pd.isna(x) else str(x).strip()


def load_pool_metadata(pool_meta_df, exclude_species):
    """
    Load pool metadata from an already-read DataFrame. Returns:
        train_samples : list[(abs_path, species, specimen, fold)]
        test_samples  : list[(abs_path, species, specimen, fold)]
    Both sets use absolute paths written during prep. The 'fold' entry here
    reflects whatever Fold column is in pool_meta_df at call time — callers
    that need a *different* fold seed should reassign folds separately
    (see specimen_fold_map) rather than relying on this fold value.
    """
    df          = pool_meta_df
    exclude_set = set(exclude_species)

    train_samples, test_samples = [], []

    for _, row in df.iterrows():
        species  = _clean(row["Specie"])
        specimen = _clean(row["Specimen"])
        pool     = _clean(row.get("Pool", ""))
        fold     = int(row["Fold"])
        path     = Path(_clean(row["abs_path"]))

        if species in exclude_set:
            continue
        if not path.exists():
            print(f"  ⚠️  Missing file: {path} — skipped")
            continue

        entry = (path, species, specimen, fold)
        if pool == "Train":
            train_samples.append(entry)
        else:
            test_samples.append(entry)

    print(f"  Train-Pool rows loaded : {len(train_samples)}")
    print(f"  Test-Pool  rows loaded : {len(test_samples)}")
    return train_samples, test_samples

def specimen_fold_map(df, cv_folds, random_state):
    """Re-run StratifiedGroupKFold at the specimen level with a given seed.
    Does NOT touch images — only decides which fold each specimen belongs to.
    Returns {specimen: fold_idx}."""
    spec_df = df.drop_duplicates("Specimen")[["Specimen", "Specie"]].reset_index(drop=True)
    y       = spec_df["Specie"].values
    groups  = spec_df["Specimen"].values

    sgkf = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True,
                                 random_state=random_state)
    fold_map = {}
    for fold_idx, (_, test_idx) in enumerate(
            sgkf.split(np.zeros(len(spec_df)), y, groups)):
        for i in test_idx:
            fold_map[spec_df.loc[i, "Specimen"]] = fold_idx
    return fold_map

def verify_no_leakage(train_idx, test_idx, cache):
    train_specs = {cache.samples[i][2] for i in train_idx}
    test_specs  = {cache.samples[i][2] for i in test_idx}
    overlap = train_specs & test_specs
    if overlap:
        print(f"  ⚠️  LEAKAGE DETECTED: {len(overlap)} specimen(s) in both train and test!")
    else:
        print(f"  ✅ No group leakage detected.")


# ─── Inner val split (specimen-aware) ─────────────────────────────────────────

def make_inner_val_split(train_indices, cache, n_splits, random_state):
    """Carve a validation set from train indices, stratifying at the
    SPECIMEN level — mirrors the outer split's approach of de-duplicating
    to one row per specimen before calling StratifiedGroupKFold, so groups
    become trivial (size 1) and image counts per specimen no longer
    influence which specimens land in val."""
    specimens = [cache.samples[i][2] for i in train_indices]
    species   = [cache.samples[i][1] for i in train_indices]

    spec_to_species = dict(zip(specimens, species))
    unique_specs    = sorted(spec_to_species.keys())            # stable order
    y_spec          = np.array([spec_to_species[s] for s in unique_specs])
    groups_spec     = np.array(unique_specs)                    # trivially unique, like outer split

    inner = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                  random_state=random_state)
    inner_tr_local, val_local = next(
        inner.split(np.zeros(len(unique_specs)), y_spec, groups_spec)
    )
    val_specs = {unique_specs[i] for i in val_local}

    inner_train_idx = [i for i in train_indices
                        if cache.samples[i][2] not in val_specs]
    val_idx         = [i for i in train_indices
                        if cache.samples[i][2] in val_specs]

    return inner_train_idx, val_idx