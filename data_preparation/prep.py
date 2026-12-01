import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torchvision.transforms.v2 as T
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from data_preparation.sam3 import load_sam3
from data_preparation.image_processing import save_crop
from data_preparation.candidate_collection import (
    collect_with_fallback,
    clear_detection_cache,
)
from data_preparation.selection import select_candidates

import builtins, functools
print = functools.partial(builtins.print, flush=True)

BATCH_SIZE = 8         # detection batch size, tune per GPU memory
EMBED_BATCH_SIZE = 32  # embedding batch size, tune per GPU memory

_AUG_TRANSFORM = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.15, contrast=0.05, saturation=0.05, hue=0.02),
])


def augment_and_save(source_paths, target_count, dest_dir, stem_prefix):
    """
    Generate augmented copies of images from source_paths until target_count
    files exist in dest_dir (original + augmented).
    Returns list of new (path, meta_row) tuples for augmented images only.
    """
    saved = []
    aug_idx = 0
    while len(saved) < target_count:
        src_path = source_paths[aug_idx % len(source_paths)]
        img      = Image.open(src_path).convert("RGB")
        aug_img  = _AUG_TRANSFORM(img)
        fname    = f"{stem_prefix}_aug_{aug_idx:04d}.jpg"
        out_path = dest_dir / fname
        aug_img.save(out_path)
        saved.append(out_path)
        aug_idx += 1
    return saved

# ─── Main data-prep entry point ───────────────────────────────────────────────

def phase_prep(cfg):
    print("\n" + "═" * 72)
    print("  PHASE 1 — DATA PREPARATION")
    print("═" * 72)

    # ── Load metadata ─────────────────────────────────────────────────────────
    print(f"\nLoading metadata: {cfg.metadata_path}")
    df = pd.read_excel(cfg.metadata_path)
    for col in ["Specimen", "Specie", "Technique", "File_name", "Date"]:
        if col not in df.columns:
            sys.exit(f"ERROR: Required column '{col}' missing.")

    df["Specie"]   = df["Specie"].astype(str).str.strip()
    df["Specimen"] = df["Specimen"].astype(str).str.strip()

    # ── SMOKE TEST: use a small, balanced specimen subset ───────
    if getattr(cfg, "smoke_test", False):
        n = cfg.smoke_specimens_per_species
        
        specimen_table = df[["Specimen", "Specie"]].drop_duplicates()
        counts = specimen_table.groupby("Specie")["Specimen"].nunique()
        insufficient = counts[counts < n]
        
        if len(insufficient):
            raise ValueError(
                f"Smoke test requires at least {n} specimens per species. "
                f"Insufficient: {insufficient.to_dict()}"
            )
            
        selected_specs = (
            specimen_table.groupby("Specie", group_keys=False)
            .sample(n=n, random_state=cfg.random_state)
        )["Specimen"].tolist()
        
        df = df[df["Specimen"].isin(selected_specs)].copy()
        
        print("\n[SMOKE TEST] Restricted metadata:")
        print(f"  Specimens: {len(selected_specs)}")
        print(f"  Images/metadata rows: {len(df)}")
        print(df.groupby("Specie")["Specimen"].nunique())

    # ── SMOKE TEST END ───────
    

    # ── Stratified Group K-Fold at specimen level ──────────────────────────────
    # One row per specimen for splitting; media-type distribution is ignored.
    spec_df = df.drop_duplicates("Specimen")[["Specimen", "Specie"]].reset_index(drop=True)
    y       = spec_df["Specie"].values
    groups  = spec_df["Specimen"].values  # groups = specimens (trivially unique)

    sgkf   = StratifiedGroupKFold(n_splits=cfg.cv_folds, shuffle=True,
                                   random_state=cfg.random_state)
    # We split at specimen level; each specimen goes to exactly one fold.
    spec_fold = {}  # specimen → fold index
    for fold_idx, (_, test_idx) in enumerate(
            sgkf.split(np.zeros(len(spec_df)), y, groups)):
        for i in test_idx:
            spec_fold[spec_df.loc[i, "Specimen"]] = fold_idx

    print(f"\nFold assignment (specimens):")
    fold_counts = Counter(spec_fold.values())
    for f in range(cfg.cv_folds):
        print(f"  Fold {f}: {fold_counts[f]} specimens")

    # ── Verify no species is missing from any fold ─────────────────────────────
    fold_species = defaultdict(set)
    for spec, fold in spec_fold.items():
        sp = spec_df.loc[spec_df["Specimen"] == spec, "Specie"].iloc[0]
        fold_species[fold].add(sp)
    all_species = set(spec_df["Specie"].unique())
    for f in range(cfg.cv_folds):
        missing = all_species - fold_species[f]
        if missing:
            print(f"  ⚠️  Fold {f} missing species: {missing}")

    # ── Load SAM3 ──────────────────────────────────────────────────────────────
    processor, model, device = load_sam3(cfg.hf_token)

    # ── Process each specimen ──────────────────────────────────────────────────
    output_dir  = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    final_rows = []

    all_specimens = list(spec_fold.keys())
    print(f"\nProcessing {len(all_specimens)} specimens …\n")

    for specimen in all_specimens:
        clear_detection_cache()
        fold        = spec_fold[specimen]
        spec_rows   = df[df["Specimen"] == specimen]
        species     = spec_rows["Specie"].iloc[0]

        print("═" * 72)
        print(f"  Specimen: {specimen}  |  Species: {species}  |  Fold: {fold}")
        print("═" * 72)

        # ─── S2 — Test pool ───────────────────────────────────────────────────
        # No clustering, no cap, no augmentation.
        print(f"\n  [S2 Test Pool — fold {fold}]")
        s2_candidates = collect_with_fallback(
            spec_rows, cfg, processor, model, device,
            batch_size=BATCH_SIZE,
            pool="S2"
        )

        if len(s2_candidates) == 0:
            print(f"  ⚠️  No S2 candidates for '{specimen}' — skipping test pool.")
        else:
            for cand in s2_candidates:
                source      = cand["source"]
                frame_index = cand["frame_index"]
                orig_row    = cand["row"]
                score       = cand["score"]

                if source == "photo":
                    fname = str(orig_row["File_name"])
                else:
                    stem  = Path(str(orig_row["File_name"])).stem
                    fname = f"{stem}_frame_{frame_index}.jpg"

                save_path = save_crop(
                    cand["crop"], "Test-Pool", orig_row, fname, output_dir, cfg
                )
                row_dict = orig_row.to_dict()
                row_dict.update({
                    "File_name":      fname,
                    "Technique":      "Photo",
                    "SAM_confidence": round(score, 4),
                    "Source":         source,
                    "Fold":           fold,
                    "Pool":           "Test",
                    "abs_path":       str(save_path),
                })
                final_rows.append(row_dict)

        # ─── S1 — Training pool ───────────────────────────────────────────────
        print(f"\n  [S1 Train Pool — fold {fold}]")
        s1_candidates = collect_with_fallback(
            spec_rows, cfg, processor, model, device,
            batch_size=BATCH_SIZE,
            pool="S1"
        )

        if len(s1_candidates) == 0:
            print(f"  ⚠️  No S1 candidates for '{specimen}' — skipping train pool.")
            continue

        print(f"  Total eligible: {len(s1_candidates)}")

        # Diversity selection (method chosen via --selection-method)
        selected = select_candidates(
            s1_candidates, cfg.limit, cfg.selection_method,
            processor, model, device, seed=cfg.random_state,
            text_prompt=cfg.sam_text_prompt,
            embed_batch_size=EMBED_BATCH_SIZE,
        )
        print(f"  Selected {len(selected)} via '{cfg.selection_method}' "
              f"(cap={cfg.limit})")

        # Save selected crops
        saved_paths = []
        for cand in selected:
            source      = cand["source"]
            frame_index = cand["frame_index"]
            orig_row    = cand["row"]
            score       = cand["score"]

            if source == "photo":
                fname = str(orig_row["File_name"])
            else:
                stem  = Path(str(orig_row["File_name"])).stem
                fname = f"{stem}_frame_{frame_index}.jpg"

            save_path = save_crop(
                cand["crop"], "Train-Pool", orig_row, fname, output_dir, cfg
            )
            saved_paths.append(save_path)

            row_dict = orig_row.to_dict()
            row_dict.update({
                "File_name":      fname,
                "Technique":      "Photo",
                "SAM_confidence": round(score, 4),
                "Source":         source,
                "Fold":           fold,
                "Pool":           "Train",
                "abs_path":       str(save_path),
                "Is_augmented":   False,
            })
            final_rows.append(row_dict)

        # ── Targeted augmentation for data-poor specimens ──────────────────────
        N = len(selected)
        if N <= cfg.aug_floor:
            aug_target = min(cfg.aug_target_mult * N, cfg.aug_cap) - N
            if aug_target > 0:
                print(f"  [Aug] N={N} ≤ floor={cfg.aug_floor} → "
                      f"generating {aug_target} augmented copies …")

                # Determine dest_dir from the first saved path
                dest_dir   = saved_paths[0].parent
                stem_prefix = f"{specimen.replace(' ','_')}"

                aug_paths = augment_and_save(saved_paths, aug_target,
                                             dest_dir, stem_prefix)

                # Use the representative metadata row from the first selected crop
                repr_row = selected[0]["row"]
                for ap in aug_paths:
                    row_dict = repr_row.to_dict()
                    row_dict.update({
                        "File_name":      ap.name,
                        "Technique":      "Photo",
                        "SAM_confidence": round(selected[0]["score"], 4),
                        "Source":         selected[0]["source"],
                        "Fold":           fold,
                        "Pool":           "Train",
                        "abs_path":       str(ap),
                        "Is_augmented":   True,
                    })
                    final_rows.append(row_dict)

                print(f"  [Aug] Saved {len(aug_paths)} augmented images.")

    # ── Save pool metadata ────────────────────────────────────────────────────
    meta_path = output_dir / "pool_metadata.csv"
    pd.DataFrame(final_rows).to_csv(meta_path, index=False, encoding="utf-8")
    print("\n" + "═" * 72)
    print(f"  Pool metadata written to: {meta_path}")
    total_train = sum(1 for r in final_rows if r["Pool"] == "Train")
    total_test  = sum(1 for r in final_rows if r["Pool"] == "Test")
    print(f"  Train-Pool images: {total_train}")
    print(f"  Test-Pool  images: {total_test}")
    print("═" * 72)

    # ── Save fold summary ──────────────────────────────────────────────────────
    summary = pd.DataFrame(final_rows).groupby(["Fold", "Pool", "Specie"]).size()
    summary.to_csv(output_dir / "fold_summary.csv")
    print(f"  Fold summary written to: {output_dir}/fold_summary.csv")
    print("\n  PHASE 1 COMPLETE.\n")