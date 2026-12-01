import json
import sys

import numpy as np
import pandas as pd
import torch

from collections import defaultdict
from pathlib import Path

from training.cv_runner import (
    run_all_models_all_folds,
    pick_best_run,
)

from training.data import (
    build_transforms,
    GlobalImageCache,
    load_pool_metadata,
    specimen_fold_map,
)

from reports.specimen_reports import (
    save_cross_run_summary,
    save_cross_run_multiagg_summary,
)


def phase_train(cfg):
    print("\n" + "═" * 72)
    print("  PHASE 2 — CROSS-VALIDATION TRAINING")
    print("═" * 72)

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.device = device
    torch.manual_seed(cfg.random_state)
    np.random.seed(cfg.random_state)

    output_dir = Path(cfg.train_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pool_meta = Path(cfg.output_dir) / "pool_metadata.csv"
    if not pool_meta.exists():
        sys.exit(f"ERROR: pool_metadata.csv not found at {pool_meta}\n"
                 f"Run with --phase prep first.")

    print(f"\nLoading pool metadata from: {pool_meta}")
    raw_df = pd.read_csv(pool_meta)

    # Sample list (path, species, specimen) and pool membership are fold-
    # independent — they don't change across runs, so we build them, and the
    # image cache, exactly ONCE regardless of --num-runs.
    train_samples_all, test_samples_all = load_pool_metadata(raw_df, cfg.exclude_species)

    all_flat = []
    all_pool = []  # "Train" / "Test", parallel to all_flat — fold-independent
    for path, species, specimen, _fold in train_samples_all:
        all_flat.append((path, species, specimen))
        all_pool.append("Train")
    for path, species, specimen, _fold in test_samples_all:
        all_flat.append((path, species, specimen))
        all_pool.append("Test")

    all_species = sorted(set(s[1] for s in all_flat))
    if cfg.exclude_species:
        all_species = [s for s in all_species if s not in set(cfg.exclude_species)]
    species2idx = {sp: i for i, sp in enumerate(all_species)}
    print(f"\nClasses ({len(all_species)}): {all_species}")

    with open(output_dir / "label_map.json", "w") as f:
        json.dump(species2idx, f, indent=2)

    cache_tf, normalize, gpu_aug = build_transforms(cfg.img_size)
    global_cache = GlobalImageCache(all_flat, cache_tf)  # built ONCE for all runs

    # Specimen -> its Test-Pool (S2) indices, regardless of fold — also
    # fold-independent, built once.
    test_pool_idx_by_specimen = defaultdict(list)
    for i, pool in enumerate(all_pool):
        if pool == "Test":
            test_pool_idx_by_specimen[global_cache.samples[i][2]].append(i)

    run_summaries = []

    for run_idx in range(cfg.num_runs):
        if cfg.num_runs == 1:
            # Exact old behavior: use the Fold column already written by phase_prep.
            seed = cfg.random_state
            fold_map = (raw_df.drop_duplicates("Specimen")
                               .set_index("Specimen")["Fold"].astype(int).to_dict())
            run_dir = output_dir
        else:
            seed = cfg.random_state + run_idx
            fold_map = specimen_fold_map(raw_df, cfg.cv_folds, seed)
            run_dir = output_dir / f"run{run_idx}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

        all_fold_pool = [(fold_map[global_cache.samples[i][2]], all_pool[i])
                          for i in range(len(all_flat))]

        print(f"\n{'#'*72}")
        print(f"  RUN {run_idx + 1}/{cfg.num_runs}   (fold-assignment seed = {seed})")
        print(f"{'#'*72}")

        agg_results, agg_spec_results, per_fold_rows, multiagg_dfs = run_all_models_all_folds(
            cfg=cfg, global_cache=global_cache, all_fold_pool=all_fold_pool,
            test_pool_idx_by_specimen=test_pool_idx_by_specimen,
            all_species=all_species, species2idx=species2idx,
            gpu_aug=gpu_aug, normalize=normalize, output_dir=run_dir, device=device,
        )

        pd.DataFrame(per_fold_rows).to_csv(run_dir / "results_per_fold.csv", index=False)
        pd.DataFrame(agg_results).to_csv(run_dir / "results_aggregate.csv", index=False)
        pd.DataFrame(agg_spec_results).to_csv(run_dir / "results_specimen_level.csv", index=False)

        # Per-run leaderboard
        print(f"\n{'═'*72}")
        print(f"  RUN {run_idx} LEADERBOARD (ranked by global concatenated macro-F1)")
        print(f"{'═'*72}")
        lb = sorted(agg_results, key=lambda r: -r["global_f1"])
        for r in lb:
            sp = next((s for s in agg_spec_results if s["model_name"] == r["model_name"]), {})
            print(
                f"  {r['model_name']:<20s}  "
                f"Img-F1={r['global_f1']:.4f}  Img-Acc={r['global_acc']:.4f}  "
                f"Spec-F1={sp.get('spec_f1', float('nan')):.4f}  "
                f"Spec-Acc={sp.get('spec_acc', float('nan')):.4f}"
            )

        run_summaries.append({
            "run_idx": run_idx, "seed": seed, "output_dir": run_dir,
            "agg_results": agg_results, "agg_spec_results": agg_spec_results,
            "multiagg_dfs": multiagg_dfs,
        })

    # ── Cross-run mean/std per model ──────────────────────────────────────────
    if cfg.num_runs > 1:
        save_cross_run_summary(run_summaries, cfg.models, output_dir)
        save_cross_run_multiagg_summary(run_summaries, cfg.models, output_dir)

    # ── Pick the best run (combined across all models) and prune the rest ─────
    best_run = pick_best_run(run_summaries, cfg.run_selection_metric)
    print(f"\n🏆 Best run: run{best_run['run_idx']} (seed={best_run['seed']}) "
          f"by mean {cfg.run_selection_metric} across models — checkpoints kept only for this run.")
    
    if cfg.num_runs > 1:
        print(f"\n  Checkpoints kept for all {cfg.num_runs} runs (deletion "
              f"disabled). Best run by mean {cfg.run_selection_metric}: "
              f"run{best_run['run_idx']} (seed={best_run['seed']}).")

    print(f"\n✅ All outputs saved to: {output_dir}/")

    print("\n  PHASE 2 COMPLETE.\n")