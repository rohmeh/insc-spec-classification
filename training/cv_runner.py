import gc
import numpy as np
import torch

from training.models import MODEL_BUILD_FNS

from training.data import (
    make_inner_val_split,
    verify_no_leakage,
)

from training.engine import train_one_fold

from reports.specimen_reports import (
    save_specimen_multi_report,
    save_specimen_multiagg_global,
)

from reports.global_reports import (
    save_image_level_global_report,
    save_specimen_level_global_report,
)


def run_all_models_all_folds(cfg, global_cache, all_fold_pool,
                              test_pool_idx_by_specimen, all_species, species2idx,
                              gpu_aug, normalize, output_dir, device):
    """Runs the full models × folds training loop for ONE fold-seed / run.
    This is exactly the old phase_train loop body, factored out so it can be
    called once per run."""
    aggregate_results      = []
    aggregate_spec_results = []
    all_per_fold_rows      = []
    all_multiagg_dfs       = []   # NEW — one df per model, all 5 agg methods
    total_runs = len(cfg.models) * cfg.cv_folds
    run_counter = 0

    for model_name in cfg.models:
        build_fn = MODEL_BUILD_FNS[model_name]

        print(f"\n{'═'*72}")
        print(f"  MODEL : {model_name}")
        print(f"{'═'*72}")

        per_fold_results = []

        for fold_idx in range(cfg.cv_folds):
            run_counter += 1
            print(f"\n[Run {run_counter}/{total_runs}] {model_name} — fold {fold_idx}")

            if cfg.eval_strategy == "s1_only":
                train_idx = [i for i, (f, pool) in enumerate(all_fold_pool)
                             if pool == "Train" and f != fold_idx]
                test_idx  = [i for i, (f, pool) in enumerate(all_fold_pool)
                             if pool == "Train" and f == fold_idx]
            elif cfg.eval_strategy == "s2_only":
                train_idx = [i for i, (f, pool) in enumerate(all_fold_pool)
                             if pool == "Test" and f != fold_idx]
                test_idx  = [i for i, (f, pool) in enumerate(all_fold_pool)
                             if pool == "Test" and f == fold_idx]
            else:  # "mixed" — original behavior
                train_idx = [i for i, (f, pool) in enumerate(all_fold_pool)
                             if pool == "Train" and f != fold_idx]
                test_idx  = [i for i, (f, pool) in enumerate(all_fold_pool)
                             if pool == "Test"  and f == fold_idx]

            verify_no_leakage(train_idx, test_idx, global_cache)

            inner_train_idx, val_source_idx = make_inner_val_split(
                train_idx, global_cache, cfg.inner_val_folds, cfg.random_state
            )
            val_specs = {global_cache.samples[i][2] for i in val_source_idx}

            if cfg.val_source == "test_pool":
                val_idx = [i for spec in val_specs
                             for i in test_pool_idx_by_specimen.get(spec, [])]
                missing = [s for s in val_specs
                           if not test_pool_idx_by_specimen.get(s)]
                if missing:
                    print(f"  ⚠️  No Test-Pool (S2) crops for {missing} — "
                          f"falling back to Train-Pool crops for these specimens")
                    val_idx += [i for i in val_source_idx
                                  if global_cache.samples[i][2] in missing]
            else:
                val_idx = val_source_idx

            print(f"  Train images (folds ≠ {fold_idx})     : {len(inner_train_idx)}")
            print(f"  Val   images ({cfg.val_source})        : {len(val_idx)}")
            print(f"  Test  images (fold  = {fold_idx})      : {len(test_idx)}")

            verify_no_leakage(inner_train_idx, val_idx, global_cache)

            model, _, bb_params, hd_params = build_fn(
                len(all_species), cfg.head_dropout, device
            )

            result = train_one_fold(
                model=model,
                model_name=model_name,
                fold_idx=fold_idx,
                train_indices=inner_train_idx,
                val_indices=val_idx,
                test_indices=test_idx,
                global_cache=global_cache,
                class_names=all_species,
                species2idx=species2idx,
                backbone_params=bb_params,
                head_params=hd_params,
                cfg=cfg,
                gpu_aug=gpu_aug,
                normalize=normalize,
                output_dir=output_dir,
                device=device,
            )

            per_fold_results.append(result)
            all_per_fold_rows.append({
                "model":          model_name,
                "fold":           fold_idx,
                "best_epoch":     result["best_epoch"],
                "val_f1":         result["best_val_f1"],
                "test_acc":       result["test_acc"],
                "test_f1":        result["test_f1"],
                "test_precision": result["test_precision"],
                "test_recall":    result["test_recall"],
                "test_loss":      result["test_loss"],
            })

            del model
            torch.cuda.empty_cache()
            gc.collect()

        agg = save_image_level_global_report(per_fold_results, model_name, all_species, output_dir)
        aggregate_results.append(agg)
        print(f"\n  ── {model_name} IMAGE-LEVEL ──")
        print(f"     Global Acc  : {agg['global_acc']:.4f}")
        print(f"     Global F1   : {agg['global_f1']:.4f}")
        print(f"     Fold F1     : {agg['f1_mean']:.4f} ± {agg['f1_std']:.4f}")

        spec_agg = save_specimen_level_global_report(
            per_fold_results, model_name, all_species, output_dir,
            max_imgs_confusion=cfg.top_k_confusions,
            agg_method=cfg.specimen_agg,
        )
        aggregate_spec_results.append(spec_agg)

        save_specimen_multi_report(per_fold_results, model_name, output_dir)
        multiagg_df = save_specimen_multiagg_global(per_fold_results, model_name, all_species,
                                       output_dir, top_k=cfg.topk_specimen_k)
        all_multiagg_dfs.append(multiagg_df)

    return aggregate_results, aggregate_spec_results, all_per_fold_rows, all_multiagg_dfs


def pick_best_run(run_summaries, metric):
    """metric averaged across all models for each run; higher = better."""
    key_map = {
        "spec_f1":  ("agg_spec_results", "spec_f1"),
        "spec_acc": ("agg_spec_results", "spec_acc"),
        "img_f1":   ("agg_results", "global_f1"),
        "img_acc":  ("agg_results", "global_acc"),
    }
    src_key, field = key_map[metric]
    scored = []
    for rs in run_summaries:
        vals = [r[field] for r in rs[src_key]]
        scored.append((float(np.mean(vals)), rs))
    scored.sort(key=lambda t: -t[0])

    print(f"\n  Run comparison — mean {metric} across {len(run_summaries[0][src_key])} model(s):")
    for score, rs in scored:
        print(f"    run{rs['run_idx']} (seed={rs['seed']}): {score:.4f}")

    return scored[0][1]