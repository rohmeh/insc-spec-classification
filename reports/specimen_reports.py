from pathlib import Path

import numpy as np
import pandas as pd

from training.metrics import aggregate_to_specimen_multi


def save_specimen_multi_report(per_fold_results, model_name, output_dir):
    """Mean ± std specimen-level metrics for every aggregation method
    (majority / conf_weighted / true_conf_weighted / logit_avg / topk_vote),
    averaged ACROSS this model's CV folds (i.e. mean of 5 fold-level scores).

    NOTE: this is fold-averaged, not global-pooled — it exists only to show
    fold-to-fold variance (std). Because each fold's test set has very few
    specimens per class, fold-level F1/acc is noisy, so these numbers will
    NOT match the global-pooled numbers in save_specimen_multiagg_global()'s
    CSV. That's expected — the global version below is the one to trust as
    "the" result.
    """
    methods = list(per_fold_results[0]["test_spec_multi"].keys())
    rows = []
    for method in methods:
        accs   = [r["test_spec_multi"][method]["acc"]       for r in per_fold_results]
        f1s    = [r["test_spec_multi"][method]["f1"]        for r in per_fold_results]
        precs  = [r["test_spec_multi"][method]["precision"] for r in per_fold_results]
        recs   = [r["test_spec_multi"][method]["recall"]    for r in per_fold_results]
        losses = [r["test_spec_multi"][method]["loss"]      for r in per_fold_results]
        rows.append({
            "model_name":     model_name,
            "agg_method":     method,
            "acc_mean":       np.mean(accs),   "acc_std":       np.std(accs),
            "f1_mean":        np.mean(f1s),    "f1_std":        np.std(f1s),
            "precision_mean": np.mean(precs),  "precision_std": np.std(precs),
            "recall_mean":    np.mean(recs),   "recall_std":    np.std(recs),
            "loss_mean":      np.mean(losses), "loss_std":      np.std(losses),
        })
    df = pd.DataFrame(rows)
    safe = model_name.replace("/", "_").replace(" ", "_")
    out_path = Path(output_dir) / f"results_specimen_multiagg_PERFOLD_MEAN_{safe}.csv"
    df.to_csv(out_path, index=False)
    print(f"\n  Specimen-level per-fold-mean multi-aggregation report saved: {out_path}")
    print(df.to_string(index=False))
    return df


def save_specimen_multiagg_global(per_fold_results, model_name, class_names,
                                   output_dir, top_k=15):
    """Specimen-level metrics for every aggregation method (majority /
    conf_weighted / true_conf_weighted / logit_avg / topk_vote), computed
    ONCE on the GLOBAL pool of all CV folds' test-set specimens.

    Under group k-fold CV, every specimen is held out in exactly one fold,
    so concatenating each fold's test probs/logits/labels/specimen-ids
    reconstructs a single prediction per specimen across the WHOLE dataset,
    with no duplicates and no overlap. Scoring that pooled set once is the
    correct "global" number — it is NOT the same as averaging the 5 fold-level
    scores (that's save_specimen_multi_report() above, which is why the two
    tables disagree).

    This is the table that should match specimen_report_<model>_GLOBAL.txt
    for whichever method equals cfg.specimen_agg (and the appended
    TRUE CONFIDENCE-WEIGHTED VOTE block in that same file).
    """
    all_y_true    = np.concatenate([r["test_y_true"] for r in per_fold_results])
    all_probs     = np.concatenate([r["test_probs"]  for r in per_fold_results])
    all_logits    = np.concatenate([r["test_logits"] for r in per_fold_results])
    all_specimens = sum([r["test_specimens"] for r in per_fold_results], [])

    # Safety check: a specimen should appear in exactly one fold's test set.
    seen_before = set()
    for r in per_fold_results:
        fold_specs = set(r["test_specimens"])
        overlap = seen_before & fold_specs
        if overlap:
            print(f"  ⚠️  WARNING: {len(overlap)} specimen(s) appear in test "
                  f"sets of multiple folds for {model_name} — global pooling "
                  f"assumption violated, numbers below may double-count.")
        seen_before |= fold_specs

    results = aggregate_to_specimen_multi(
        all_probs, all_logits, all_y_true, all_specimens, class_names, top_k=top_k
    )

    rows = []
    for method, m in results.items():
        rows.append({
            "model_name": model_name,
            "agg_method": method,
            "acc":        m["acc"],
            "f1":         m["f1"],
            "precision":  m["precision"],
            "recall":     m["recall"],
            "loss":       m["loss"],
        })
    df = pd.DataFrame(rows)
    safe = model_name.replace("/", "_").replace(" ", "_")
    out_path = Path(output_dir) / f"results_specimen_multiagg_GLOBAL_{safe}.csv"
    df.to_csv(out_path, index=False)
    print(f"\n  Specimen-level GLOBAL multi-aggregation report saved "
          f"({len(seen_before)} specimens pooled): {out_path}")
    print(df.to_string(index=False))
    return df


def save_cross_run_summary(run_summaries, model_names, output_dir):
    """Mean ± std of key test metrics across all runs, per model."""
    rows = []
    for model_name in model_names:
        img_f1s, img_accs, spec_f1s, spec_accs = [], [], [], []
        for rs in run_summaries:
            img_r  = next(r for r in rs["agg_results"]      if r["model_name"] == model_name)
            spec_r = next(r for r in rs["agg_spec_results"] if r["model_name"] == model_name)
            img_f1s.append(img_r["global_f1"]);    img_accs.append(img_r["global_acc"])
            spec_f1s.append(spec_r["spec_f1"]);    spec_accs.append(spec_r["spec_acc"])
        rows.append({
            "model_name":    model_name,
            "n_runs":        len(run_summaries),
            "img_f1_mean":   np.mean(img_f1s),  "img_f1_std":   np.std(img_f1s),
            "img_acc_mean":  np.mean(img_accs), "img_acc_std":  np.std(img_accs),
            "spec_f1_mean":  np.mean(spec_f1s), "spec_f1_std":  np.std(spec_f1s),
            "spec_acc_mean": np.mean(spec_accs),"spec_acc_std": np.std(spec_accs),
        })
    out = pd.DataFrame(rows)
    out.to_csv(output_dir / "results_cross_run_summary.csv", index=False)
    print(f"\n{'═'*72}")
    print(f"  CROSS-RUN SUMMARY ({len(run_summaries)} runs)")
    print(f"{'═'*72}")
    print(out.to_string(index=False))
    return out

def save_cross_run_multiagg_summary(run_summaries, model_names, output_dir):
    """Mean ± std of specimen-level F1/Accuracy for EVERY aggregation method
    (majority / conf_weighted / true_conf_weighted / logit_avg / topk_vote),
    computed across all --num-runs fold-assignment seeds. Complements
    save_cross_run_summary(), which only covers img_f1/img_acc plus the
    single method configured via cfg.specimen_agg."""
    all_dfs = pd.concat(
        [df.assign(run_idx=rs["run_idx"], seed=rs["seed"])
         for rs in run_summaries for df in rs["multiagg_dfs"]],
        ignore_index=True,
    )

    rows = []
    for model_name in model_names:
        model_df = all_dfs[all_dfs["model_name"] == model_name]
        for method in sorted(model_df["agg_method"].unique()):
            sub = model_df[model_df["agg_method"] == method]
            rows.append({
                "model_name":  model_name,
                "agg_method":  method,
                "n_runs":      len(sub),
                "f1_mean":     sub["f1"].mean(),  "f1_std":  sub["f1"].std(ddof=0),
                "acc_mean":    sub["acc"].mean(), "acc_std": sub["acc"].std(ddof=0),
            })

    out = pd.DataFrame(rows)
    out_path = output_dir / "results_cross_run_multiagg_summary.csv"
    out.to_csv(out_path, index=False)
    print(f"\n{'═'*72}")
    print(f"  CROSS-RUN SPECIMEN MULTI-AGGREGATION SUMMARY ({len(run_summaries)} runs)")
    print(f"{'═'*72}")
    print(out.to_string(index=False))
    print(f"  Saved: {out_path}")
    return out