"""
global_reports.py
==================
Saves the two "global" (all-CV-folds concatenated) evaluation reports that
bee_cv_pipeline.py needs at the end of training each model:

  A) SPECIMEN-LEVEL global report
       - specimen_cm_<model>_GLOBAL.png     (confusion matrix)
       - specimen_report_<model>_GLOBAL.txt (classification report + summary)
       - specimen_detail_<model>.csv        (per-specimen vote/prediction detail)
       - TOP_CONFUSIONS_<model>.pdf         (delegates to top_confusion.py)

  B) IMAGE-LEVEL global report
       - test_cm_<model>_GLOBAL.png         (confusion matrix)
       - test_report_<model>_GLOBAL.txt     (classification report + summary)

Both functions take the SAME per_fold_results list that
train_one_fold() already returns in bee_cv_pipeline.py, so no other
plumbing needs to change.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

# Re-uses the PDF builder you already have wired in as an import in the
# main script. It lives in the same directory.
from reports.top_confusion import save_top_confusions_figure


# ─── shared helper ─────────────────────────────────────────────────────────
def _cm_figure(cm, class_names, title):
    fig, ax = plt.subplots(
        figsize=(max(6, len(class_names)), max(5, len(class_names) - 1))
    )
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════
# B) IMAGE-LEVEL GLOBAL REPORT
# ═════════════════════════════════════════════════════════════════════════
def save_image_level_global_report(per_fold_results, model_name, class_names, output_dir):
    """
    Concatenates test predictions across all CV folds (image-level) and
    saves a global confusion matrix + classification report.

    Returns the same aggregate dict shape the pipeline's leaderboard expects:
    model_name, global_acc, global_f1, f1_mean, f1_std, ...
    """
    output_dir = Path(output_dir)
    safe = model_name.replace("/", "_").replace(" ", "_")

    accs   = np.array([r["test_acc"]       for r in per_fold_results])
    f1s    = np.array([r["test_f1"]        for r in per_fold_results])
    precs  = np.array([r["test_precision"] for r in per_fold_results])
    recs   = np.array([r["test_recall"]    for r in per_fold_results])
    losses = np.array([r["test_loss"]      for r in per_fold_results])

    all_y_true = np.concatenate([r["test_y_true"] for r in per_fold_results])
    all_y_pred = np.concatenate([r["test_y_pred"] for r in per_fold_results])

    global_acc  = accuracy_score(all_y_true, all_y_pred)
    global_f1   = f1_score(all_y_true, all_y_pred, average="macro", zero_division=0)
    global_prec = precision_score(all_y_true, all_y_pred, average="macro", zero_division=0)
    global_rec  = recall_score(all_y_true, all_y_pred, average="macro", zero_division=0)
    cm          = confusion_matrix(all_y_true, all_y_pred,
                                    labels=list(range(len(class_names))))

    fig = _cm_figure(cm, class_names,
                     f"{model_name} — Global CV Image-Level Confusion Matrix")
    cm_path = output_dir / f"test_cm_{safe}_GLOBAL.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report = classification_report(all_y_true, all_y_pred,
                                labels=list(range(len(class_names))),
                                target_names=class_names,
                                zero_division=0, digits=4)
    report_path = output_dir / f"test_report_{safe}_GLOBAL.txt"
    with open(report_path, "w") as f:
        f.write(
            f"Model: {model_name}\nCV folds: {len(per_fold_results)}\n\n"
            f"=== GLOBAL CONCATENATED CV METRICS ===\n\n"
            f"Global Accuracy  : {global_acc:.4f}\n"
            f"Global Macro-F1  : {global_f1:.4f}\n"
            f"Global Precision : {global_prec:.4f}\n"
            f"Global Recall    : {global_rec:.4f}\n\n"
            f"=== FOLD-WISE METRICS ===\n\n"
            f"Accuracy  : {accs.mean():.4f} ± {accs.std():.4f}\n"
            f"Macro-F1  : {f1s.mean():.4f} ± {f1s.std():.4f}\n"
            f"Precision : {precs.mean():.4f} ± {precs.std():.4f}\n"
            f"Recall    : {recs.mean():.4f} ± {recs.std():.4f}\n"
            f"Loss      : {losses.mean():.4f} ± {losses.std():.4f}\n\n"
            f"=== GLOBAL CLASSIFICATION REPORT ===\n\n{report}"
        )

    print(f"    Saved image-level global report → {report_path}")
    print(f"    Saved image-level global CM     → {cm_path}")

    return {
        "model_name":       model_name,
        "global_acc":       global_acc,
        "global_f1":        global_f1,
        "global_precision": global_prec,
        "global_recall":    global_rec,
        "acc_mean": accs.mean(),  "acc_std": accs.std(),
        "f1_mean":  f1s.mean(),   "f1_std":  f1s.std(),
        "f1_per_fold":  f1s.tolist(),
        "acc_per_fold": accs.tolist(),
        "best_epoch_per_fold": [r["best_epoch"] for r in per_fold_results],
    }

# ─── helper used only by the specimen-level report ─────────────────────────
def specimen_majority_vote(y_true, y_pred, specimens, image_paths, probs=None,
                            agg_method="majority"):
    """Aggregate every specimen's images into one prediction.
    agg_method="majority"          : simple majority vote of each image's hard prediction.
    agg_method="weighted"          : sum per-image softmax probs across the specimen's
        images (confidence-weighted average), then argmax. Requires `probs`.
    agg_method="true_conf_weighted": hard-vote per image (argmax of that image's OWN
        prob vector), tallied using the image's own confidence (max softmax prob) as
        the vote weight. Requires `probs`.
    """
    votes      = defaultdict(list)
    truths     = defaultdict(list)
    pred_paths = defaultdict(list)
    prob_sums  = defaultdict(lambda: None)
    prob_lists = defaultdict(list)   # NEW — per-image prob vectors, needed for true_conf_weighted

    for i, (true, pred, spec, path) in enumerate(zip(y_true, y_pred, specimens, image_paths)):
        votes[spec].append(int(pred))
        truths[spec].append(int(true))
        pred_paths[spec].append((int(pred), path))
        if probs is not None:
            p = probs[i]
            if agg_method in ("weighted", "true_conf_weighted"):
                prob_lists[spec].append(p)

    spec_true, spec_pred, spec_detail = [], [], {}

    for spec in sorted(votes.keys()):
        true_label = Counter(truths[spec]).most_common(1)[0][0]

        if agg_method == "weighted" and probs is not None:
            avg_p = np.mean(np.stack(prob_lists[spec]), axis=0)
            pred_label = int(np.argmax(avg_p))
        elif agg_method == "true_conf_weighted" and probs is not None:   # NEW
            n_classes  = prob_lists[spec][0].shape[0]
            pred_label, _ = _true_confidence_weighted_vote(prob_lists[spec], n_classes)
        else:
            pred_label = Counter(votes[spec]).most_common(1)[0][0]

        spec_true.append(true_label)
        spec_pred.append(pred_label)

        correct_imgs = [p for lbl, p in pred_paths[spec] if lbl == true_label]
        wrong_imgs   = [p for lbl, p in pred_paths[spec] if lbl != true_label]

        spec_detail[spec] = {
            "true_label":        true_label,
            "pred_label":        pred_label,
            "n_images":          len(votes[spec]),
            "vote_counts":       dict(Counter(votes[spec])),
            "misclassified_img": wrong_imgs[0] if wrong_imgs else pred_paths[spec][0][1],
            "correct_img":       correct_imgs[0] if correct_imgs else None,
            "all_correct_imgs":  correct_imgs,
            "all_wrong_imgs":    wrong_imgs,
            "pred_per_img":      pred_paths[spec],
        }

    return np.array(spec_true), np.array(spec_pred), spec_detail

def _true_confidence_weighted_vote(probs_list, num_classes):
    weights = np.zeros(num_classes)
    for p in probs_list:
        hard_pred = int(np.argmax(p))
        conf      = float(np.max(p))
        weights[hard_pred] += conf
    return int(np.argmax(weights)), weights


# ═════════════════════════════════════════════════════════════════════════
# A) SPECIMEN-LEVEL GLOBAL REPORT
# ═════════════════════════════════════════════════════════════════════════
def save_specimen_level_global_report(per_fold_results, model_name, class_names,
                                       output_dir, max_imgs_confusion=10,
                                       agg_method="majority"):
    """
    Aggregates every specimen across ALL folds (via `agg_method`: "majority"
    hard-vote or "weighted" confidence-summed vote), saves a global specimen-
    level confusion matrix + classification report + a per-specimen detail
    CSV, and triggers the existing top-confusions PDF.
    """
    output_dir = Path(output_dir)
    safe = model_name.replace("/", "_").replace(" ", "_")

    all_y_true    = np.concatenate([r["test_y_true"] for r in per_fold_results])
    all_y_pred    = np.concatenate([r["test_y_pred"] for r in per_fold_results])
    all_probs     = np.concatenate([r["test_probs"]  for r in per_fold_results])
    all_specimens = sum([r["test_specimens"] for r in per_fold_results], [])
    all_paths     = sum([r["test_paths"]     for r in per_fold_results], [])

    spec_y_true, spec_y_pred, spec_detail = specimen_majority_vote(
        all_y_true, all_y_pred, all_specimens, all_paths,
        probs=all_probs, agg_method=agg_method
    )

    num_classes = len(class_names)
    spec_acc  = accuracy_score(spec_y_true, spec_y_pred)
    spec_f1   = f1_score(spec_y_true, spec_y_pred, average="macro", zero_division=0)
    spec_prec = precision_score(spec_y_true, spec_y_pred, average="macro", zero_division=0)
    spec_rec  = recall_score(spec_y_true, spec_y_pred, average="macro", zero_division=0)
    spec_cm   = confusion_matrix(spec_y_true, spec_y_pred, labels=list(range(num_classes)))

    fig = _cm_figure(spec_cm, class_names, f"{model_name} — Specimen-Level Confusion Matrix")
    cm_path = output_dir / f"specimen_cm_{safe}_GLOBAL.png"
    fig.savefig(cm_path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    top_conf_path = output_dir / f"TOP_CONFUSIONS_{safe}.pdf"
    save_top_confusions_figure(
        spec_detail=spec_detail,
        class_names=class_names,
        save_path=top_conf_path,
        max_specimens_per_pair=max_imgs_confusion,
    )

    report = classification_report(all_y_true, all_y_pred,
                                labels=list(range(len(class_names))),
                                target_names=class_names,
                                zero_division=0, digits=4)
    report_path = output_dir / f"specimen_report_{safe}_GLOBAL.txt"
    with open(report_path, "w") as f:
        f.write(
            f"Model: {model_name}\nEvaluation: SPECIMEN-LEVEL\n"
            f"Aggregation method: {agg_method}\n\n"
            f"Accuracy  : {spec_acc:.4f}\nMacro-F1  : {spec_f1:.4f}\n"
            f"Precision : {spec_prec:.4f}\nRecall    : {spec_rec:.4f}\n\n{report}"
        )

    idx2species = {i: n for i, n in enumerate(class_names)}
    rows = []
    for spec, info in spec_detail.items():
        rows.append({
            "specimen":          spec,
            "true_species":      idx2species[info["true_label"]],
            "pred_species":      idx2species[info["pred_label"]],
            "correct":           info["true_label"] == info["pred_label"],
            "n_images":          info["n_images"],
            "misclassified_img": info["misclassified_img"],
            "correct_img":       info["correct_img"] or "",
            "vote_counts": json.dumps(
                {idx2species[int(k)]: v for k, v in info["vote_counts"].items()}
            ),
        })
    detail_path = output_dir / f"specimen_detail_{safe}.csv"
    pd.DataFrame(rows).to_csv(detail_path, index=False)

    print(f"    Saved specimen-level global CM     → {cm_path}")
    print(f"    Saved specimen-level global report → {report_path}")
    print(f"    Saved specimen detail CSV          → {detail_path}")
    print(f"    Saved top-confusions PDF           → {top_conf_path}")

    all_probs = np.concatenate([r["test_probs"] for r in per_fold_results])  
    tcw_y_true, tcw_y_pred, _ = specimen_majority_vote(
        all_y_true, all_y_pred, all_specimens, all_paths,
        probs=all_probs, agg_method="true_conf_weighted"
    )
    tcw_acc  = accuracy_score(tcw_y_true, tcw_y_pred)
    tcw_f1   = f1_score(tcw_y_true, tcw_y_pred, average="macro", zero_division=0)
    tcw_prec = precision_score(tcw_y_true, tcw_y_pred, average="macro", zero_division=0)
    tcw_rec  = recall_score(tcw_y_true, tcw_y_pred, average="macro", zero_division=0)

    with open(report_path, "a") as f:   # append to the SAME existing report file
        f.write(
            f"\n\n=== TRUE CONFIDENCE-WEIGHTED VOTE (added, global) ===\n\n"
            f"Accuracy  : {tcw_acc:.4f}\nMacro-F1  : {tcw_f1:.4f}\n"
            f"Precision : {tcw_prec:.4f}\nRecall    : {tcw_rec:.4f}\n"
        )
    print(f"    Appended true-confidence-weighted global metrics → {report_path}")

    return {
        "model_name": model_name,
        "spec_acc":   spec_acc,
        "spec_f1":    spec_f1,
        "spec_prec":  spec_prec,
        "spec_rec":   spec_rec,
        "spec_acc_true_conf_weighted": tcw_acc,   # NEW
        "spec_f1_true_conf_weighted":  tcw_f1,    # NEW
    }