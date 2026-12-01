# training/metrics.py
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)



# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, class_names):
    return {
        "acc":       accuracy_score(y_true, y_pred),
        "f1":        f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="macro", zero_division=0),
        "cm":        confusion_matrix(y_true, y_pred,
                                      labels=list(range(len(class_names)))),
    }

def aggregate_to_specimen(probs, labels, specimens, class_names, agg_method="weighted"):
    """Aggregate per-image predictions to specimen level.
    agg_method="weighted": sum per-image softmax probs per specimen (confidence-
        weighted), then argmax.
    agg_method="majority": simple majority vote over each image's hard
        (argmax) prediction.
    Returns a dict shaped like compute_metrics()'s output, plus 'loss'
    (loss is always computed from the averaged probability at the true class,
    regardless of agg_method, since it needs a probability to be defined)."""
    spec_probs, spec_label = {}, {}
    for p, y, s in zip(probs, labels, specimens):
        spec_probs.setdefault(s, []).append(p)
        spec_label[s] = y

    y_true, y_pred, losses = [], [], []
    for s, plist in spec_probs.items():
        avg_p = np.mean(plist, axis=0)
        true  = int(spec_label[s])

        if agg_method == "majority":
            hard_preds = [int(np.argmax(p)) for p in plist]
            pred = int(Counter(hard_preds).most_common(1)[0][0])
        else:  # "weighted"
            pred = int(np.argmax(avg_p))

        y_true.append(true)
        y_pred.append(pred)
        losses.append(-np.log(max(avg_p[true], 1e-12)))

    m = compute_metrics(np.array(y_true), np.array(y_pred), class_names)
    m["loss"] = float(np.mean(losses))
    return m

# ─── NEW helper ─────────────────────────────────────────────────────────────
def _true_confidence_weighted_vote(probs_list, num_classes):
    """Hard-vote per image (argmax of that image's OWN prob vector), tallied
    with the image's own confidence (max softmax prob) as the vote weight —
    NOT the same as averaging full probability vectors (that's conf_weighted).
    Returns (pred_label, weight_vector)."""
    weights = np.zeros(num_classes)
    for p in probs_list:
        hard_pred = int(np.argmax(p))
        conf      = float(np.max(p))
        weights[hard_pred] += conf
    return int(np.argmax(weights)), weights

def aggregate_to_specimen_multi(probs, logits, labels, specimens, class_names, top_k=15):
    """Compute specimen-level TEST metrics under four aggregation methods,
    from the same per-image probs/logits/labels. Purely for reporting —
    does not affect training or checkpoint selection (that still uses
    cfg.specimen_agg via aggregate_to_specimen()).

    Methods:
      - "majority"       : simple majority vote of each image's hard (argmax) pred
      - "conf_weighted"  : sum per-image softmax probs per specimen, then argmax
      - "logit_avg"      : average raw logits per specimen, then argmax
      - "topk_vote"      : majority vote over only the K = min(n_images, top_k)
                            most-confident images (by max softmax prob) per specimen

    Returns {method_name: metrics_dict}, each dict matching compute_metrics()'s
    output plus "loss" (specimen-level NLL under that method's aggregated prob).
    """
    spec_probs, spec_logits, spec_label = {}, {}, {}
    for p, lg, y, s in zip(probs, logits, labels, specimens):
        spec_probs.setdefault(s, []).append(p)
        spec_logits.setdefault(s, []).append(lg)
        spec_label[s] = y

    results = {}

    # ── Simple majority vote ────────────────────────────────────────────────
    y_true, y_pred, losses = [], [], []
    for s, plist in spec_probs.items():
        true = int(spec_label[s])
        hard_preds = [int(np.argmax(p)) for p in plist]
        pred = int(Counter(hard_preds).most_common(1)[0][0])
        avg_p = np.mean(plist, axis=0)
        y_true.append(true); y_pred.append(pred)
        losses.append(-np.log(max(avg_p[true], 1e-12)))
    m = compute_metrics(np.array(y_true), np.array(y_pred), class_names)
    m["loss"] = float(np.mean(losses))
    results["majority"] = m

    # ── Confidence-weighted vote (sum probs across specimen, argmax) ───────
    y_true, y_pred, losses = [], [], []
    for s, plist in spec_probs.items():
        true = int(spec_label[s])
        avg_p = np.mean(plist, axis=0)
        pred = int(np.argmax(avg_p))
        y_true.append(true); y_pred.append(pred)
        losses.append(-np.log(max(avg_p[true], 1e-12)))
    m = compute_metrics(np.array(y_true), np.array(y_pred), class_names)
    m["loss"] = float(np.mean(losses))
    results["conf_weighted"] = m

    # ── Logit averaging ──────────────────────────────────────────────────────
    y_true, y_pred, losses = [], [], []
    for s, llist in spec_logits.items():
        true = int(spec_label[s])
        avg_logit = np.mean(llist, axis=0)
        exp_l = np.exp(avg_logit - np.max(avg_logit))   # softmax just for the loss term
        avg_p = exp_l / exp_l.sum()
        pred = int(np.argmax(avg_logit))
        y_true.append(true); y_pred.append(pred)
        losses.append(-np.log(max(avg_p[true], 1e-12)))
    m = compute_metrics(np.array(y_true), np.array(y_pred), class_names)
    m["loss"] = float(np.mean(losses))
    results["logit_avg"] = m

    # ── Top-K vote (K = min(n_images_for_specimen, top_k)) ──────────────────
    y_true, y_pred, losses = [], [], []
    for s, plist in spec_probs.items():
        true = int(spec_label[s])
        confidences = [float(np.max(p)) for p in plist]
        k = min(len(plist), top_k)
        top_idx = np.argsort(confidences)[::-1][:k]
        top_preds = [int(np.argmax(plist[i])) for i in top_idx]
        pred = int(Counter(top_preds).most_common(1)[0][0])
        avg_p_top = np.mean([plist[i] for i in top_idx], axis=0)
        y_true.append(true); y_pred.append(pred)
        losses.append(-np.log(max(avg_p_top[true], 1e-12)))
    m = compute_metrics(np.array(y_true), np.array(y_pred), class_names)
    m["loss"] = float(np.mean(losses))
    results["topk_vote"] = m
    
    y_true, y_pred, losses = [], [], []
    n_classes = len(class_names)
    for s, plist in spec_probs.items():
        true = int(spec_label[s])
        pred, weights = _true_confidence_weighted_vote(plist, n_classes)
        wsum = weights.sum()
        prob_like = weights / wsum if wsum > 0 else np.full(n_classes, 1.0 / n_classes)
        y_true.append(true); y_pred.append(pred)
        losses.append(-np.log(max(prob_like[true], 1e-12)))
    m = compute_metrics(np.array(y_true), np.array(y_pred), class_names)
    m["loss"] = float(np.mean(losses))
    results["true_conf_weighted"] = m

    return results


def compute_class_weights(indices, cache, species2idx, device):
    counts  = Counter(cache.samples[i][1] for i in indices)
    C, N    = len(species2idx), sum(counts.values())
    weights = torch.zeros(C, dtype=torch.float32)
    for sp, idx in species2idx.items():
        weights[idx] = N / (C * max(counts.get(sp, 1), 1))
    weights /= weights.mean()
    return weights.to(device)

class FocalLoss(nn.Module):
    """Multi-class focal loss with per-class alpha weighting."""
    def __init__(self, alpha, gamma=1.5, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(
            logits, targets, weight=self.alpha,
            label_smoothing=self.label_smoothing, reduction="none"
        )
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        return focal.mean()

def cm_figure(cm, class_names, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names)-1)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    return fig