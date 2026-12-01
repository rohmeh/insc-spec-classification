from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.metrics import classification_report

from training.metrics import (
    compute_metrics, aggregate_to_specimen, aggregate_to_specimen_multi,
    compute_class_weights, FocalLoss, cm_figure,
)
from training.models import LR_CONFIG
from training.data import BeeDataset, print_fold_class_distribution


def run_epoch(model, loader, criterion, optimizer, device, gpu_aug, normalize,
              train=True, desc=""):
    model.train() if train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    all_probs, all_specs = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        pbar = tqdm(loader, desc=desc, leave=False, ncols=100)
        for batch in pbar:
            imgs   = batch[0].to(device)
            labels = batch[1].to(device)
            specs  = batch[3]
            if train:
                imgs = gpu_aug(imgs)
                optimizer.zero_grad()
            else:
                imgs = normalize(imgs)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.float32
            ):
                logits = model(imgs)
                loss   = criterion(logits, labels)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            probs = torch.softmax(logits.detach(), dim=1)
            all_preds.extend(logits.argmax(1).detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_specs.extend(specs)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    return (total_loss / len(loader.dataset), np.array(all_preds), np.array(all_labels),
            np.array(all_probs), all_specs)


def run_inference(model, loader, criterion, device, normalize):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    all_probs, all_logits, all_specs, all_paths = [], [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference", leave=False, ncols=100):
            imgs   = batch[0].to(device)
            labels = batch[1].to(device)
            imgs   = normalize(imgs)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.float32
            ):
                logits = model(imgs)
                loss   = criterion(logits, labels)
            total_loss += loss.item() * imgs.size(0)
            probs = torch.softmax(logits.detach(), dim=1)
            all_preds.extend(logits.argmax(1).detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_logits.extend(logits.detach().float().cpu().numpy())
            all_specs.extend(batch[3])
            all_paths.extend(batch[4])
    return (total_loss / len(loader.dataset),
            np.array(all_preds), np.array(all_labels),
            np.array(all_probs), np.array(all_logits), all_specs, all_paths)


def make_loader(ds, batch_size, num_workers, pin_memory, shuffle=False):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory,
                      persistent_workers=False)


def plot_training_curves(history, model_name, fold_idx, output_dir):
    safe   = model_name.replace("/", "_").replace(" ", "_")
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (tk, vk, ylabel) in zip(axes, [
        ("train_loss","val_loss","Loss"),
        ("train_acc", "val_acc", "Accuracy"),
        ("train_f1",  "val_f1",  "F1 Macro"),
    ]):
        ax.plot(epochs, history[tk], label="Train", linewidth=1.5)
        ax.plot(epochs, history[vk], label="Val",   linewidth=1.5)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(f"{model_name} — fold {fold_idx} — {ylabel}")
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / f"curves_{safe}_fold{fold_idx}.png",
                dpi=150, bbox_inches="tight")
    plt.close()


# ─── One fold train + eval ────────────────────────────────────────────────────

def train_one_fold(model, model_name, fold_idx,
                   train_indices, val_indices, test_indices,
                   global_cache, class_names, species2idx,
                   backbone_params, head_params, cfg,
                   gpu_aug, normalize, output_dir, device):

    print_fold_class_distribution(train_indices, val_indices, test_indices,
                                   global_cache, class_names, 
                                   model_name, fold_idx)

    train_ds = BeeDataset(global_cache, train_indices, species2idx)
    val_ds   = BeeDataset(global_cache, val_indices,   species2idx)
    test_ds  = BeeDataset(global_cache, test_indices,  species2idx)

    pm = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"))
    train_loader = make_loader(train_ds, cfg.batch_size, **pm, shuffle=True)
    val_loader   = make_loader(val_ds,   cfg.batch_size, **pm)
    test_loader  = make_loader(test_ds,  cfg.batch_size, **pm)

    if cfg.loss_type == "focal":
        w         = compute_class_weights(train_indices, global_cache, species2idx, device)
        criterion = FocalLoss(alpha=w, gamma=cfg.focal_gamma, label_smoothing=cfg.label_smoothing)
    elif cfg.weighted_loss:
        w         = compute_class_weights(train_indices, global_cache, species2idx, device)
        criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    bb_lr, head_lr = LR_CONFIG[model_name]
    param_groups   = [{"params": head_params, "lr": head_lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": bb_lr})
    optimizer = optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.num_epochs, eta_min=1e-7
    )

    safe     = model_name.replace("/", "_").replace(" ", "_")
    ckpt_dir = output_dir / "checkpoints" / safe / f"fold_{fold_idx}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1      = -1.0
    best_val_loss    = float("inf")
    best_epoch       = 0
    patience_counter = 0
    history          = defaultdict(list)
    ema_spec_f1, ema_img_f1     = None, None
    ema_spec_loss, ema_img_loss = None, None

    print(f"\n{'─'*74}")
    print(f"  {model_name} | fold={fold_idx}")
    print(f"  train={len(train_indices)}  val={len(val_indices)}  test={len(test_indices)}")
    print(f"{'─'*74}")

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()
        tr_loss, tr_p, tr_y, tr_probs, tr_specs = run_epoch(
            model, train_loader, criterion, optimizer, device,
            gpu_aug, normalize, train=True, desc=f"Ep{epoch:3d} train"
        )
        va_loss, va_p, va_y, va_probs, va_specs = run_epoch(
            model, val_loader, criterion, None, device,
            gpu_aug, normalize, train=False, desc=f"Ep{epoch:3d}   val"
        )
        scheduler.step()
        tr_m      = compute_metrics(tr_y, tr_p, class_names)
        va_m      = compute_metrics(va_y, va_p, class_names)
        va_m_spec = aggregate_to_specimen(va_probs, va_y, va_specs, class_names,
                                          agg_method=cfg.specimen_agg)

        for k, v in [("train_loss", tr_loss), ("val_loss", va_loss),
                     ("train_acc", tr_m["acc"]), ("val_acc", va_m["acc"]),
                     ("train_f1",  tr_m["f1"]),  ("val_f1",  va_m["f1"]),
                     ("val_spec_loss", va_m_spec["loss"]),
                     ("val_spec_acc",  va_m_spec["acc"]),
                     ("val_spec_f1",   va_m_spec["f1"])]:
            history[k].append(v)
            
        # NEW
        a = cfg.metric_ema_alpha
        ema_spec_f1  = va_m_spec["f1"]   if ema_spec_f1  is None else a * va_m_spec["f1"]   + (1 - a) * ema_spec_f1
        ema_img_f1   = va_m["f1"]        if ema_img_f1   is None else a * va_m["f1"]        + (1 - a) * ema_img_f1
        ema_spec_loss = va_m_spec["loss"] if ema_spec_loss is None else a * va_m_spec["loss"] + (1 - a) * ema_spec_loss
        ema_img_loss  = va_loss           if ema_img_loss  is None else a * va_loss           + (1 - a) * ema_img_loss

        if cfg.selection_level == "specimen":
            selection_metric, selection_loss = ema_spec_f1, ema_spec_loss
        elif cfg.selection_level == "image":
            selection_metric, selection_loss = ema_img_f1, ema_img_loss
        else:  # combined
            w = cfg.spec_weight
            selection_metric = w * ema_spec_f1  + (1 - w) * ema_img_f1
            selection_loss   = w * ema_spec_loss + (1 - w) * ema_img_loss

        f1_improved   = selection_metric > best_val_f1 + cfg.min_delta
        f1_tied       = abs(selection_metric - best_val_f1) <= cfg.min_delta
        loss_improved = selection_loss < best_val_loss
        improved      = f1_improved or (f1_tied and loss_improved)

        in_warmup = epoch <= cfg.warmup_epochs
        flag = "✅" if improved else ("🔥" if in_warmup else "  ")
        print(
            f"  Ep {epoch:3d}/{cfg.num_epochs} | "
            f"loss img {tr_loss:.4f}/{va_loss:.4f} spec {va_m_spec['loss']:.4f} | "
            f"acc img {tr_m['acc']:.3f}/{va_m['acc']:.3f} spec {va_m_spec['acc']:.3f} | "
            f"f1 img {tr_m['f1']:.3f}/{va_m['f1']:.3f} spec {va_m_spec['f1']:.3f} | "
            f"sel[{cfg.selection_level}] {selection_metric:.4f} (raw ema, patience={patience_counter}) | "
            f"{time.time()-t0:.1f}s {flag}"
        )
        if improved:
            best_val_f1      = selection_metric
            best_val_loss    = selection_loss
            best_epoch       = epoch
            patience_counter = 0
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "val_f1": selection_metric, "val_acc": va_m["acc"],
                 "val_spec_f1": va_m_spec["f1"], "val_spec_acc": va_m_spec["acc"]},
                ckpt_dir / "best_model.pth",
            )
        elif not in_warmup:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"  ⏹  Early stop at epoch {epoch} "
                      f"(best_epoch={best_epoch}, "
                      f"best_val_f1[{cfg.selection_level}, EMA]={best_val_f1:.4f})")
                break

    # ── Test evaluation ───────────────────────────────────────────────────────
    ckpt = torch.load(ckpt_dir / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    te_loss, te_p, te_y, te_probs, te_logits, te_specs, te_paths = run_inference(
        model, test_loader, criterion, device, normalize
    )
    te_m      = compute_metrics(te_y, te_p, class_names)
    te_m_spec = aggregate_to_specimen(te_probs, te_y, te_specs, class_names,
                                      agg_method=cfg.specimen_agg)

    te_m_spec_multi = aggregate_to_specimen_multi(
        te_probs, te_logits, te_y, te_specs, class_names,
        top_k=cfg.topk_specimen_k,
    )

    fig2 = cm_figure(te_m["cm"], class_names,
                     title=f"{model_name} — fold {fold_idx}")
    fig2.savefig(output_dir / f"cm_{safe}_fold{fold_idx}.png",
                 dpi=150, bbox_inches="tight")
    plt.close(fig2)

    report = classification_report(te_y, te_p,
                                   labels=list(range(len(class_names))),
                                   target_names=class_names,
                                   zero_division=0, digits=4)

    multi_lines = "\n".join(
        f"    {method:<16s} acc={m['acc']:.4f}  f1={m['f1']:.4f}  "
        f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  loss={m['loss']:.4f}"
        for method, m in te_m_spec_multi.items()
    )

    with open(output_dir / f"report_{safe}_fold{fold_idx}.txt", "w") as f:
        f.write(f"Model: {model_name}\nFold: {fold_idx}\n"
                f"Selection level: {cfg.selection_level}\n"
                f"Best epoch: {best_epoch}\n"
                f"Best val macro-F1 ({cfg.selection_level}): {best_val_f1:.4f}\n"
                f"Test loss — image: {te_loss:.4f}  specimen ({cfg.specimen_agg}): {te_m_spec['loss']:.4f}\n"
                f"Test acc  — image: {te_m['acc']:.4f}  specimen ({cfg.specimen_agg}): {te_m_spec['acc']:.4f}\n"
                f"Test f1   — image: {te_m['f1']:.4f}  specimen ({cfg.specimen_agg}): {te_m_spec['f1']:.4f}\n\n"
                f"Specimen-level test metrics — all aggregation methods "
                f"(top-K vote uses K=min(n_images,{cfg.topk_specimen_k})):\n"
                f"{multi_lines}\n\n{report}")

    plot_training_curves(history, model_name, fold_idx, output_dir)

    print(f"  → fold {fold_idx} test  "
          f"img: acc={te_m['acc']:.4f} f1={te_m['f1']:.4f}  |  "
          f"spec: acc={te_m_spec['acc']:.4f} f1={te_m_spec['f1']:.4f}")

    return {
        "model_name":     model_name,
        "fold":           fold_idx,
        "best_epoch":     best_epoch,
        "best_val_f1":    best_val_f1,
        "test_loss":      te_loss,
        "test_acc":       te_m["acc"],
        "test_f1":        te_m["f1"],
        "test_precision": te_m["precision"],
        "test_recall":    te_m["recall"],
        "test_cm":        te_m["cm"],
        "test_y_true":    te_y,
        "test_y_pred":    te_p,
        "test_probs":     te_probs,
        "test_logits":    te_logits,
        "test_specimens": te_specs,
        "test_paths":     te_paths,
        "test_spec_multi": te_m_spec_multi,   # {method_name: metrics_dict}
    }
