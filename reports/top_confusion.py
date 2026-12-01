import math
import textwrap
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.backends.backend_pdf import PdfPages

from scipy.ndimage import convolve


def laplacian_blur_variance(path):
    """Return the Laplacian variance (focus measure) of an image. Higher = sharper."""
    try:
        img = Image.open(path).convert("L")          # grayscale
        arr = np.array(img, dtype=np.float32)
        # 3×3 Laplacian kernel
        kernel = np.array([[0, 1, 0],
                            [1,-4, 1],
                            [0, 1, 0]], dtype=np.float32)
        lap = convolve(arr, kernel)
        return float(np.var(lap))
    except Exception:
        return float("nan")


# ─── TOP CONFUSIONS PDF ──────────────────────────────────────────────────────
def save_top_confusions_figure(
    spec_detail,
    class_names,
    save_path,
    max_specimens_per_pair=12,
):
    """
    Multi-page PDF.  For every top-K (true→predicted) confusion pair:
      • One labelled section header.
      • One card per misclassified specimen, containing:
          ─ LEFT  panel : all WRONGLY-classified images in a grid
          ─ RIGHT panel : all CORRECTLY-classified images in a grid
        Under every thumbnail: filename, WxH, Laplacian blur variance.
    Images are loaded at their native size (thumbnail-capped at IMG_MAX for display).
    """

    # ── collect & rank confusion pairs ───────────────────────────────────────
    confusion_groups = defaultdict(list)
    for spec, info in spec_detail.items():
        t, p = info["true_label"], info["pred_label"]
        if t != p:
            confusion_groups[(t, p)].append(info | {"specimen": spec})

    sorted_confusions = sorted(
        confusion_groups.items(), key=lambda x: len(x[1]), reverse=True
    )

    if not sorted_confusions:
        print("  No misclassifications found — skipping top-confusions figure.")
        return

    # ── layout constants ─────────────────────────────────────────────────────
    IMG_MAX      = 160          # thumbnail cap (pixels) for display
    THUMB_IN     = 1.6          # thumbnail size in inches
    CAPTION_H    = 0.85         # inches below each thumb for caption text
    CELL_W       = THUMB_IN + 0.15
    CELL_H       = THUMB_IN + CAPTION_H
    COLS         = 8            # thumbnails per row inside each sub-panel
    PAGE_W       = 22.0         # PDF page width  (inches)
    PAGE_H       = 48.0         # PDF page height (inches)
    TOP_MARGIN   = 0.55         # inches reserved at top of each page for pair header
    SPEC_PAD     = 0.70         # vertical padding between specimen cards

    def _thumb(path):
        """Load image, return (PIL.Image thumbnail, width_px, height_px, blur_var)."""
        try:
            img    = Image.open(path).convert("RGB")
            orig_w, orig_h = img.size
            blur   = laplacian_blur_variance(path)
            img.thumbnail((IMG_MAX, IMG_MAX), Image.LANCZOS)
            return img, orig_w, orig_h, blur
        except Exception:
            return None, 0, 0, float("nan")

    def _caption(path, orig_w, orig_h, blur):
        name = Path(path).name
        # wrap long filenames
        name = "\n".join(textwrap.wrap(name, width=18))
        return f"{name}\n{orig_w}×{orig_h}px\nBlur: {blur:.1f}"

    def _draw_img_grid(fig, gs_cell, paths, pred_labels, true_label, title, title_color):
        """
        Fill one GridSpec cell with a labelled sub-grid of thumbnails.
        gs_cell  : a SubplotSpec to subdivide
        paths    : list of file paths
        Returns the matplotlib axes created (for tight layout awareness).
        """
        n = len(paths)
        if n == 0:
            ax = fig.add_subplot(gs_cell)
            ax.axis("off")
            ax.set_facecolor("#f8f8f8")
            ax.text(0.5, 0.5, f"— no {title.lower()} images —",
                    ha="center", va="center", fontsize=9,
                    color="gray", transform=ax.transAxes)
            return

        rows = math.ceil(n / COLS)
        cols = min(n, COLS)
        inner = gs_cell.subgridspec(rows + 1, cols,
                                    height_ratios=[0.18] + [1] * rows,
                                    hspace=0.05, wspace=0.08)

        # section title
        ax_t = fig.add_subplot(inner[0, :])
        ax_t.axis("off")
        ax_t.set_facecolor("#f0f0f0")
        ax_t.text(0.02, 0.5, title, fontsize=10, fontweight="bold",
                  color=title_color, va="center", transform=ax_t.transAxes)

        for i, path in enumerate(paths):
            r, c    = divmod(i, COLS)
            img, ow, oh, blur = _thumb(path)
            pred_lbl = pred_labels[i] if pred_labels else None

            ax = fig.add_subplot(inner[r + 1, c])
            ax.axis("off")
            if img is not None:
                ax.imshow(np.array(img))
            else:
                ax.text(0.5, 0.5, "ERR", ha="center", va="center",
                        fontsize=7, transform=ax.transAxes)

            cap = _caption(path, ow, oh, blur)
            if pred_lbl is not None and pred_lbl != true_label:
                cap += f"\n→ {class_names[pred_lbl]}"

            ax.set_title(cap, fontsize=5.5, pad=2,
                         color=title_color, loc="center",
                         wrap=True)

        # blank any leftover cells
        for i in range(n, rows * cols):
            r, c = divmod(i, COLS)
            try:
                ax = fig.add_subplot(inner[r + 1, c])
                ax.axis("off")
            except Exception:
                pass

    # ── estimate page budget per specimen card ────────────────────────────────
    def _card_height_in(info):
        """Approximate figure-inches needed for one specimen card."""
        nw = len(info["all_wrong_imgs"])
        nc = len(info["all_correct_imgs"])
        rows_w = math.ceil(max(nw, 1) / COLS)
        rows_c = math.ceil(max(nc, 1) / COLS)
        max_rows = max(rows_w, rows_c)
        return max_rows * CELL_H + 0.55   # 0.55 for specimen header

    # ── build pages ──────────────────────────────────────────────────────────
    with PdfPages(save_path) as pdf:
        for pair_idx, ((t, p), specimens) in enumerate(sorted_confusions):
            true_name = class_names[t]
            pred_name = class_names[p]
            specimens = specimens[:max_specimens_per_pair]

            # ── pack specimens onto pages ─────────────────────────────────────
            # each page starts with a pair-header row then fits as many
            # specimen cards as possible given PAGE_H.
            page_specs = []   # list of list-of-spec-info for each page

            current_page  = []
            used_h        = TOP_MARGIN

            for info in specimens:
                needed = _card_height_in(info) + SPEC_PAD
                if current_page and used_h + needed > PAGE_H:
                    page_specs.append(current_page)
                    current_page = []
                    used_h       = TOP_MARGIN
                current_page.append(info)
                used_h += needed

            if current_page:
                page_specs.append(current_page)

            for page_no, page_infos in enumerate(page_specs):
                fig = plt.figure(figsize=(PAGE_W, PAGE_H))

                # ── pair-level header ─────────────────────────────────────────
                fig.text(
                    0.01, 0.99,
                    f"#{pair_idx+1}  TRUE: {true_name}  →  PREDICTED: {pred_name}"
                    f"    (total misclassified specimens: {len(confusion_groups[(t,p)])})"
                    f"    page {page_no+1}/{len(page_specs)}",
                    fontsize=14, fontweight="bold", va="top",
                    color="#222222",
                )

                # ── outer grid: one row per specimen card on this page ────────
                n_cards   = len(page_infos)
                card_heights = [_card_height_in(info) for info in page_infos]
                total_card_h = sum(card_heights) + SPEC_PAD * n_cards
                # normalised height ratios
                h_ratios = [h / total_card_h for h in card_heights]

                outer = GridSpec(
                    n_cards, 1,
                    top=0.96, bottom=0.01,
                    left=0.01, right=0.99,
                    hspace=0.40,
                    height_ratios=h_ratios,
                    figure=fig,
                )

                for card_idx, info in enumerate(page_infos):
                    spec_name  = info["specimen"]
                    n_imgs     = info["n_images"]
                    vote_str   = ", ".join(
                        f"{class_names[int(k)]}×{v}"
                        for k, v in info["vote_counts"].items()
                    )
                    wrong_imgs = info["all_wrong_imgs"]
                    corr_imgs  = info["all_correct_imgs"]

                    # pred label per wrong image
                    wrong_pred_labels = [
                        lbl for lbl, path in info["pred_per_img"]
                        if path in wrong_imgs
                    ]
                    # (correct images all have pred == true_label by definition)

                    card_gs = outer[card_idx]

                    # specimen header as figure text aligned to card bbox
                    # (approximate y position)
                    y_frac = 0.96 - (sum(h_ratios[:card_idx]) * 0.95)
                    fig.text(
                        0.012, y_frac,
                        f"Specimen: {spec_name}   |   total images: {n_imgs}"
                        f"   |   votes: {vote_str}",
                        fontsize=8, fontstyle="italic", color="#444444",
                        va="top",
                    )

                    # split card into LEFT (wrong) / RIGHT (correct)
                    inner_card = card_gs.subgridspec(
                        1, 2, wspace=0.06
                    )

                    _draw_img_grid(
                        fig, inner_card[0, 0],
                        wrong_imgs,
                        wrong_pred_labels,
                        t,
                        f"✗  WRONG  ({len(wrong_imgs)} images)",
                        "#cc0000",
                    )
                    _draw_img_grid(
                        fig, inner_card[0, 1],
                        corr_imgs,
                        None,
                        t,
                        f"✓  CORRECT  ({len(corr_imgs)} images)",
                        "#007700",
                    )

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

    print(f"    Saved top-confusions figure → {save_path}")
