from pathlib import Path
import numpy as np

def _find_file(input_dir, date_val, file_name):
    """
    Locate a source file under input_dir. Tries the year-folder layout
    first (input_dir/<YYYY>/...) for backward compatibility with the
    original dataset. Falls back to a full recursive search under
    input_dir if that fails — this covers layouts without a year folder
    (e.g. input_dir/<species>/<obs_id>/<file>) and any Date strings that
    aren't year-first.
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        return []

    year = str(date_val)[:4]
    year_path = input_dir / year
    if year_path.exists():
        found = list(year_path.rglob(str(file_name)))
        if found:
            return found

    return list(input_dir.rglob(str(file_name)))

# ─── Geometry helpers ─────────────────────────────────────────────────────────

def is_on_border(box, img_width, img_height, border_margin):
    xmin, ymin, xmax, ymax = box
    return (xmin <= border_margin or ymin <= border_margin or
            xmax >= img_width  - border_margin or
            ymax >= img_height - border_margin)


def crop_with_padding(image, box, padding_factor=0.02):
    xmin, ymin, xmax, ymax = box
    w, h  = image.size
    pad   = np.random.uniform(0.0, padding_factor)
    pad_x = (xmax - xmin) * pad
    pad_y = (ymax - ymin) * pad
    return image.crop((
        max(0, int(xmin - pad_x)),
        max(0, int(ymin - pad_y)),
        min(w, int(xmax + pad_x)),
        min(h, int(ymax + pad_y)),
    ))


# ─── Adaptive video frame rate (S2) ───────────────────────────────────────────

def adaptive_frame_interval(total_frames):
    if total_frames < 150:    return 5
    if total_frames < 600:    return 15
    if total_frames < 1500:   return 30
    return 60


# ─── Save one crop to the pool folder ─────────────────────────────────────────
def save_crop(crop, pool, orig_row, filename, output_dir, cfg):
    orig_fname = str(orig_row["File_name"])
    found      = _find_file(cfg.input_dir, orig_row["Date"], orig_fname)
    if found:
        rel = found[0].parent.relative_to(cfg.input_dir)
    else:
        # Shouldn't normally trigger — collect_candidates already
        # confirmed the file exists on disk before we got here.
        rel = Path(str(orig_row["Date"])[:4] or "unknown_date")
    dest_dir  = Path(output_dir) / pool / rel
    dest_dir.mkdir(parents=True, exist_ok=True)
    save_path = dest_dir / filename
    crop.save(save_path)
    return save_path