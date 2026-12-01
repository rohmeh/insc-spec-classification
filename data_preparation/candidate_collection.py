import cv2
from PIL import Image

from data_preparation.sam3 import (
    run_sam3_detect,
    run_sam3_detect_batch,
)

from data_preparation.image_processing import (
    _find_file,
    is_on_border,
    crop_with_padding,
    adaptive_frame_interval,
)


_DETECT_CACHE = {}  # (cache_key, threshold) -> (box, score)

def clear_detection_cache():
    _DETECT_CACHE.clear()

def run_sam3_detect_cached(pil_image, processor, model, device, confidence_threshold, cache_key):
    key = (cache_key, confidence_threshold)
    if key in _DETECT_CACHE:
        return _DETECT_CACHE[key]
    result = run_sam3_detect(pil_image, processor, model, device, confidence_threshold)
    _DETECT_CACHE[key] = result
    return result

def collect_with_fallback(spec_rows, cfg, processor, model, device,
                          batch_size, pool="S1"):
    """Collect candidates; apply relaxed fallback if zero found (S1 only)."""

    candidates = collect_candidates(
        spec_rows, cfg, processor, model, device,
        batch_size=batch_size,
        pool=pool,
        use_border_check=(pool == "S1"),
        video_confidence=cfg.sam_confidence,
        photo_confidence=cfg.photo_confidence,
    )

    if len(candidates) == 0 and pool == "S1":

        print("  [!] Zero candidates at normal thresholds — trying fallback …")

        candidates = collect_candidates(
            spec_rows, cfg, processor, model, device,
            batch_size=batch_size,
            pool="S1",
            use_border_check=False,
            video_confidence=cfg.relaxed_confidence,
            photo_confidence=cfg.photo_confidence,
        )

    if getattr(cfg, "smoke_test", False):
        candidates = candidates[:cfg.smoke_max_candidates]

    return candidates

# ─── Per-specimen frame collection ────────────────────────────────────────────
def collect_candidates(spec_rows, cfg, processor, model, device,
                        batch_size,
                        pool="S1",
                        use_border_check=True,
                        video_confidence=0.85,
                        photo_confidence=0.60):
    """
    Collect all eligible crops for one specimen.

    Returns list of dicts:
        crop, score, source ("photo"|"video"),
        file_name, frame_index, row (original metadata row)
    """
    eligible  = []
    photo_rows = spec_rows[spec_rows["Technique"] == "Photo"]
    video_rows = spec_rows[spec_rows["Technique"] == "Video"]

    # Smoke test: restrict source files per specimen
    if getattr(cfg, "smoke_test", False):
        photo_rows = photo_rows.head(2)
        video_rows = video_rows.head(1)
    # Smoke test END

    # ── Photos ────────────────────────────────────────────────────────────────
    photo_pils, photo_meta, photo_keys = [], [], []
    for _, row in photo_rows.iterrows():
        found = _find_file(cfg.input_dir, row["Date"], row["File_name"])
        if not found:
            print(f"    [Photo] '{row['File_name']}' not found — skip")
            continue
        try:
            pil = Image.open(found[0]).convert("RGB")
        except Exception as e:
            print(f"    [Photo] open error: {e}")
            continue
        photo_pils.append(pil)
        photo_meta.append(row)
        photo_keys.append(str(found[0]))

    for i in range(0, len(photo_pils), batch_size):
        batch_imgs = photo_pils[i:i + batch_size]
        batch_rows = photo_meta[i:i + batch_size]
        batch_keys = photo_keys[i:i + batch_size]

        uncached_idx = [j for j, k in enumerate(batch_keys)
                         if (k, photo_confidence) not in _DETECT_CACHE]
        if uncached_idx:
            to_run = [batch_imgs[j] for j in uncached_idx]
            results = run_sam3_detect_batch(to_run, processor, model, device, photo_confidence,
                                             text_prompt=cfg.sam_text_prompt)
            for j, res in zip(uncached_idx, results):
                _DETECT_CACHE[(batch_keys[j], photo_confidence)] = res

        for pil, row, key in zip(batch_imgs, batch_rows, batch_keys):
            box, score = _DETECT_CACHE[(key, photo_confidence)]
            if box is None:
                print(f"    [Photo] {row['File_name']} — no detection")
                continue
            crop = crop_with_padding(pil, box, cfg.padding_factor)
            eligible.append({"crop": crop, "score": score, "source": "photo",
                             "file_name": str(row["File_name"]), "frame_index": None,
                             "row": row})
            print(f"    [Photo] {row['File_name']} score={score:.3f} ✓")

    # ── Videos ────────────────────────────────────────────────────────────────
    for _, row in video_rows.iterrows():
        found = _find_file(cfg.input_dir, row["Date"], row["File_name"])
        if not found:
            print(f"    [Video] '{row['File_name']}' not found — skip")
            continue

        cap   = cv2.VideoCapture(str(found[0]))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Determine interval
        if pool == "S2":
            interval = adaptive_frame_interval(total)
        else:
            interval = cfg.frame_interval

        print(f"    [Video] {row['File_name']} — {total} frames, interval={interval}")

        # Decode all needed frames first (same seeking method as before — unchanged)
        frame_pils, frame_idxs = [], []
        cur_idx = 0
        while cap.isOpened() and cur_idx < total:
            
            if (getattr(cfg, "smoke_test", False) and len(frame_pils) >= cfg.smoke_max_video_frames):
                break
            
            ok, frame = cap.read()
            if not ok:
                break
            if cur_idx % interval == 0:
                frame_pils.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                frame_idxs.append(cur_idx)
            cur_idx += 1
        cap.release()

        print(f"    [Video] {row['File_name']} — decoded {len(frame_pils)} frames, detecting in batches")

        # Run SAM3 detection in batches instead of one frame at a time
        for i in range(0, len(frame_pils), batch_size):
            batch_imgs = frame_pils[i:i + batch_size]
            batch_fidx = frame_idxs[i:i + batch_size]
            results = run_sam3_detect_batch(batch_imgs, processor, model, device, video_confidence,
                                             text_prompt=cfg.sam_text_prompt)

            for pil_f, f_idx, (box, score) in zip(batch_imgs, batch_fidx, results):
                if box is None:
                    continue
                passes_border = (
                    not is_on_border(box, pil_f.width, pil_f.height, cfg.border_margin)
                    if use_border_check else True
                )
                if passes_border:
                    crop = crop_with_padding(pil_f, box, cfg.padding_factor)
                    eligible.append({"crop": crop, "score": score, "source": "video",
                                     "file_name": str(row["File_name"]),
                                     "frame_index": f_idx, "row": row})

    return eligible
