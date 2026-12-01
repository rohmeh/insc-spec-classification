# training/inference.py

import json
import re
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from training.models import MODEL_BUILD_FNS
from training.data import build_transforms

from data_preparation.sam3 import load_sam3, run_sam3_detect_batch


# =============================================================================
# SUPPORTED INPUT FORMATS
# =============================================================================

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".m4v"}


# =============================================================================
# INPUT DISCOVERY
# =============================================================================


def discover_specimens(input_dir):
    """
    Recursively discover specimens.

    Each directory containing supported image/video files
    is treated as a specimen.

    Specimen ID = relative path from input_dir to the
    directory containing the files.

    Files directly inside input_dir form one specimen.
    """

    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Inference input directory does not exist: {input_dir}"
        )

    supported_extensions = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

    specimens = defaultdict(list)

    for file_path in input_dir.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        parent = file_path.parent

        # Relative path from the inference root.
        relative_parent = parent.relative_to(input_dir)

        # Files directly in the root.
        if relative_parent == Path("."):
            specimen_id = input_dir.name
        else:
            specimen_id = relative_parent.as_posix()

        specimens[specimen_id].append(file_path)

    return {
        specimen_id: sorted(files)
        for specimen_id, files in sorted(specimens.items())
    }



# =============================================================================
# CHECKPOINT DISCOVERY
# =============================================================================

def discover_checkpoints(checkpoint_root, model_name):
    """
    Discover all best_model.pth checkpoints for the requested model.

    Supports:

        checkpoint_root/
            checkpoints/
                ConvNeXt-Tiny/
                    fold_0/best_model.pth

    And:

        checkpoint_root/
            run0_seed42/
                checkpoints/
                    ConvNeXt-Tiny/
                        fold_0/best_model.pth

    Returns a sorted list of checkpoint paths.
    """

    checkpoint_root = Path(checkpoint_root)

    if not checkpoint_root.exists():
        raise FileNotFoundError(
            f"Checkpoint directory does not exist: {checkpoint_root}"
        )

    checkpoints = []

    for path in checkpoint_root.rglob("best_model.pth"):

        # The parent directory must be fold_<number>.
        fold_match = re.fullmatch(r"fold_(\d+)", path.parent.name)

        if fold_match is None:
            continue

        # The directory above fold_<number> must match the model name.
        if path.parent.parent.name != model_name:
            continue

        checkpoints.append(path)

    checkpoints = sorted(
        checkpoints,
        key=lambda p: (
            str(p.parent.parent.parent),
            int(re.search(r"fold_(\d+)", p.parent.name).group(1))
        )
    )

    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found for model '{model_name}' "
            f"inside {checkpoint_root}"
        )

    return checkpoints


def load_label_map(checkpoint_root):
    """
    Load label_map.json.

    Expected file:
        checkpoint_root/label_map.json

    Supports either:
        {"Bombus terrestris": 0, "Bombus lapidarius": 1}

    Or:
        {"0": "Bombus terrestris", "1": "Bombus lapidarius"}
    """

    checkpoint_root = Path(checkpoint_root)

    possible_paths = [
        checkpoint_root / "label_map.json",
    ]

    # Also support a label map stored inside a run directory.
    possible_paths.extend(
        sorted(checkpoint_root.glob("run*_seed*/label_map.json"))
    )

    label_path = next(
        (p for p in possible_paths if p.exists()),
        None
    )

    if label_path is None:
        raise FileNotFoundError(
            f"label_map.json not found inside {checkpoint_root}"
        )

    with open(label_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    if not isinstance(label_map, dict) or not label_map:
        raise ValueError("label_map.json is empty or invalid.")

    # species -> index
    if all(isinstance(v, int) for v in label_map.values()):
        species2idx = {
            str(k): int(v)
            for k, v in label_map.items()
        }

    # index -> species
    else:
        species2idx = {
            str(v): int(k)
            for k, v in label_map.items()
        }

    idx2species = {
        idx: species
        for species, idx in species2idx.items()
    }

    expected_indices = list(range(len(idx2species)))

    if sorted(idx2species.keys()) != expected_indices:
        raise ValueError(
            "Class indices in label_map.json must be consecutive "
            "integers starting from zero."
        )

    return species2idx, idx2species


# =============================================================================
# DETERMINISTIC IMAGE CROPPING
# =============================================================================

def crop_detected_insect(pil_image, box, padding_factor=0.02):
    """
    Crop the SAM3 detection with deterministic padding.

    Unlike the training crop helper, this function does not use random
    padding. The same image and bounding box always produce the same crop.
    """

    width, height = pil_image.size

    x1, y1, x2, y2 = map(float, box)

    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)

    pad_x = box_width * padding_factor
    pad_y = box_height * padding_factor

    x1 = max(0, int(round(x1 - pad_x)))
    y1 = max(0, int(round(y1 - pad_y)))

    x2 = min(width, int(round(x2 + pad_x)))
    y2 = min(height, int(round(y2 + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return None

    return pil_image.crop((x1, y1, x2, y2)).convert("RGB")


# =============================================================================
# IMAGE AND VIDEO READING
# =============================================================================

def load_photo(path):
    """Read one photo as an RGB PIL image."""

    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception as e:
        print(f"    [Photo] Could not open {path.name}: {e}")
        return None


def iter_video_frames(path, frame_interval, batch_size):
    """
    Yield sampled video frames in batches.

    Returns:
        [(frame_index, PIL_image), ...]
    """

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print(f"    [Video] Could not open {path.name}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(
        f"    [Video] {path.name}: "
        f"{total_frames} frames, interval={frame_interval}"
    )

    batch = []
    frame_index = 0

    try:
        while True:

            ok, frame = cap.read()

            if not ok:
                break

            if frame_index % frame_interval == 0:

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                pil_image = Image.fromarray(rgb)

                batch.append((frame_index, pil_image))

                if len(batch) >= batch_size:
                    yield batch
                    batch = []

            frame_index += 1

        if batch:
            yield batch

    finally:
        cap.release()


# =============================================================================
# SAM3 DETECTION
# =============================================================================

def detect_and_crop_batch(
    pil_images,
    processor,
    model,
    device,
    confidence_threshold,
    text_prompt,
    padding_factor
):
    """
    Run SAM3 on a batch of images and return detected insect crops.

    Each result is:
        (crop, detection_score)

    If SAM3 does not detect an insect:
        (None, None)
    """

    if not pil_images:
        return []

    detections = run_sam3_detect_batch(
        pil_images,
        processor,
        model,
        device,
        confidence_threshold,
        text_prompt=text_prompt
    )

    results = []

    for pil_image, (box, score) in zip(pil_images, detections):

        if box is None:
            results.append((None, None))
            continue

        crop = crop_detected_insect(
            pil_image,
            box,
            padding_factor=padding_factor
        )

        results.append((crop, score))

    return results


# =============================================================================
# SPECIMEN CROP COLLECTION
# =============================================================================

def collect_specimen_crops(
    specimen_name,
    files,
    cfg,
    sam_processor,
    sam_model,
    sam_device
):
    """
    Collect SAM3 insect crops from all photos and videos belonging
    to one specimen.

    Photos and videos are handled identically after detection.

    Returns a list of dictionaries containing:
        crop
        source_file
        source_type
        frame_index
        detection_score
    """

    candidates = []

    inference_batch_size = max(
        1,
        int(getattr(cfg, "inference_batch_size", 32))
    )

    frame_interval = max(
        1,
        int(getattr(cfg, "inference_frame_interval", 5))
    )

    photo_confidence = float(
        getattr(cfg, "photo_confidence", 0.60)
    )

    video_confidence = float(
        getattr(cfg, "sam_confidence", 0.85)
    )

    text_prompt = getattr(
        cfg,
        "sam_text_prompt",
        "insect"
    )

    padding_factor = float(
        getattr(cfg, "padding_factor", 0.02)
    )

    photos = [
        p for p in files
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    videos = [
        p for p in files
        if p.suffix.lower() in VIDEO_EXTENSIONS
    ]

    print(f"\n  Specimen: {specimen_name}")
    print(f"  Photos  : {len(photos)}")
    print(f"  Videos  : {len(videos)}")

    # -------------------------------------------------------------------------
    # Photos
    # -------------------------------------------------------------------------

    for start in range(0, len(photos), inference_batch_size):

        batch_paths = photos[start:start + inference_batch_size]

        batch_images = []

        for path in batch_paths:
            image = load_photo(path)

            if image is not None:
                batch_images.append((path, image))

        if not batch_images:
            continue

        crops = detect_and_crop_batch(
            [item[1] for item in batch_images],
            sam_processor,
            sam_model,
            sam_device,
            photo_confidence,
            text_prompt,
            padding_factor
        )

        for (path, _), (crop, score) in zip(batch_images, crops):

            if crop is None:
                print(f"    [Photo] {path.name}: no detection")
                continue

            candidates.append({
                "crop": crop,
                "source_file": str(path),
                "source_type": "photo",
                "frame_index": None,
                "detection_score": float(score)
            })

            print(
                f"    [Photo] {path.name}: "
                f"detection={score:.3f}"
            )

    # -------------------------------------------------------------------------
    # Videos
    # -------------------------------------------------------------------------

    for path in videos:

        for frame_batch in iter_video_frames(
            path,
            frame_interval,
            inference_batch_size
        ):

            frame_images = [
                item[1]
                for item in frame_batch
            ]

            crops = detect_and_crop_batch(
                frame_images,
                sam_processor,
                sam_model,
                sam_device,
                video_confidence,
                text_prompt,
                padding_factor
            )

            for (frame_index, _), (crop, score) in zip(
                frame_batch,
                crops
            ):

                if crop is None:
                    continue

                candidates.append({
                    "crop": crop,
                    "source_file": str(path),
                    "source_type": "video",
                    "frame_index": int(frame_index),
                    "detection_score": float(score)
                })

        print(
            f"    [Video] Finished processing {path.name}"
        )

    print(
        f"  Total detected crops for {specimen_name}: "
        f"{len(candidates)}"
    )

    return candidates


# =============================================================================
# CLASSIFICATION DATASET
# =============================================================================

class InferenceCropDataset(Dataset):

    def __init__(self, candidates, cache_transform):
        self.candidates = candidates
        self.cache_transform = cache_transform

    def __len__(self):
        return len(self.candidates)

    def __getitem__(self, idx):

        crop = self.candidates[idx]["crop"]
        tensor = self.cache_transform(crop)
        return tensor


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_classification_model(
    checkpoint_path,
    model_name,
    num_classes,
    cfg,
    device
):
    """
    Build the requested model and load one fold/seed checkpoint.
    """

    if model_name not in MODEL_BUILD_FNS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available models: {list(MODEL_BUILD_FNS.keys())}"
        )

    build_fn = MODEL_BUILD_FNS[model_name]

    model, _, _, _ = build_fn(
        num_classes,
        cfg.head_dropout,
        device
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"'model_state_dict' not found in {checkpoint_path}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)
    model.eval()

    return model


# =============================================================================
# CLASSIFICATION
# =============================================================================

def classify_crops_with_checkpoint(
    candidates,
    model,
    cache_transform,
    normalize,
    device,
    batch_size
):
    """
    Classify all detected crops using one checkpoint.

    Returns:
        probabilities: numpy array of shape (N, num_classes)
    """

    if not candidates:
        return np.empty((0, 0), dtype=np.float32)

    dataset = InferenceCropDataset(
        candidates,
        cache_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    all_probabilities = []

    model.eval()

    with torch.inference_mode():

        for images in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            # Deterministic ImageNet normalization.
            # No random augmentation or colour jitter.
            images = normalize(images)

            logits = model(images)

            # Support models that return a tuple/list.
            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            # Support models that return a dictionary.
            if isinstance(logits, dict):
                if "logits" in logits:
                    logits = logits["logits"]
                else:
                    raise ValueError(
                        "Model returned a dictionary without a 'logits' key."
                    )

            probabilities = torch.softmax(
                logits.float(),
                dim=1
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    return np.concatenate(
        all_probabilities,
        axis=0
    )


# =============================================================================
# FRAME-LEVEL VOTING
# =============================================================================

def aggregate_checkpoint_votes(checkpoint_probabilities):
    """
    Aggregate predictions from all fold/seed checkpoints for each frame.

    checkpoint_probabilities:
        List of arrays, each with shape (N_frames, N_classes).

    Two quantities are returned:

        frame_probabilities:
            Mean probability vector across all checkpoints.

        frame_predictions:
            Majority hard-label vote across all checkpoints.

    In a tie, the class with the highest mean probability wins.
    """

    if not checkpoint_probabilities:
        raise ValueError("No checkpoint predictions were provided.")

    stacked = np.stack(
        checkpoint_probabilities,
        axis=0
    )

    # Shape: (N_checkpoints, N_frames, N_classes)
    frame_probabilities = stacked.mean(axis=0)

    hard_predictions = stacked.argmax(axis=2)

    n_frames = hard_predictions.shape[1]
    n_classes = stacked.shape[2]

    frame_predictions = np.zeros(
        n_frames,
        dtype=np.int64
    )

    for i in range(n_frames):

        counts = np.bincount(
            hard_predictions[:, i],
            minlength=n_classes
        )

        winners = np.flatnonzero(
            counts == counts.max()
        )

        if len(winners) == 1:
            frame_predictions[i] = winners[0]
        else:
            # Resolve ties using the averaged probability.
            frame_predictions[i] = winners[
                frame_probabilities[i, winners].argmax()
            ]

    return frame_predictions, frame_probabilities


# =============================================================================
# SPECIMEN-LEVEL AGGREGATION
# =============================================================================

def aggregate_specimen(
    frame_predictions,
    frame_probabilities,
    method="weighted"
):
    """
    Aggregate frame predictions into one specimen prediction.

    majority:
        Every frame contributes one hard-label vote.

    weighted:
        Average probability vectors across all frames and choose
        the class with the highest mean probability.

    Returns:
        predicted_class_index
        specimen_probability_vector
    """

    if len(frame_predictions) == 0:
        return None, None

    if method == "majority":

        n_classes = frame_probabilities.shape[1]

        counts = np.bincount(
            frame_predictions,
            minlength=n_classes
        )

        winners = np.flatnonzero(
            counts == counts.max()
        )

        if len(winners) == 1:
            prediction = int(winners[0])
        else:
            mean_probabilities = frame_probabilities.mean(axis=0)

            prediction = int(
                winners[mean_probabilities[winners].argmax()]
            )

        specimen_probabilities = frame_probabilities.mean(axis=0)

    elif method == "weighted":

        specimen_probabilities = frame_probabilities.mean(axis=0)

        prediction = int(
            specimen_probabilities.argmax()
        )

    else:
        raise ValueError(
            "Specimen aggregation must be 'majority' or 'weighted'."
        )

    return prediction, specimen_probabilities


# =============================================================================
# CSV OUTPUT
# =============================================================================

def save_inference_outputs(
    output_dir,
    frame_rows,
    specimen_rows
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_df = pd.DataFrame(frame_rows)
    specimen_df = pd.DataFrame(specimen_rows)

    frame_path = output_dir / "frame_predictions.csv"
    specimen_path = output_dir / "specimen_predictions.csv"

    frame_df.to_csv(frame_path, index=False)
    specimen_df.to_csv(specimen_path, index=False)

    print("\nOutput files:")
    print(f"  Frame predictions    : {frame_path}")
    print(f"  Specimen predictions : {specimen_path}")


# =============================================================================
# MAIN INFERENCE PHASE
# =============================================================================

def phase_infer(cfg):
    """
    Full inference pipeline:

        1. Discover specimen folders.
        2. Load all fold/seed checkpoints.
        3. Load SAM3.
        4. Detect insects in photos and video frames.
        5. Crop detected insects.
        6. Classify every crop with every checkpoint.
        7. Aggregate fold/seed votes per frame.
        8. Aggregate frame predictions per specimen.
        9. Save CSV outputs.
    """

    print("\n" + "=" * 80)
    print("INFERENCE")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Configuration
    # -------------------------------------------------------------------------

    input_dir = Path(cfg.inference_input_dir)

    checkpoint_root = Path(
        cfg.inference_checkpoint_dir
        if cfg.inference_checkpoint_dir
        else cfg.train_output_dir
    )

    output_dir = Path(cfg.inference_output_dir)

    model_name = cfg.inference_model

    batch_size = max(
        1,
        int(getattr(cfg, "inference_batch_size", 32))
    )

    aggregation = getattr(
        cfg,
        "inference_specimen_aggregation",
        "weighted"
    )

    if aggregation not in {"majority", "weighted"}:
        raise ValueError(
            "inference_specimen_aggregation must be "
            "'majority' or 'weighted'."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nInput directory : {input_dir}")
    print(f"Checkpoint root : {checkpoint_root}")
    print(f"Output directory: {output_dir}")
    print(f"Model           : {model_name}")
    print(f"Device          : {device}")
    print(f"Aggregation     : {aggregation}")

    # -------------------------------------------------------------------------
    # Discover specimens
    # -------------------------------------------------------------------------

    specimens = discover_specimens(input_dir)

    if not specimens:
        raise RuntimeError(
            f"No supported photos or videos found in {input_dir}"
        )

    print(f"\nDiscovered specimens: {len(specimens)}")

    for name, files in specimens.items():
        print(f"  {name}: {len(files)} file(s)")

    # -------------------------------------------------------------------------
    # Load label map
    # -------------------------------------------------------------------------

    species2idx, idx2species = load_label_map(
        checkpoint_root
    )

    num_classes = len(species2idx)

    print(f"\nClasses ({num_classes}):")

    for idx in range(num_classes):
        print(f"  {idx}: {idx2species[idx]}")

    # -------------------------------------------------------------------------
    # Discover checkpoints
    # -------------------------------------------------------------------------

    checkpoints = discover_checkpoints(
        checkpoint_root,
        model_name
    )

    print(
        f"\nFound {len(checkpoints)} checkpoint(s) "
        f"for {model_name}:"
    )

    for checkpoint_path in checkpoints:
        print(f"  {checkpoint_path}")

    # -------------------------------------------------------------------------
    # Deterministic classification transforms
    # -------------------------------------------------------------------------

    cache_transform, normalize, _ = build_transforms(
        cfg.img_size
    )

    # -------------------------------------------------------------------------
    # Load SAM3
    # -------------------------------------------------------------------------

    print("\nLoading SAM3...")

    sam_processor, sam_model, sam_device = load_sam3(
        getattr(cfg, "hf_token", "")
    )

    sam_model.eval()

    # -------------------------------------------------------------------------
    # Results
    # -------------------------------------------------------------------------

    frame_rows = []
    specimen_rows = []

    # -------------------------------------------------------------------------
    # Process each specimen
    # -------------------------------------------------------------------------

    for specimen_name, files in specimens.items():

        candidates = collect_specimen_crops(
            specimen_name,
            files,
            cfg,
            sam_processor,
            sam_model,
            sam_device
        )

        if not candidates:

            print(
                f"\n  [!] No insects detected for {specimen_name}. "
                "Skipping classification."
            )

            specimen_rows.append({
                "Specimen": specimen_name,
                "Predicted_Species": None,
                "Confidence": None,
                "Num_Frames": 0,
                "Num_Checkpoints": len(checkpoints),
                "Aggregation": aggregation,
                "Status": "No detections"
            })

            continue

        # ---------------------------------------------------------------------
        # Classify crops with every checkpoint
        # ---------------------------------------------------------------------

        checkpoint_probabilities = []

        for checkpoint_idx, checkpoint_path in enumerate(
            checkpoints,
            start=1
        ):

            print(
                f"\n  [{checkpoint_idx}/{len(checkpoints)}] "
                f"Loading {checkpoint_path.parent.parent.name} "
                f"| {checkpoint_path.parent.name}"
            )

            model = load_classification_model(
                checkpoint_path,
                model_name,
                num_classes,
                cfg,
                device
            )

            probabilities = classify_crops_with_checkpoint(
                candidates,
                model,
                cache_transform,
                normalize,
                device,
                batch_size
            )

            checkpoint_probabilities.append(
                probabilities
            )

            # Release the current model before loading the next checkpoint.
            del model

            if device.type == "cuda":
                torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # Fold/seed voting: one decision per frame
        # ---------------------------------------------------------------------

        frame_predictions, frame_probabilities = (
            aggregate_checkpoint_votes(
                checkpoint_probabilities
            )
        )

        # ---------------------------------------------------------------------
        # Frame-level results
        # ---------------------------------------------------------------------

        for i, candidate in enumerate(candidates):

            predicted_idx = int(frame_predictions[i])
            predicted_species = idx2species[predicted_idx]

            confidence = float(
                frame_probabilities[i, predicted_idx]
            )

            row = {
                "Specimen": specimen_name,
                "Source_File": candidate["source_file"],
                "Source_Type": candidate["source_type"],
                "Frame_Index": candidate["frame_index"],
                "Detection_Score": candidate["detection_score"],
                "Predicted_Species": predicted_species,
                "Confidence": confidence,
                "Num_Checkpoints": len(checkpoints)
            }

            # Include the probability of every species.
            for class_idx in range(num_classes):
                species = idx2species[class_idx]

                row[f"Prob_{species}"] = float(
                    frame_probabilities[i, class_idx]
                )

            frame_rows.append(row)

        # ---------------------------------------------------------------------
        # Specimen-level aggregation
        # ---------------------------------------------------------------------

        specimen_prediction, specimen_probabilities = (
            aggregate_specimen(
                frame_predictions,
                frame_probabilities,
                method=aggregation
            )
        )

        predicted_species = idx2species[
            specimen_prediction
        ]

        confidence = float(
            specimen_probabilities[specimen_prediction]
        )

        specimen_row = {
            "Specimen": specimen_name,
            "Predicted_Species": predicted_species,
            "Confidence": confidence,
            "Num_Frames": len(candidates),
            "Num_Checkpoints": len(checkpoints),
            "Aggregation": aggregation,
            "Status": "Success"
        }

        for class_idx in range(num_classes):

            species = idx2species[class_idx]

            specimen_row[f"Prob_{species}"] = float(
                specimen_probabilities[class_idx]
            )

        specimen_rows.append(specimen_row)

        print("\n  SPECIMEN RESULT")
        print(f"  Predicted species: {predicted_species}")
        print(f"  Confidence       : {confidence:.4f}")
        print(f"  Frames classified: {len(candidates)}")

    # -------------------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------------------

    save_inference_outputs(
        output_dir,
        frame_rows,
        specimen_rows
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("INFERENCE COMPLETE")
    print("=" * 80)

    print(f"Specimens processed : {len(specimens)}")
    print(f"Frames classified   : {len(frame_rows)}")
    print(f"Checkpoints used    : {len(checkpoints)}")
    print(f"Output directory    : {output_dir}")

    if specimen_rows:

        print("\nSPECIMEN PREDICTIONS")

        for row in specimen_rows:

            print(
                f"  {row['Specimen']:<30} "
                f"{str(row['Predicted_Species']):<25} "
                f"{row['Confidence'] if row['Confidence'] is not None else 'N/A'}"
            )

    return specimen_rows

