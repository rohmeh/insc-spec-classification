import os
import torch

# ─── SAM3 helpers ─────────────────────────────────────────────────────────────

def load_sam3(hf_token=""):
    """Download/load SAM3 processor + model. Returns (processor, model, device)."""
    token = hf_token or os.environ.get("HF_TOKEN", "")
    if token:
        os.environ["HF_TOKEN"] = token

    from transformers import Sam3Processor, Sam3Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device : {device}")
    print("  Loading SAM3 …")
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model     = Sam3Model.from_pretrained("facebook/sam3").to(device)
    model.eval()
    print("  SAM3 ready.\n")
    return processor, model, device


def run_sam3_detect(pil_image, processor, model, device, confidence_threshold, text_prompt="bee"):
    """
    Run SAM3 with a configurable text prompt (default 'bee').
    Returns (best_box, best_score) or (None, None).
    best_box = [xmin, ymin, xmax, ymax]
    """
    inputs = processor(
        images=pil_image, text=text_prompt, return_tensors="pt"
    ).to(device)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        outputs = model(**inputs)
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=confidence_threshold,
        mask_threshold=0.5,
        target_sizes=[pil_image.size[::-1]],
    )[0]

    if "boxes" not in results or len(results["boxes"]) == 0:
        return None, None

    boxes  = results["boxes"]
    scores = results["scores"]
    mask   = scores >= confidence_threshold
    if mask.sum() == 0:
        return None, None

    filtered_scores = scores[mask]
    filtered_boxes  = boxes[mask]
    best_idx        = filtered_scores.argmax().item()
    return filtered_boxes[best_idx].tolist(), filtered_scores[best_idx].item()


def extract_sam3_embedding(pil_image, processor, model, device, text_prompt="bee"):
    """Extract a 1-D SAM3 image-encoder embedding (globally pooled)."""
    inputs = processor(
        images=pil_image, text=text_prompt, return_tensors="pt"
    ).to(device)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        raw = model.vision_encoder(inputs["pixel_values"]).last_hidden_state
    if raw.ndim == 3:
        emb = torch.mean(raw, dim=1).squeeze(0)
    elif raw.ndim == 4:
        emb = torch.mean(raw, dim=[2, 3]).squeeze(0)
    else:
        emb = raw.flatten()
    return emb.cpu().numpy()

def run_sam3_detect_batch(pil_images, processor, model, device, confidence_threshold, text_prompt="bee"):
    inputs = processor(images=pil_images, text=[text_prompt] * len(pil_images),
                        return_tensors="pt").to(device)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        outputs = model(**inputs)
    results = processor.post_process_instance_segmentation(
        outputs, threshold=confidence_threshold, mask_threshold=0.5,
        target_sizes=[im.size[::-1] for im in pil_images],
    )
    out = []
    for r in results:
        if "boxes" not in r or len(r["boxes"]) == 0:
            out.append((None, None)); continue
        mask = r["scores"] >= confidence_threshold
        if mask.sum() == 0:
            out.append((None, None)); continue
        fs, fb = r["scores"][mask], r["boxes"][mask]
        i = fs.argmax().item()
        out.append((fb[i].tolist(), fs[i].item()))
    return out


def extract_sam3_embedding_batch(pil_images, processor, model, device, text_prompt="bee"):
    inputs = processor(images=pil_images, text=[text_prompt] * len(pil_images),
                        return_tensors="pt").to(device)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        raw = model.vision_encoder(inputs["pixel_values"]).last_hidden_state
    if raw.ndim == 3:
        emb = raw.mean(dim=1)
    elif raw.ndim == 4:
        emb = raw.mean(dim=[2, 3])
    else:
        emb = raw.flatten(1)
    return emb.cpu().numpy()