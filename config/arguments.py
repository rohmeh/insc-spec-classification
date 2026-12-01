import argparse
import os

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Bee CV pipeline: data prep + cross-validation training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--phase",
        choices=["prep", "train", "all", "infer"],
        default="all",
        help="Which phase(s) to run"
    )

    # ── Shared ────────────────────────────────────────────────────────────────
    p.add_argument("--output-dir",    default="CV-Dataset",
                   help="Pool image output dir (prep) / pool metadata source (train)")
    p.add_argument("--cv-folds",      type=int, default=5)
    p.add_argument("--inner-val-folds", type=int, default=5,
               help="n_splits for inner val split (higher = smaller val set)")
    p.add_argument("--random-state",  type=int, default=42)
    p.add_argument("--num-runs",      type=int, default=5,
               help="Repeat the whole train phase this many times, each with a "
                    "different specimen→fold seed (random_state + run_idx). "
                    "num-runs=1 reproduces the old single-run behavior exactly "
                    "(uses the Fold column already in pool_metadata.csv).")
    p.add_argument("--run-selection-metric",
               choices=["spec_f1", "spec_acc", "img_f1", "img_acc"],
               default="spec_f1",
               help="Metric (averaged across all requested models) used to pick "
                    "which run's checkpoints are kept; other runs' checkpoints "
                    "are deleted after training (metrics/reports are kept for all runs).")

    p.add_argument("--eval-strategy",
               choices=["mixed", "s1_only", "s2_only"],
               default="mixed",
               help="Which pool(s) supply train/test images per fold: "
                    "'mixed' = current behavior (train on S1/Train-Pool folds "
                    "≠ f, test on S2/Test-Pool fold = f); 's1_only' = both "
                    "train and test come from S1/Train-Pool, split by fold; "
                    "'s2_only' = both train and test come from S2/Test-Pool, "
                    "split by fold.")

    # ── Prep ──────────────────────────────────────────────────────────────────
    p.add_argument("--input-dir",     default="Extracted-Dataset")
    p.add_argument("--metadata-path", default="Extracted-Dataset/filtered_metadata.xlsx")
    p.add_argument(
        "--hf-token",
        default=os.getenv("HF_TOKEN"),
        help="Hugging Face access token"
    )
    p.add_argument("--limit",         type=int,   default=5,
                   help="Max images per specimen in S1 (= K for clustering/sampling)")
    p.add_argument("--selection-method",
                   choices=["kmeans", "tsne_kmeans", "random", "weighted_random", "fps"],
                   default="fps",
                   help="S1 diversity-selection strategy: 'kmeans' = SAM3 "
                        "embedding clustering (default), 'tsne_kmeans' = SAM3 "
                        "embeddings reduced to 2D via t-SNE, then K-Means on the "
                        "2D projection, 'random' = naive uniform random baseline, "
                        "'weighted_random' = random weighted by SAM3 confidence score, "
                        "'fps' = farthest point sampling on SAM3 embeddings "
                        "(greedy max-min-distance coverage)")
    p.add_argument("--frame-interval",type=int,   default=5,
                   help="S1 video: process every N-th frame")
    p.add_argument("--sam-text-prompt", default="insect",
                   help="Text prompt SAM3 uses to detect the target insect "
                        "(e.g. 'bee', 'hoverfly', 'fly', 'insect')")
    p.add_argument("--sam-confidence",    type=float, default=0.80,
                   help="SAM3 confidence threshold for video frames")
    p.add_argument("--photo-confidence",  type=float, default=0.50,
                   help="SAM3 confidence threshold for photos")
    p.add_argument("--relaxed-confidence",type=float, default=0.70,
                   help="Fallback SAM3 threshold when no frames pass normally")
    p.add_argument("--border-margin", type=int,   default=1)
    p.add_argument("--padding-factor",type=float, default=0.02)
    p.add_argument("--aug-floor",     type=int,   default=0,
                   help="Specimens with ≤ this many images are augmented")
    p.add_argument("--aug-target-mult",type=int,  default=3,
                   help="Augmented target = min(aug_target_mult × N, aug_cap)")
    p.add_argument("--aug-cap",       type=int,   default=5,
                   help="Hard cap on augmented target count")

    # ── Train ─────────────────────────────────────────────────────────────────
    p.add_argument("--train-output-dir", default="CV-Train-Outputs")
    p.add_argument("--models", nargs="+",
                   default=["ResNet-101","ConvNeXt-Tiny","EfficientNetV2-S",
                            "Swin-Tiny"],
                   choices=["ResNet-101","ConvNeXt-Tiny","EfficientNetV2-S",
                            "Swin-Tiny","DINOv2-LoRA"])
    p.add_argument("--val-source", choices=["train_pool", "test_pool"], default="test_pool",
               help="Where validation-specimen images come from: 'train_pool' = old "
                    "behavior, S1 crops (capped/clustered/possibly augmented); "
                    "'test_pool' = S2-style crops already built for that specimen at "
                    "its own native fold (no regeneration needed).")
    p.add_argument("--exclude-species", nargs="*", default=[])
    p.add_argument("--weighted-loss",   action="store_true")
    p.add_argument("--loss-type", choices=["weighted_ce", "focal"], default="focal",
                   help="Loss function: standard weighted CE, or focal loss with class-weight alpha")
    p.add_argument("--focal-gamma", type=float, default=1.5,
                   help="Gamma for focal loss (only used if --loss-type focal)")
    p.add_argument("--selection-level", choices=["specimen", "image", "combined"], default="combined",
                   help="Metric level for early stopping / checkpoint selection. "
                        "'combined' = spec-weight*EMA(spec_f1) + (1-spec-weight)*EMA(img_f1), "
                        "recommended given small specimen count (noisy spec-level F1 alone).")
    p.add_argument("--spec-weight", type=float, default=0.4,
                   help="Weight on specimen-level F1 when --selection-level combined "
                        "(rest goes to image-level F1)")
    p.add_argument("--metric-ema-alpha", type=float, default=0.6,
                   help="EMA smoothing for the selection metric: "
                        "smoothed = alpha*current + (1-alpha)*prev_smoothed. "
                        "Lower = smoother/less reactive to single-epoch noise.")
    p.add_argument("--warmup-epochs", type=int, default=5,
                   help="Epochs before early-stopping patience starts counting. "
                        "Best checkpoint can still be saved during warmup, but a "
                        "warmup-epoch spike cannot trigger an early stop.")
    p.add_argument("--min-delta", type=float, default=0.000,
                   help="Minimum improvement in the (smoothed) selection metric "
                        "required to reset patience / update best checkpoint.")
    p.add_argument("--specimen-agg", choices=["majority", "weighted"], default="weighted",
                   help="Specimen-level aggregation used for early stopping / checkpoint "
                        "selection AND as the 'primary' test metric. 'majority' = simple "
                        "majority vote of each image's hard prediction; 'weighted' = sum "
                        "per-image confidence (softmax probs) across the specimen, then argmax")
    p.add_argument("--topk-specimen-k", type=int, default=15,
                   help="K for the top-K-confidence specimen vote reported after training "
                        "(actual K used = min(images_for_that_specimen, this value)). "
                        "Does not affect checkpoint selection, only the post-hoc report.")
    p.add_argument("--batch-size",      type=int,   default=128)
    p.add_argument("--img-size",        type=int,   default=308)
    p.add_argument("--num-epochs",      type=int,   default=250)
    p.add_argument("--patience",        type=int,   default=25)
    p.add_argument("--num-workers",     type=int,   default=0)
    p.add_argument("--weight-decay",    type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--head-dropout",    type=float, default=0.2)
    p.add_argument("--top-k-confusions",type=int,   default=20)

    # ── Smoke test ──────────────────────────────────────────────
    p.add_argument("--smoke-test", action="store_true",
               help="Run a tiny end-to-end pipeline test")
    p.add_argument("--smoke-specimens-per-species", type=int, default=4)
    p.add_argument("--smoke-max-candidates", type=int, default=1)
    p.add_argument("--smoke-max-video-frames", type=int, default=2)

    # ── Inference ────────────────────────────────────────────────────────────
    p.add_argument(
        "--inference-input-dir",
        default="Inference-Input",
        help="Root directory containing specimen folders for inference"
    )

    p.add_argument(
        "--inference-model",
        choices=[
            "ResNet-101",
            "ConvNeXt-Tiny",
            "EfficientNetV2-S",
            "Swin-Tiny",
        ],
        default="ConvNeXt-Tiny",
        help="Architecture to use for inference"
    )

    p.add_argument(
        "--inference-checkpoint-dir",
        default=None,
        help="Training output directory containing checkpoints and label_map.json. "
             "Defaults to --train-output-dir"
    )

    p.add_argument(
        "--inference-output-dir",
        default="CV-Inference-Outputs",
        help="Directory where inference predictions and summaries are saved"
    )

    p.add_argument(
        "--inference-frame-interval",
        type=int,
        default=5,
        help="Extract one video frame every N frames"
    )

    p.add_argument(
        "--inference-batch-size",
        type=int,
        default=32,
        help="Batch size used during inference"
    )

    p.add_argument(
        "--inference-specimen-aggregation",
        type=str,
        choices=["majority", "weighted"],
        default="majority",
        help="Specimen-level aggregation: majority vote or mean probability."
    )
    

    return p.parse_args(argv)