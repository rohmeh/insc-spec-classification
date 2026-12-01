#!/usr/bin/env python3

import os
from getpass import getpass
from pathlib import Path

import warnings
import torch
import torch.multiprocessing as mp

from config.arguments import parse_args
from data_preparation.prep import phase_prep
from training.phase_train import phase_train

from training.inference import phase_infer


try:
    mp.set_sharing_strategy("file_system")
except Exception:
    pass

warnings.filterwarnings("ignore")

BATCH_SIZE = 8        # detection batch size — tune per GPU memory
EMBED_BATCH_SIZE = 32  # embedding batch size — tune per GPU memory


def configure_huggingface():

    token = os.getenv("HF_TOKEN")

    if token:
        print("Hugging Face token found in environment.")
        return token

    print("\nHugging Face authentication required.")
    print("Please enter your Hugging Face access token.")

    token = getpass("HF Token: ").strip()

    if not token:
        raise RuntimeError("No Hugging Face token provided.")

    # Save permanently for the current Windows user
    import subprocess

    subprocess.run(
        ["setx", "HF_TOKEN", token],
        check=True,
        capture_output=True,
        text=True
    )

    # Make it available immediately in this Python process
    os.environ["HF_TOKEN"] = token

    print("Hugging Face token configured successfully.")

    return token

def main():

    cfg = parse_args()

    # Configure Hugging Face authentication
    hf_token = configure_huggingface()

    if cfg.phase in ("prep", "all"):
        phase_prep(cfg)

    if cfg.phase in ("train", "all"):
        phase_train(cfg)

    if cfg.phase == "infer":
        phase_infer(cfg)


if __name__ == "__main__":
    main()