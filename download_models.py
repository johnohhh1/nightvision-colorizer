#!/usr/bin/env python
"""
Download pretrained model weights for Night Vision Colorizer.

DDColor:   Downloaded automatically from HuggingFace on first run.
PearlGAN:  Downloaded from Google Drive (FLIR pretrained, ~212MB).

Usage:
    python download_models.py
"""

import os
import sys
import zipfile
import subprocess


def download_pearlgan():
    checkpoint_dir = os.path.join("PearlGAN", "checkpoints", "FLIR_NTIR2DC")
    marker_file = os.path.join(checkpoint_dir, "80_net_G0.pth")

    if os.path.exists(marker_file):
        print("[✓] PearlGAN FLIR weights already present.")
        return

    print("[*] Downloading PearlGAN FLIR weights (~212MB)...")
    os.makedirs(checkpoint_dir, exist_ok=True)

    zip_path = os.path.join(checkpoint_dir, "pearlgan_flir.zip")

    # Try gdown first
    try:
        import gdown
        gdown.download(
            "https://drive.google.com/uc?id=19L1OPaLaAFcRoO6g6Hxws5Z9wVtX1A_h",
            zip_path, quiet=False
        )
    except ImportError:
        print("[!] gdown not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
        import gdown
        gdown.download(
            "https://drive.google.com/uc?id=19L1OPaLaAFcRoO6g6Hxws5Z9wVtX1A_h",
            zip_path, quiet=False
        )

    print("[*] Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(checkpoint_dir)
    os.remove(zip_path)
    print("[✓] PearlGAN weights ready!")


def download_ddcolor():
    print("[*] Pre-downloading DDColor ModelScope weights from HuggingFace...")
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download("piddnad/ddcolor_modelscope", "config.json")
        hf_hub_download("piddnad/ddcolor_modelscope", "pytorch_model.bin")
        print("[✓] DDColor ModelScope weights cached!")
    except Exception as e:
        print(f"[!] DDColor download failed (will retry on first run): {e}")


if __name__ == "__main__":
    print("=" * 50)
    print("Night Vision Colorizer — Model Downloader")
    print("=" * 50)
    download_pearlgan()
    print()
    download_ddcolor()
    print()
    print("Done! You can now run: python colorize_ui.py")
