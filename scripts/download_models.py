#!/usr/bin/env python3
"""
Download HoloCine model checkpoints from HuggingFace.

Downloads:
- Wan 2.2 T5 text encoder (~40GB)
- Wan 2.2 VAE (~500MB)
- HoloCine DiT full attention models (~56GB)
- HoloCine DiT sparse attention models (~56GB, if available)

This script is run during `cog build` to bake models into the container.
Total download size: ~96GB (full) or ~152GB (full + sparse)
"""

import os
import sys
from huggingface_hub import hf_hub_download

# Base directory for checkpoints
CHECKPOINT_DIR = "/src/checkpoints"


def download_wan_models():
    """Download Wan 2.2 T5 text encoder and VAE from HuggingFace."""
    print("=" * 60)
    print("Downloading Wan 2.2-T2V-A14B models...")
    print("=" * 60)

    dest_dir = f"{CHECKPOINT_DIR}/Wan2.2-T2V-A14B"
    os.makedirs(dest_dir, exist_ok=True)

    # T5 Text Encoder (~40GB)
    print("\n[1/2] Downloading T5 text encoder (models_t5_umt5-xxl-enc-bf16.pth)...")
    print("      This is ~40GB and may take a while...")
    hf_hub_download(
        repo_id="Wan-AI/Wan2.2-T2V-A14B",
        filename="models_t5_umt5-xxl-enc-bf16.pth",
        local_dir=dest_dir,
        local_dir_use_symlinks=False,
    )
    print("      T5 text encoder downloaded!")

    # VAE (~500MB)
    print("\n[2/2] Downloading VAE (Wan2.1_VAE.pth)...")
    hf_hub_download(
        repo_id="Wan-AI/Wan2.2-T2V-A14B",
        filename="Wan2.1_VAE.pth",
        local_dir=dest_dir,
        local_dir_use_symlinks=False,
    )
    print("      VAE downloaded!")

    print("\nWan 2.2 models complete!")


def download_holocine_full_models():
    """Download HoloCine DiT full attention checkpoints."""
    print("\n" + "=" * 60)
    print("Downloading HoloCine DiT full attention models...")
    print("=" * 60)

    full_dir = f"{CHECKPOINT_DIR}/HoloCine_dit/full"
    os.makedirs(full_dir, exist_ok=True)

    files = [
        ("full/full_high_noise.safetensors", "~28GB"),
        ("full/full_low_noise.safetensors", "~28GB"),
    ]

    for i, (filename, size) in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Downloading {filename} ({size})...")
        hf_hub_download(
            repo_id="hlwang06/HoloCine",
            filename=filename,
            local_dir=f"{CHECKPOINT_DIR}/HoloCine_dit",
            local_dir_use_symlinks=False,
        )
        print(f"      {filename} downloaded!")

    print("\nHoloCine full attention models complete!")


def download_holocine_sparse_models():
    """Download HoloCine DiT sparse attention checkpoints (optional)."""
    print("\n" + "=" * 60)
    print("Downloading HoloCine DiT sparse attention models (optional)...")
    print("=" * 60)

    sparse_dir = f"{CHECKPOINT_DIR}/HoloCine_dit/sparse"
    os.makedirs(sparse_dir, exist_ok=True)

    files = [
        ("sparse/sparse_high_noise.safetensors", "~28GB"),
        ("sparse/sparse_low_noise.safetensors", "~28GB"),
    ]

    try:
        for i, (filename, size) in enumerate(files, 1):
            print(f"\n[{i}/{len(files)}] Downloading {filename} ({size})...")
            hf_hub_download(
                repo_id="hlwang06/HoloCine",
                filename=filename,
                local_dir=f"{CHECKPOINT_DIR}/HoloCine_dit",
                local_dir_use_symlinks=False,
            )
            print(f"      {filename} downloaded!")

        print("\nHoloCine sparse attention models complete!")
        return True
    except Exception as e:
        print(f"\nWARNING: Sparse models not available: {e}")
        print("Sparse attention mode will be disabled in the container.")
        return False


def verify_downloads():
    """Verify all required files exist and report sizes."""
    print("\n" + "=" * 60)
    print("Verifying downloads...")
    print("=" * 60)

    required_files = [
        (f"{CHECKPOINT_DIR}/Wan2.2-T2V-A14B/models_t5_umt5-xxl-enc-bf16.pth", "T5 Text Encoder"),
        (f"{CHECKPOINT_DIR}/Wan2.2-T2V-A14B/Wan2.1_VAE.pth", "VAE"),
        (f"{CHECKPOINT_DIR}/HoloCine_dit/full/full_high_noise.safetensors", "DiT High Noise (full)"),
        (f"{CHECKPOINT_DIR}/HoloCine_dit/full/full_low_noise.safetensors", "DiT Low Noise (full)"),
    ]

    optional_files = [
        (f"{CHECKPOINT_DIR}/HoloCine_dit/sparse/sparse_high_noise.safetensors", "DiT High Noise (sparse)"),
        (f"{CHECKPOINT_DIR}/HoloCine_dit/sparse/sparse_low_noise.safetensors", "DiT Low Noise (sparse)"),
    ]

    total_size = 0
    all_required_present = True

    print("\nRequired files:")
    for filepath, name in required_files:
        if os.path.exists(filepath):
            size_gb = os.path.getsize(filepath) / (1024**3)
            total_size += size_gb
            print(f"  ✓ {name}: {size_gb:.2f} GB")
        else:
            print(f"  ✗ MISSING: {name}")
            all_required_present = False

    print("\nOptional files:")
    for filepath, name in optional_files:
        if os.path.exists(filepath):
            size_gb = os.path.getsize(filepath) / (1024**3)
            total_size += size_gb
            print(f"  ✓ {name}: {size_gb:.2f} GB")
        else:
            print(f"  - Not available: {name}")

    print(f"\nTotal model size: {total_size:.2f} GB")

    if not all_required_present:
        print("\nERROR: Some required model files are missing!")
        sys.exit(1)

    print("\nAll required models verified!")


if __name__ == "__main__":
    print("HoloCine Model Downloader")
    print("=" * 60)
    print(f"Download directory: {CHECKPOINT_DIR}")
    print("=" * 60)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Download all models
    download_wan_models()
    download_holocine_full_models()
    download_holocine_sparse_models()  # Optional, won't fail if not available

    # Verify
    verify_downloads()

    print("\n" + "=" * 60)
    print("Model download complete!")
    print("=" * 60)
