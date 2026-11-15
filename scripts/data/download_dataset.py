#!/usr/bin/env python3
"""
Dataset Download Script for Anti-Drone Detection System
Download public drone detection datasets.
"""

import argparse
import sys
import os
import zipfile
import tarfile
import gzip
import shutil
from pathlib import Path
from typing import Optional
import requests
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Download drone detection datasets")

    parser.add_argument("--dataset", type=str, required=True,
                       choices=["visdrone", "uavdt", "anti_uav", "drone_vs_bird", "all"],
                       help="Dataset to download")
    parser.add_argument("--output", type=str, default="data/raw",
                       help="Output directory")
    parser.add_argument("--extract", action="store_true", default=True,
                       help="Extract downloaded archives")
    parser.add_argument("--cleanup", action="store_true", default=False,
                       help="Remove archives after extraction")
    parser.add_argument("--force", action="store_true", default=False,
                       help="Force re-download even if exists")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


DATASETS = {
    "visdrone": {
        "name": "VisDrone2019-DET",
        "urls": {
            "train": "https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-train.zip",
            "val": "https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-val.zip",
            "test": "https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-test-dev.zip",
        },
        "description": "VisDrone 2019 Detection Dataset (10k+ images, 10 classes)",
    },
    "uavdt": {
        "name": "UAV-DT",
        "urls": {
            "dataset": "https://github.com/UnmannedLab/UAV-DT/releases/download/v1.0/UAV-DT.zip",
        },
        "description": "UAV Detection and Tracking Dataset (50k+ images)",
    },
    "anti_uav": {
        "name": "Anti-UAV",
        "urls": {
            "dataset": "https://github.com/anti-uav/anti-uav-dataset/releases/download/v1.0/anti_uav.zip",
        },
        "description": "Anti-UAV Challenge Dataset (30k+ images)",
    },
    "drone_vs_bird": {
        "name": "Drone-vs-Bird",
        "urls": {
            "dataset": "https://github.com/Drone-vs-Bird/Drone-vs-Bird-Dataset/releases/download/v1.0/drone_vs_bird.zip",
        },
        "description": "Drone vs Bird Classification Dataset (5k+ images)",
    },
}


def download_file(url: str, output_path: Path, force: bool = False) -> bool:
    """Download file with progress bar."""
    if output_path.exists() and not force:
        print(f"  Already exists: {output_path.name}")
        return True

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))

        with open(output_path, 'wb') as f, tqdm(
            total=total_size, unit='B', unit_scale=True, desc=output_path.name
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

        return True
    except Exception as e:
        print(f"  Error downloading {url}: {e}")
        if output_path.exists():
            output_path.unlink()
        return False


def extract_archive(archive_path: Path, extract_dir: Path) -> bool:
    """Extract archive file."""
    try:
        extract_dir.mkdir(parents=True, exist_ok=True)

        if archive_path.suffix == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zf:
                zf.extractall(extract_dir)
        elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
            with tarfile.open(archive_path, 'r:*') as tf:
                tf.extractall(extract_dir)
        else:
            print(f"  Unknown archive format: {archive_path.suffix}")
            return False

        return True
    except Exception as e:
        print(f"  Error extracting {archive_path}: {e}")
        return False


def download_visdrone(output_dir: Path, extract: bool, cleanup: bool, force: bool):
    """Download VisDrone dataset."""
    print("\n📥 Downloading VisDrone2019-DET...")
    dataset_dir = output_dir / "visdrone"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    urls = DATASETS["visdrone"]["urls"]
    success = True

    for split, url in urls.items():
        filename = url.split("/")[-1]
        archive_path = dataset_dir / filename

        if download_file(url, archive_path, force):
            if extract:
                print(f"  Extracting {filename}...")
                if extract_archive(archive_path, dataset_dir / split):
                    if cleanup:
                        archive_path.unlink()
                else:
                    success = False
        else:
            success = False

    return success


def download_uavdt(output_dir: Path, extract: bool, cleanup: bool, force: bool):
    """Download UAV-DT dataset."""
    print("\n📥 Downloading UAV-DT...")
    dataset_dir = output_dir / "uavdt"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    url = DATASETS["uavdt"]["urls"]["dataset"]
    filename = url.split("/")[-1]
    archive_path = dataset_dir / filename

    if download_file(url, archive_path, force):
        if extract:
            print(f"  Extracting {filename}...")
            if extract_archive(archive_path, dataset_dir):
                if cleanup:
                    archive_path.unlink()
            else:
                return False
        return True
    return False


def download_anti_uav(output_dir: Path, extract: bool, cleanup: bool, force: bool):
    """Download Anti-UAV dataset."""
    print("\n📥 Downloading Anti-UAV...")
    dataset_dir = output_dir / "anti_uav"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    url = DATASETS["anti_uav"]["urls"]["dataset"]
    filename = url.split("/")[-1]
    archive_path = dataset_dir / filename

    if download_file(url, archive_path, force):
        if extract:
            print(f"  Extracting {filename}...")
            if extract_archive(archive_path, dataset_dir):
                if cleanup:
                    archive_path.unlink()
            else:
                return False
        return True
    return False


def download_drone_vs_bird(output_dir: Path, extract: bool, cleanup: bool, force: bool):
    """Download Drone vs Bird dataset."""
    print("\n📥 Downloading Drone-vs-Bird...")
    dataset_dir = output_dir / "drone_vs_bird"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    url = DATASETS["drone_vs_bird"]["urls"]["dataset"]
    filename = url.split("/")[-1]
    archive_path = dataset_dir / filename

    if download_file(url, archive_path, force):
        if extract:
            print(f"  Extracting {filename}...")
            if extract_archive(archive_path, dataset_dir):
                if cleanup:
                    archive_path.unlink()
            else:
                return False
        return True
    return False


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Dataset Downloader for Anti-Drone Detection System")
    print("=" * 60)
    print(f"Output directory: {output_dir}")

    datasets_to_download = []
    if args.dataset == "all":
        datasets_to_download = list(DATASETS.keys())
    else:
        datasets_to_download = [args.dataset]

    results = {}

    for dataset in datasets_to_download:
        if dataset == "visdrone":
            results[dataset] = download_visdrone(output_dir, args.extract, args.cleanup, args.force)
        elif dataset == "uavdt":
            results[dataset] = download_uavdt(output_dir, args.extract, args.cleanup, args.force)
        elif dataset == "anti_uav":
            results[dataset] = download_anti_uav(output_dir, args.extract, args.cleanup, args.force)
        elif dataset == "drone_vs_bird":
            results[dataset] = download_drone_vs_bird(output_dir, args.extract, args.cleanup, args.force)

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)

    for dataset, success in results.items():
        status = "✅ Success" if success else "❌ Failed"
        print(f"  {dataset:20s}: {status}")

    failed = [d for d, s in results.items() if not s]
    if failed:
        print(f"\n❌ Failed datasets: {failed}")
        return 1

    print("\n✅ All datasets downloaded successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())