"""Fast recursive image discovery, subset selection, and local cache preparation."""

from __future__ import annotations

import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np
from tqdm.auto import tqdm


VALID_IMAGE_EXT: Set[str] = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}


def _scan_dir(directory: Path, valid_ext: Set[str]) -> Tuple[List[Path], List[Path]]:
    found: List[Path] = []
    subdirs: List[Path] = []
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file() and Path(entry.name).suffix.lower() in valid_ext:
                found.append(Path(entry.path))
            elif entry.is_dir():
                subdirs.append(Path(entry.path))
    return found, subdirs


def fast_rglob_images(
    root_dir: Path,
    valid_ext: Set[str] = VALID_IMAGE_EXT,
    recursive: bool = True,
    workers: int = 16,
) -> List[Path]:
    """Multithreaded directory scanner identical to the reference Colab notebook."""
    all_files: List[Path] = []
    dirs_to_scan = [root_dir]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while dirs_to_scan:
            results = list(ex.map(lambda d: _scan_dir(d, valid_ext), dirs_to_scan))
            dirs_to_scan = []
            for files, subdirs in results:
                all_files.extend(files)
                if recursive:
                    dirs_to_scan.extend(subdirs)
    return sorted(all_files)


def _process_single_image(args: Tuple[Path, Path, bool]) -> Path:
    src_path, dst_path, normalize_16bit = args
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path
    if normalize_16bit and src_path.suffix.lower() in {".tif", ".tiff"}:
        img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
        if img is not None and img.dtype == np.uint16:
            p2, p98 = np.percentile(img, (2, 98))
            img_norm = np.clip((img - p2) / (p98 - p2 + 1e-6) * 255.0, 0, 255).astype(
                np.uint8
            )
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            cv2.imwrite(str(dst_path), clahe.apply(img_norm))
            return dst_path
    shutil.copy2(src_path, dst_path)
    return dst_path


def select_source_files(
    src_dir: Path,
    recursive: bool = True,
    subdirs: Optional[Iterable[str]] = None,
    max_images: Optional[int] = None,
    sample_seed: int = 42,
    io_workers: int = 16,
) -> List[Path]:
    """Discover images and optionally filter by subfolder names or max_images."""
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")

    if subdirs:
        files: List[Path] = []
        for sub in subdirs:
            sub_path = src_dir / sub
            if not sub_path.exists():
                raise FileNotFoundError(f"Requested subfolder not found: {sub_path}")
            files.extend(
                fast_rglob_images(
                    sub_path, VALID_IMAGE_EXT, recursive=recursive, workers=io_workers
                )
            )
        files = sorted(set(files))
    else:
        files = fast_rglob_images(
            src_dir, VALID_IMAGE_EXT, recursive=recursive, workers=io_workers
        )

    if not files:
        raise FileNotFoundError(f"No images found in {src_dir}")

    if max_images is not None and max_images > 0 and len(files) > max_images:
        # Deterministic contiguous/strided or seeded selection: contiguous slice keeps spatial overlap!
        # Let's take a contiguous slice starting from a seeded offset or from index 0 so drone flight strips overlap.
        # Even better: take the first `max_images` sorted by filename (consecutive drone shots have strong overlap).
        _ = sample_seed  # reserved for future sampling strategies
        files = files[:max_images]

    return files


def prepare_images_cache(
    src_dir: Path,
    dst_dir: Path,
    normalize_16bit: bool = False,
    recursive: bool = True,
    subdirs: Optional[Iterable[str]] = None,
    max_images: Optional[int] = None,
    sample_seed: int = 42,
    io_workers: int = 16,
    cpu_workers: int = 8,
    force: bool = False,
) -> List[Path]:
    """Copy (and optionally 8-bit normalize) selected images into dst_dir once."""
    if force and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = select_source_files(
        src_dir=src_dir,
        recursive=recursive,
        subdirs=subdirs,
        max_images=max_images,
        sample_seed=sample_seed,
        io_workers=io_workers,
    )

    tasks: List[Tuple[Path, Path, bool]] = []
    used_names: Set[str] = set()
    expected_paths: List[Path] = []
    for p in files:
        rel_parts = p.relative_to(src_dir).parts
        target_name = "_".join(rel_parts) if len(rel_parts) > 1 else p.name
        if target_name in used_names:
            target_name = f"{len(used_names)}_{target_name}"
        used_names.add(target_name)
        dst_path = dst_dir / target_name
        expected_paths.append(dst_path)
        if force or not dst_path.exists():
            tasks.append((p, dst_path, normalize_16bit))

    # Remove stale cached images if max_images or subset changed
    expected_set = {p.name for p in expected_paths}
    for existing in dst_dir.iterdir():
        if existing.is_file() and existing.name not in expected_set:
            existing.unlink()

    if tasks:
        executor_cls = ProcessPoolExecutor if normalize_16bit else ThreadPoolExecutor
        workers = cpu_workers if normalize_16bit else io_workers
        with executor_cls(max_workers=workers) as ex:
            list(
                tqdm(
                    ex.map(_process_single_image, tasks),
                    total=len(tasks),
                    desc=f"Caching images ({workers} workers)",
                    unit="img",
                )
            )

    return sorted(expected_paths)
