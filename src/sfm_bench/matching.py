"""Cross-platform feature extraction and matching runner built on imcui.hloc."""

from __future__ import annotations

import gc
import time
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from tqdm.auto import tqdm

from .matchers import MatcherSpec, deep_merge


@dataclass
class MatchingResult:
    """Outputs and runtime stats of running a single matcher across all pairs."""

    features_path: Path
    matches_path: Path
    t_extract_s: float
    t_match_s: float
    peak_vram_mb: float
    mean_matches_per_pair: float
    median_matches_per_pair: float


def _reset_vram_stats() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _read_peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    return 0.0


@torch.no_grad()
def _extract_sparse_features(
    conf: Dict[str, Any],
    image_dir: Path,
    image_list: Sequence[str],
    feature_path: Path,
    as_half: bool = True,
    num_workers: int = 0,
    overwrite: bool = False,
) -> Path:
    from imcui.hloc import extractors
    from imcui.hloc.extract_features import ImageDataset
    from imcui.hloc.utils.base_model import dynamic_load
    from imcui.hloc.utils.io import list_h5_names

    feature_path.parent.mkdir(exist_ok=True, parents=True)
    dataset = ImageDataset(image_dir, conf["preprocessing"], list(image_list))
    skip_names = set(
        list_h5_names(feature_path) if feature_path.exists() and not overwrite else ()
    )
    dataset.names = [n for n in dataset.names if n not in skip_names]
    if len(dataset.names) == 0:
        return feature_path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cls = dynamic_load(extractors, conf["model"]["name"])
    model = model_cls(deepcopy(conf["model"])).eval().to(device)

    loader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    try:
        for idx, data in enumerate(
            tqdm(loader, desc=f"Extracting [{conf['model']['name']}]", unit="img")
        ):
            name = dataset.names[idx]
            pred_raw = model({"image": data["image"].to(device, non_blocking=True)})
            pred = {k: v[0].cpu().numpy() for k, v in pred_raw.items()}

            original_size = data["original_size"][0].numpy()
            pred["image_size"] = original_size
            uncertainty = 1.0
            if "keypoints" in pred:
                size = np.array(data["image"].shape[-2:][::-1])
                scales = (original_size / size).astype(np.float32)
                pred["keypoints"] = (pred["keypoints"] + 0.5) * scales[None] - 0.5
                if "scales" in pred:
                    pred["scales"] *= scales.mean()
                uncertainty = float(getattr(model, "detection_noise", 1.0) * scales.mean())

            if as_half:
                for k in pred:
                    if pred[k].dtype == np.float32:
                        pred[k] = pred[k].astype(np.float16)

            with h5py.File(str(feature_path), "a", libver="latest") as fd:
                if name in fd:
                    del fd[name]
                grp = fd.create_group(name)
                for k, v in pred.items():
                    grp.create_dataset(k, data=v)
                if "keypoints" in pred:
                    grp["keypoints"].attrs["uncertainty"] = uncertainty
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return feature_path


@torch.no_grad()
def _match_sparse_features(
    conf: Dict[str, Any],
    pairs_path: Path,
    feature_path: Path,
    match_path: Path,
    num_workers: int = 0,
    overwrite: bool = False,
) -> Path:
    from imcui.hloc import matchers
    from imcui.hloc.match_features import (
        FeaturePairsDataset,
        WorkQueue,
        find_unique_new_pairs,
        writer_fn,
    )
    from imcui.hloc.utils.base_model import dynamic_load
    from imcui.hloc.utils.parsers import names_to_pair, parse_retrieval

    match_path.parent.mkdir(exist_ok=True, parents=True)
    parsed = parse_retrieval(pairs_path)
    pairs = [(q, r) for q, rs in parsed.items() for r in rs]
    pairs = find_unique_new_pairs(pairs, None if overwrite else match_path)
    if len(pairs) == 0:
        return match_path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cls = dynamic_load(matchers, conf["model"]["name"])
    model = model_cls(deepcopy(conf["model"])).eval().to(device)

    dataset = FeaturePairsDataset(pairs, feature_path, feature_path)
    loader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        batch_size=1,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    writer_queue = WorkQueue(partial(writer_fn, match_path=match_path), 2)
    try:
        for idx, data in enumerate(
            tqdm(loader, desc=f"Matching [{conf['model']['name']}]", unit="pair", smoothing=0.1)
        ):
            data = {
                k: v if k.startswith("image") else v.to(device, non_blocking=True)
                for k, v in data.items()
            }
            pred = model(data)
            pair = names_to_pair(*pairs[idx])
            writer_queue.put((pair, pred))
        writer_queue.join()
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return match_path


@torch.no_grad()
def _match_dense_and_aggregate(
    conf: Dict[str, Any],
    pairs_path: Path,
    image_dir: Path,
    feature_path: Path,
    match_path: Path,
    num_workers: int = 0,
    max_kps: int = 8192,
    overwrite: bool = False,
) -> Tuple[Path, Path]:
    """Run detector-free / standalone pair matcher and aggregate quantized keypoints into hloc H5."""
    from imcui.hloc import matchers
    from imcui.hloc.match_dense import (
        ImagePairDataset,
        aggregate_matches,
        assign_matches,
        load_keypoints,
    )
    from imcui.hloc.match_features import find_unique_new_pairs
    from imcui.hloc.utils.base_model import dynamic_load
    from imcui.hloc.utils.geometry import scale_keypoints
    from imcui.hloc.utils.io import list_h5_names
    from imcui.hloc.utils.parsers import names_to_pair, parse_retrieval

    # Ensure quantization keys exist (needed for xfeat_lightglue / xfeat_dense / roma)
    conf = deepcopy(conf)
    conf.setdefault("max_error", 1)
    conf.setdefault("cell_size", 1)

    feature_path.parent.mkdir(exist_ok=True, parents=True)
    match_path.parent.mkdir(exist_ok=True, parents=True)

    if overwrite:
        if feature_path.exists():
            feature_path.unlink()
        if match_path.exists():
            match_path.unlink()

    parsed = parse_retrieval(pairs_path)
    all_pairs = [(q, r) for q, rs in parsed.items() for r in rs]
    pairs = find_unique_new_pairs(all_pairs, None if overwrite else match_path)
    required_queries = set(sum(pairs, ()))

    feature_paths_refs: List[Path] = []
    existing_refs: set = set()
    if feature_path.exists() and not overwrite:
        existing_queries = set(list_h5_names(feature_path))
        feature_paths_refs.append(feature_path)
        existing_refs = set(existing_queries)
        required_queries = required_queries - existing_queries

    if len(pairs) == 0 and len(required_queries) == 0:
        return feature_path, match_path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cls = dynamic_load(matchers, conf["model"]["name"])
    model = model_cls(deepcopy(conf["model"])).eval().to(device)

    # Cache preprocessed images in RAM when <= 60 unique frames to avoid re-decoding 45MP JPEGs per pair
    dense_preproc = deepcopy(conf["preprocessing"])
    if len(set(sum(pairs, ()))) <= 60:
        dense_preproc.setdefault("cache_images", True)
    dataset = ImagePairDataset(image_dir, dense_preproc, pairs)
    loader = torch.utils.data.DataLoader(
        dataset, num_workers=num_workers, batch_size=1, shuffle=False
    )

    try:
        with h5py.File(str(match_path), "a", libver="latest") as fd:
            for data in tqdm(
                loader,
                desc=f"Pair matching [{conf['model']['name']}]",
                unit="pair",
                smoothing=0.1,
            ):
                image0, image1, scale0, scale1, (name0,), (name1,) = data
                scale0_np, scale1_np = scale0[0].numpy(), scale1[0].numpy()
                image0_dev, image1_dev = image0.to(device), image1.to(device)

                if name0 in existing_refs:
                    pred = model({"image0": image1_dev, "image1": image0_dev})
                    if "mkeypoints0" in pred and "mkeypoints1" in pred:
                        kpts0, kpts1 = pred["mkeypoints1"], pred["mkeypoints0"]
                    else:
                        kpts0, kpts1 = pred["keypoints1"], pred["keypoints0"]
                else:
                    pred = model({"image0": image0_dev, "image1": image1_dev})
                    if "mkeypoints0" in pred and "mkeypoints1" in pred:
                        kpts0, kpts1 = pred["mkeypoints0"], pred["mkeypoints1"]
                    else:
                        kpts0, kpts1 = pred["keypoints0"], pred["keypoints1"]

                if not isinstance(kpts0, torch.Tensor):
                    kpts0 = torch.as_tensor(kpts0)
                if not isinstance(kpts1, torch.Tensor):
                    kpts1 = torch.as_tensor(kpts1)

                kpts0 = scale_keypoints(kpts0.cpu().float() + 0.5, scale0_np) - 0.5
                kpts1 = scale_keypoints(kpts1.cpu().float() + 0.5, scale1_np) - 0.5
                kpts0_np = kpts0.numpy()
                kpts1_np = kpts1.numpy()

                if "scores" in pred:
                    scores_t = pred["scores"]
                elif "mconf" in pred:
                    scores_t = pred["mconf"]
                else:
                    scores_t = torch.ones(len(kpts0_np), dtype=torch.float32)
                scores_np = (
                    scores_t.detach().cpu().numpy()
                    if isinstance(scores_t, torch.Tensor)
                    else np.asarray(scores_t)
                ).reshape(-1)

                pair = names_to_pair(name0, name1)
                if pair in fd:
                    del fd[pair]
                grp = fd.create_group(pair)
                grp.create_dataset("keypoints0", data=kpts0_np)
                grp.create_dataset("keypoints1", data=kpts1_np)
                grp.create_dataset("scores", data=scores_np)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Quantize & aggregate per-pair coordinates into consistent per-image keypoints
    # For full-res high-MP cameras (e.g. 8192x5460) when matching happened at 1024px,
    # 1px jitter in network space equals ~8px in original space; scale cell_size/max_error accordingly
    sample_img = next(image_dir.iterdir(), None)
    if sample_img is not None and conf.get("max_error", 1) <= 2:
        import cv2
        im_tmp = cv2.imread(str(sample_img))
        if im_tmp is not None:
            orig_max = max(im_tmp.shape[:2])
            rmax = conf.get("preprocessing", {}).get("resize_max") or 1024
            if rmax and orig_max > rmax * 2:
                px_scale = max(2, int(round(orig_max / float(rmax) * 0.5)))
                conf["max_error"] = max(conf["max_error"], px_scale)
                conf["cell_size"] = max(conf["cell_size"], px_scale)

    cpdict, bindict = load_keypoints(
        conf, feature_paths_refs, quantize=required_queries
    )
    cpdict = aggregate_matches(
        conf,
        pairs,
        match_path,
        feature_path=feature_path,
        required_queries=required_queries,
        max_kps=max_kps,
        cpdict=cpdict,
        bindict=bindict,
    )
    if max_kps is not None:
        assign_matches(pairs, match_path, cpdict, max_error=conf["max_error"])

    # Ensure every image in image_dir has a group in feature_path even if 0 matches
    all_images_in_pairs = sorted(set(sum(all_pairs, ())))
    existing_in_h5 = set(list_h5_names(feature_path)) if feature_path.exists() else set()
    missing_imgs = [n for n in all_images_in_pairs if n not in existing_in_h5]
    if missing_imgs:
        with h5py.File(str(feature_path), "a", libver="latest") as kfd:
            for name in missing_imgs:
                kgrp = kfd.create_group(name)
                kgrp.create_dataset("keypoints", data=np.zeros((0, 2), dtype=np.float32))
                kgrp.create_dataset("score", data=np.zeros((0,), dtype=np.float32))

    return feature_path, match_path


def compute_match_counts_summary(
    pairs_path: Path, matches_path: Path
) -> Tuple[float, float]:
    """Compute mean and median valid match counts across all pairs in pairs_path."""
    from imcui.hloc.utils.io import get_matches

    with open(pairs_path, "r", encoding="utf-8") as f:
        pairs = [line.strip().split()[:2] for line in f if line.strip()]
    if not pairs or not matches_path.exists():
        return 0.0, 0.0

    counts: List[int] = []
    for n0, n1 in pairs:
        try:
            m, _ = get_matches(matches_path, n0, n1)
            counts.append(int(len(m)))
        except Exception:
            counts.append(0)
    if not counts:
        return 0.0, 0.0
    return float(np.mean(counts)), float(np.median(counts))


def run_matcher(
    spec: MatcherSpec,
    image_dir: Path,
    image_names: Sequence[str],
    pairs_path: Path,
    work_dir: Path,
    overrides: Optional[Dict[str, Any]] = None,
    dataloader_workers: int = 0,
    force: bool = False,
) -> MatchingResult:
    """Execute feature extraction + matching for a single MatcherSpec with timing & VRAM tracking."""
    from imcui.hloc.configs import confs_dict

    import json

    work_dir.mkdir(parents=True, exist_ok=True)
    features_path = work_dir / "features.h5"
    matches_path = work_dir / "matches.h5"
    done_marker = work_dir / "matching_stats.json"

    if done_marker.exists() and features_path.exists() and matches_path.exists() and not force:
        saved = json.loads(done_marker.read_text(encoding="utf-8"))
        print(f"[Resume] Reusing cached features & matches for {spec.name}")
        return MatchingResult(
            features_path=features_path,
            matches_path=matches_path,
            t_extract_s=float(saved.get("t_extract_s", 0.0)),
            t_match_s=float(saved.get("t_match_s", 0.0)),
            peak_vram_mb=float(saved.get("peak_vram_mb", 0.0)),
            mean_matches_per_pair=float(saved.get("mean_matches_per_pair", 0.0)),
            median_matches_per_pair=float(saved.get("median_matches_per_pair", 0.0)),
        )

    if force:
        for p in (features_path, matches_path, done_marker):
            if p.exists():
                p.unlink()

    overrides = overrides or {}
    _reset_vram_stats()

    if spec.kind == "sparse":
        assert spec.extractor_conf_name is not None
        ext_conf = deepcopy(confs_dict["extractors"][spec.extractor_conf_name])
        mat_conf = deepcopy(confs_dict["matchers"][spec.matcher_conf_name])
        if "extractor" in overrides:
            ext_conf = deep_merge(ext_conf, overrides["extractor"])
        if "matcher" in overrides:
            mat_conf = deep_merge(mat_conf, overrides["matcher"])

        t0 = time.perf_counter()
        _extract_sparse_features(
            conf=ext_conf,
            image_dir=image_dir,
            image_list=image_names,
            feature_path=features_path,
            num_workers=dataloader_workers,
            overwrite=force,
        )
        t_extract = time.perf_counter() - t0

        t1 = time.perf_counter()
        _match_sparse_features(
            conf=mat_conf,
            pairs_path=pairs_path,
            feature_path=features_path,
            match_path=matches_path,
            num_workers=dataloader_workers,
            overwrite=force,
        )
        t_match = time.perf_counter() - t1
    else:
        mat_conf = deepcopy(confs_dict["matchers"][spec.matcher_conf_name])
        if overrides:
            mat_conf = deep_merge(mat_conf, overrides.get("matcher", overrides))
        t0 = time.perf_counter()
        _match_dense_and_aggregate(
            conf=mat_conf,
            pairs_path=pairs_path,
            image_dir=image_dir,
            feature_path=features_path,
            match_path=matches_path,
            num_workers=dataloader_workers,
            overwrite=force,
        )
        t_extract = 0.0
        t_match = time.perf_counter() - t0

    peak_vram = _read_peak_vram_mb()
    mean_m, med_m = compute_match_counts_summary(pairs_path, matches_path)
    done_marker.write_text(
        json.dumps(
            {
                "t_extract_s": round(t_extract, 3),
                "t_match_s": round(t_match, 3),
                "peak_vram_mb": round(peak_vram, 2),
                "mean_matches_per_pair": round(mean_m, 2),
                "median_matches_per_pair": round(med_m, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return MatchingResult(
        features_path=features_path,
        matches_path=matches_path,
        t_extract_s=t_extract,
        t_match_s=t_match,
        peak_vram_mb=peak_vram,
        mean_matches_per_pair=mean_m,
        median_matches_per_pair=med_m,
    )
