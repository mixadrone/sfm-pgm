"""pycolmap 3.10+ SfM reconstruction and Sim3 RTK alignment with held-out control cameras."""

from __future__ import annotations

import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pycolmap
from tqdm.auto import tqdm


@dataclass
class SfMResult:
    """Result of incremental SfM and Sim3 alignment against RTK camera centers."""

    model: Optional[pycolmap.Reconstruction]
    sfm_dir: Path
    t_sfm_s: float
    n_reg_images: int
    n_points3d: int
    mean_track_len: float
    mean_reproj_px: float
    n_fit_cams: int
    n_check_cams: int
    rtk_fit_rmse_xy_m: float
    rtk_fit_rmse_z_m: float
    rtk_fit_rmse_xyz_m: float
    rtk_check_rmse_xy_m: float
    rtk_check_rmse_z_m: float
    rtk_check_rmse_xyz_m: float
    rtk_check_median_xyz_m: float
    per_camera_errors: Dict[str, Tuple[float, float, float, bool]]  # name -> (dx, dy, dz, is_check)


def select_control_cameras(
    names: Sequence[str],
    control_ratio: float = 0.10,
    seed: int = 42,
    control_file: Optional[Path] = None,
    force: bool = False,
) -> Set[str]:
    """Deterministically pick ~control_ratio of images to hold out from Sim3 alignment."""
    if control_file is not None and control_file.exists() and not force:
        existing = {
            line.strip()
            for line in control_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        valid_existing = existing.intersection(set(names))
        if valid_existing:
            return valid_existing

    sorted_names = sorted(names)
    if control_ratio <= 0.0 or len(sorted_names) < 6:
        check_set: Set[str] = set()
    else:
        n_check = max(1, int(round(len(sorted_names) * control_ratio)))
        n_check = min(n_check, len(sorted_names) - 4)
        rng = random.Random(seed)
        check_set = set(rng.sample(sorted_names, n_check))

    if control_file is not None:
        control_file.parent.mkdir(parents=True, exist_ok=True)
        control_file.write_text(
            "\n".join(sorted(check_set)) + ("\n" if check_set else ""),
            encoding="utf-8",
        )
    return check_set


def _get_projection_center(im: pycolmap.Image) -> np.ndarray:
    center = im.projection_center() if callable(im.projection_center) else im.projection_center
    return np.asarray(center, dtype=np.float64)


def _align_model_sim3(
    model: pycolmap.Reconstruction,
    fit_names: Sequence[str],
    name_to_xyz: Dict[str, np.ndarray],
    max_error_m: float,
) -> bool:
    src_centers = np.array(
        [_get_projection_center(model.find_image_with_name(n)) for n in fit_names],
        dtype=np.float64,
    )
    tgt_centers = np.array([name_to_xyz[n] for n in fit_names], dtype=np.float64)

    # Note: estimate_sim3d_robust measures error in target (metric RTK) units
    for thresh in (max_error_m, max(max_error_m * 5.0, 0.5), max(max_error_m * 25.0, 3.0)):
        ransac_opts = pycolmap.RANSACOptions()
        ransac_opts.max_error = float(thresh)
        res = pycolmap.estimate_sim3d_robust(src_centers, tgt_centers, ransac_opts)
        if res is not None:
            tform = res["tgt_from_src"] if isinstance(res, dict) else res
            model.transform(tform)
            return True
    return False


def _compute_rmse_stats(diffs: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (rmse_xy, rmse_z, rmse_xyz, median_xyz) from (K, 3) error vectors."""
    if len(diffs) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    err_xy_sq = diffs[:, 0] ** 2 + diffs[:, 1] ** 2
    err_z_sq = diffs[:, 2] ** 2
    err_xyz_sq = err_xy_sq + err_z_sq
    rmse_xy = float(np.sqrt(np.mean(err_xy_sq)))
    rmse_z = float(np.sqrt(np.mean(err_z_sq)))
    rmse_xyz = float(np.sqrt(np.mean(err_xyz_sq)))
    median_xyz = float(np.median(np.sqrt(err_xyz_sq)))
    return rmse_xy, rmse_z, rmse_xyz, median_xyz


def evaluate_rtk_alignment(
    model: pycolmap.Reconstruction,
    name_to_xyz: Dict[str, np.ndarray],
    control_cams: Set[str],
) -> Tuple[
    int,
    int,
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Dict[str, Tuple[float, float, float, bool]],
]:
    fit_diffs: List[np.ndarray] = []
    check_diffs: List[np.ndarray] = []
    per_cam: Dict[str, Tuple[float, float, float, bool]] = {}

    for im in model.images.values():
        if hasattr(im, "has_pose") and not im.has_pose:
            continue
        if im.name not in name_to_xyz:
            continue
        est = _get_projection_center(im)
        gt = name_to_xyz[im.name]
        d = est - gt
        is_check = im.name in control_cams
        per_cam[im.name] = (float(d[0]), float(d[1]), float(d[2]), is_check)
        if is_check:
            check_diffs.append(d)
        else:
            fit_diffs.append(d)

    fit_arr = np.array(fit_diffs, dtype=np.float64) if fit_diffs else np.zeros((0, 3))
    chk_arr = np.array(check_diffs, dtype=np.float64) if check_diffs else np.zeros((0, 3))
    return (
        len(fit_diffs),
        len(check_diffs),
        _compute_rmse_stats(fit_arr),
        _compute_rmse_stats(chk_arr),
        per_cam,
    )


def _run_pycolmap_312_reconstruction(
    sfm_dir: Path,
    image_dir: Path,
    pairs_path: Path,
    features_path: Path,
    matches_path: Path,
    image_names: Sequence[str],
    camera_mode: pycolmap.CameraMode,
    cpu_workers: int,
    ba_refine_focal_length: bool,
    ba_refine_principal_point: bool,
    ba_refine_extra_params: bool,
) -> Optional[pycolmap.Reconstruction]:
    """Native pycolmap >= 3.10 reconstruction pipeline compatible with COLMAP 3.11/3.12 rigs/frames schema."""
    from imcui.hloc.utils.io import get_keypoints, get_matches

    db_path = sfm_dir / "database.db"
    if db_path.exists():
        db_path.unlink()

    # Initialize empty COLMAP SQLite database first (required by pycolmap.import_images)
    pycolmap.Database(str(db_path)).close()

    reader_opts = pycolmap.ImageReaderOptions()
    pycolmap.import_images(
        str(db_path),
        str(image_dir),
        camera_mode,
        list(image_names),
        reader_opts,
    )

    db = pycolmap.Database(str(db_path))
    try:
        name_to_id: Dict[str, int] = {
            im.name: int(im.image_id) for im in db.read_all_images()
        }

        for name, img_id in tqdm(
            name_to_id.items(), desc="Importing keypoints to DB", unit="img"
        ):
            kps = get_keypoints(features_path, name)
            kps_colmap = np.asarray(kps, dtype=np.float32) + 0.5
            if kps_colmap.ndim != 2 or len(kps_colmap) == 0:
                kps_colmap = np.zeros((0, 2), dtype=np.float32)
            db.write_keypoints(img_id, kps_colmap)

        with open(pairs_path, "r", encoding="utf-8") as f:
            raw_pairs = [line.strip().split()[:2] for line in f if line.strip()]

        matched = set()
        for name0, name1 in tqdm(
            raw_pairs, desc="Importing matches to DB", unit="pair"
        ):
            if name0 not in name_to_id or name1 not in name_to_id:
                continue
            id0, id1 = name_to_id[name0], name_to_id[name1]
            if (id0, id1) in matched or (id1, id0) in matched:
                continue
            matched.add((id0, id1))
            try:
                m, _ = get_matches(matches_path, name0, name1)
            except Exception:
                continue
            if len(m) > 0:
                db.write_matches(id0, id1, np.asarray(m, dtype=np.uint32))
    finally:
        db.close()

    tvg_opts = pycolmap.TwoViewGeometryOptions()
    tvg_opts.ransac.max_num_trials = 20000
    tvg_opts.ransac.min_inlier_ratio = 0.1
    pycolmap.verify_matches(str(db_path), str(pairs_path), tvg_opts)

    models_dir = sfm_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    pipe_opts = pycolmap.IncrementalPipelineOptions()
    pipe_opts.num_threads = int(cpu_workers)
    pipe_opts.ba_refine_focal_length = bool(ba_refine_focal_length)
    pipe_opts.ba_refine_principal_point = bool(ba_refine_principal_point)
    pipe_opts.ba_refine_extra_params = bool(ba_refine_extra_params)

    reconstructions = pycolmap.incremental_mapping(
        str(db_path), str(image_dir), str(models_dir), pipe_opts
    )
    if not reconstructions:
        return None

    best_idx = max(
        reconstructions.keys(), key=lambda idx: reconstructions[idx].num_reg_images()
    )
    return reconstructions[best_idx]


def run_sfm_and_align(
    sfm_dir: Path,
    image_dir: Path,
    pairs_path: Path,
    features_path: Path,
    matches_path: Path,
    names: Sequence[str],
    local_xyz: np.ndarray,
    control_cams: Set[str],
    camera_mode_str: str = "SINGLE",
    rtk_accuracy_m: float = 0.03,
    cpu_workers: int = 8,
    ba_refine_focal_length: bool = True,
    ba_refine_principal_point: bool = False,
    ba_refine_extra_params: bool = True,
    force: bool = False,
) -> SfMResult:
    """Run incremental COLMAP reconstruction and Sim3 alignment with held-out RTK check cameras."""
    done_marker = sfm_dir / "sfm_aligned.done"
    name_to_xyz = {n: xyz for n, xyz in zip(names, local_xyz)}

    if (
        not force
        and done_marker.exists()
        and (sfm_dir / "images.bin").exists()
        and (sfm_dir / "cameras.bin").exists()
        and (sfm_dir / "points3D.bin").exists()
    ):
        print(f"[Resume] Loading existing aligned COLMAP model from {sfm_dir}")
        model = pycolmap.Reconstruction(str(sfm_dir))
        t_sfm = 0.0
    else:
        if sfm_dir.exists():
            shutil.rmtree(sfm_dir)
        sfm_dir.mkdir(parents=True, exist_ok=True)

        cam_mode = getattr(pycolmap.CameraMode, camera_mode_str.upper())
        t0 = time.perf_counter()
        model = _run_pycolmap_312_reconstruction(
            sfm_dir=sfm_dir,
            image_dir=image_dir,
            pairs_path=pairs_path,
            features_path=features_path,
            matches_path=matches_path,
            image_names=names,
            camera_mode=cam_mode,
            cpu_workers=cpu_workers,
            ba_refine_focal_length=ba_refine_focal_length,
            ba_refine_principal_point=ba_refine_principal_point,
            ba_refine_extra_params=ba_refine_extra_params,
        )
        if model is None or model.num_reg_images() < 3:
            raise RuntimeError(
                f"SfM failed to reconstruct a valid model (registered={0 if model is None else model.num_reg_images()})"
            )

        reg_names = [
            im.name
            for im in model.images.values()
            if (not hasattr(im, "has_pose") or im.has_pose) and im.name in name_to_xyz
        ]
        fit_names = [n for n in reg_names if n not in control_cams]
        if len(fit_names) < 3:
            fit_names = reg_names

        aligned = _align_model_sim3(
            model=model,
            fit_names=fit_names,
            name_to_xyz=name_to_xyz,
            max_error_m=max(rtk_accuracy_m * 3.0, 0.09),
        )
        if not aligned:
            print("[Warning] Robust Sim3 alignment did not converge cleanly; residuals may be unscaled.")

        model.write(str(sfm_dir))
        done_marker.write_text("ok\n", encoding="utf-8")
        t_sfm = time.perf_counter() - t0

    n_fit, n_chk, fit_stats, chk_stats, per_cam = evaluate_rtk_alignment(
        model, name_to_xyz, control_cams
    )
    mean_track = (
        float(model.compute_mean_track_length())
        if model.num_points3D() > 0
        else 0.0
    )
    mean_reproj = (
        float(model.compute_mean_reprojection_error())
        if model.num_points3D() > 0
        else float("nan")
    )

    return SfMResult(
        model=model,
        sfm_dir=sfm_dir,
        t_sfm_s=t_sfm,
        n_reg_images=int(model.num_reg_images()),
        n_points3d=int(model.num_points3D()),
        mean_track_len=mean_track,
        mean_reproj_px=mean_reproj,
        n_fit_cams=n_fit,
        n_check_cams=n_chk,
        rtk_fit_rmse_xy_m=fit_stats[0],
        rtk_fit_rmse_z_m=fit_stats[1],
        rtk_fit_rmse_xyz_m=fit_stats[2],
        rtk_check_rmse_xy_m=chk_stats[0],
        rtk_check_rmse_z_m=chk_stats[1],
        rtk_check_rmse_xyz_m=chk_stats[2],
        rtk_check_median_xyz_m=chk_stats[3],
        per_camera_errors=per_cam,
    )
