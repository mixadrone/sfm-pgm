"""Multithreaded Metashape exporter (Bundler v0.3 + image_list.txt + rtk_reference.csv)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pycolmap
from tqdm.auto import tqdm


def _format_bundler_point(pt_data: Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, float, float]]]) -> str:
    xyz, rgb, views = pt_data
    view_str = " ".join(
        f"{cam_idx} {kp_idx} {bx:.3f} {by:.3f}" for cam_idx, kp_idx, bx, by in views
    )
    return (
        f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}\n"
        f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\n"
        f"{len(views)} {view_str}\n"
    )


def export_for_metashape(
    model: pycolmap.Reconstruction,
    export_dir: Path,
    names: Sequence[str],
    wgs_coords: np.ndarray,
    rtk_accuracy_m: float = 0.03,
    cpu_workers: int = 8,
) -> None:
    """Export aligned pycolmap Reconstruction to Bundler v0.3 + RTK CSV for Agisoft Metashape."""
    export_dir.mkdir(parents=True, exist_ok=True)
    bundler_out = export_dir / "bundle.out"
    image_list_txt = export_dir / "image_list.txt"
    rtk_csv = export_dir / "rtk_reference.csv"

    images = sorted(
        [im for im in model.images.values() if not hasattr(im, "has_pose") or im.has_pose],
        key=lambda im: im.name,
    )
    image_id_to_idx = {im.image_id: idx for idx, im in enumerate(images)}

    with open(image_list_txt, "w", encoding="utf-8") as f:
        f.writelines(f"{im.name}\n" for im in images)

    valid_points = [
        pt for pt in model.points3D.values() if len(pt.track.elements) >= 2
    ]

    point_tasks = []
    for pt in valid_points:
        views = []
        for el in pt.track.elements:
            cam_idx = image_id_to_idx.get(el.image_id)
            if cam_idx is not None:
                im = model.images[el.image_id]
                cam = model.cameras[im.camera_id]
                kp = im.points2D[el.point2D_idx].xy
                bx = kp[0] - (cam.width / 2.0)
                by = (cam.height / 2.0) - kp[1]
                views.append((cam_idx, el.point2D_idx, bx, by))
        point_tasks.append((pt.xyz, pt.color, views))

    if point_tasks and cpu_workers > 1:
        with ProcessPoolExecutor(max_workers=cpu_workers) as ex:
            formatted_points = list(
                tqdm(
                    ex.map(_format_bundler_point, point_tasks, chunksize=500),
                    total=len(point_tasks),
                    desc="Formatting 3D tracks",
                    unit="pt",
                )
            )
    else:
        formatted_points = [_format_bundler_point(t) for t in point_tasks]

    with open(bundler_out, "w", encoding="utf-8") as f:
        f.write("# Bundle file v0.3\n")
        f.write(f"{len(images)} {len(valid_points)}\n")

        flip = np.diag([1.0, -1.0, -1.0])
        for im in images:
            cam = model.cameras[im.camera_id]
            focal = cam.focal_length
            k1 = cam.params[4] if len(cam.params) > 4 else 0.0
            k2 = cam.params[5] if len(cam.params) > 5 else 0.0
            f.write(f"{focal:.6f} {k1:.6f} {k2:.6f}\n")

            pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            rot_b = flip @ pose.rotation.matrix()
            t_b = flip @ pose.translation
            for row in rot_b:
                f.write(f"{row[0]:.8f} {row[1]:.8f} {row[2]:.8f}\n")
            f.write(f"{t_b[0]:.8f} {t_b[1]:.8f} {t_b[2]:.8f}\n")

        f.writelines(formatted_points)

    with open(rtk_csv, "w", encoding="utf-8") as f:
        f.write("Label,Longitude,Latitude,Altitude,Accuracy_m\n")
        f.writelines(
            f"{name},{lon:.9f},{lat:.9f},{alt:.4f},{rtk_accuracy_m}\n"
            for name, (lat, lon, alt) in zip(names, wgs_coords)
        )
