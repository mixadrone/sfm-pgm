"""2D match pair visualizations (PNG) and interactive 3D reconstruction HTML (Plotly)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap


def select_control_pairs(
    pairs: Sequence[Tuple[str, str]],
    num_pairs: int = 5,
    seed: int = 42,
    pairs_out_path: Path | None = None,
) -> List[Tuple[str, str]]:
    """Pick a deterministic subset of image pairs shared across all matchers for visual comparison."""
    if not pairs or num_pairs <= 0:
        return []
    if pairs_out_path is not None and pairs_out_path.exists():
        loaded = [
            tuple(line.strip().split()[:2])  # type: ignore[misc]
            for line in pairs_out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if loaded:
            return loaded

    rng = random.Random(seed)
    chosen = rng.sample(list(pairs), min(num_pairs, len(pairs)))
    if pairs_out_path is not None:
        pairs_out_path.parent.mkdir(parents=True, exist_ok=True)
        pairs_out_path.write_text(
            "\n".join(f"{a} {b}" for a, b in chosen) + "\n", encoding="utf-8"
        )
    return chosen


def save_match_visualizations(
    matcher_title: str,
    images_dir: Path,
    sample_pairs: Sequence[Tuple[str, str]],
    features_path: Path,
    matches_path: Path,
    out_dir: Path,
    max_display_width: int = 2400,
) -> None:
    """Render side-by-side match PNGs on identical control pairs across matchers."""
    from imcui.hloc.utils.io import get_keypoints, get_matches

    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (name0, name1) in enumerate(sample_pairs):
        try:
            kpts0 = get_keypoints(features_path, name0)
            kpts1 = get_keypoints(features_path, name1)
            matches, scores = get_matches(matches_path, name0, name1)
        except Exception:
            continue

        mkpts0 = kpts0[matches[:, 0]] if len(matches) > 0 else np.zeros((0, 2))
        mkpts1 = kpts1[matches[:, 1]] if len(matches) > 0 else np.zeros((0, 2))
        mscores = (
            scores if scores is not None and len(scores) == len(matches) else np.ones(len(mkpts0))
        )

        img0_bgr = cv2.imread(str(images_dir / name0))
        img1_bgr = cv2.imread(str(images_dir / name1))
        if img0_bgr is None or img1_bgr is None:
            continue
        img0 = cv2.cvtColor(img0_bgr, cv2.COLOR_BGR2RGB)
        img1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2RGB)

        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]
        total_w = w0 + w1
        scale = min(1.0, max_display_width / float(total_w))
        if scale < 1.0:
            img0 = cv2.resize(img0, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
            img1 = cv2.resize(img1, (int(w1 * scale), int(h1 * scale)), interpolation=cv2.INTER_AREA)
            mkpts0 = mkpts0 * scale
            mkpts1 = mkpts1 * scale
            h0, w0 = img0.shape[:2]
            h1, w1 = img1.shape[:2]

        canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
        canvas[:h0, :w0] = img0
        canvas[:h1, w0 : w0 + w1] = img1

        fig, ax = plt.subplots(figsize=(16, 7), dpi=140)
        ax.imshow(canvas)
        ax.set_title(
            f"[{matcher_title}]  {name0}  <--->  {name1}  |  Matches: {len(mkpts0)}",
            fontsize=11,
        )
        ax.axis("off")

        if len(mkpts0) > 0:
            step = max(1, len(mkpts0) // 300)
            cmap = plt.cm.RdYlGn
            for (x0, y0), (x1, y1), sc in zip(
                mkpts0[::step], mkpts1[::step], mscores[::step]
            ):
                sc_clamped = float(np.clip(sc, 0.0, 1.0))
                color = cmap(sc_clamped)
                ax.plot([x0, x1 + w0], [y0, y1], color=color, linewidth=0.8, alpha=0.85)
                ax.scatter([x0, x1 + w0], [y0, y1], color=color, s=6)

        fig.tight_layout()
        out_file = out_dir / f"pair_{idx:02d}_{Path(name0).stem}__{Path(name1).stem}.png"
        fig.savefig(out_file, bbox_inches="tight")
        plt.close(fig)


def save_reconstruction_html(
    model: pycolmap.Reconstruction,
    out_html: Path,
    matcher_name: str,
    rtk_xyz: np.ndarray | None = None,
) -> None:
    """Save interactive 3D Plotly visualization of 3D sparse cloud, cameras, and RTK centers."""
    import plotly.graph_objects as go
    from imcui.hloc.utils import viz_3d

    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig = viz_3d.init_figure(height=850)

    bbs = model.compute_bounding_box(0.001, 0.999)
    bb_min = bbs[0] if isinstance(bbs, tuple) else bbs.min
    bb_max = bbs[1] if isinstance(bbs, tuple) else bbs.max

    p3ds = [
        p
        for p in model.points3D.values()
        if (p.xyz >= bb_min).all()
        and (p.xyz <= bb_max).all()
        and p.error <= 6.0
        and p.track.length() >= 2
    ]
    if p3ds:
        xyzs = np.array([p.xyz for p in p3ds])
        colors = [f"rgb({int(p.color[0])},{int(p.color[1])},{int(p.color[2])})" for p in p3ds]
        viz_3d.plot_points(fig, xyzs, color=colors, ps=1, name=f"{matcher_name} 3D Points")

    cam_centers = []
    cam_labels = []
    for im in model.images.values():
        if hasattr(im, "has_pose") and not im.has_pose:
            continue
        c = im.projection_center() if callable(im.projection_center) else im.projection_center
        cam_centers.append(np.asarray(c, dtype=np.float64))
        cam_labels.append(im.name)
    if cam_centers:
        cc = np.array(cam_centers)
        fig.add_trace(
            go.Scatter3d(
                x=cc[:, 0],
                y=cc[:, 1],
                z=cc[:, 2],
                mode="markers",
                name=f"{matcher_name} Cameras",
                text=cam_labels,
                marker=dict(size=4, color="rgba(0, 180, 255, 0.95)"),
            )
        )

    if rtk_xyz is not None and len(rtk_xyz) > 0:
        viz_3d.plot_points(
            fig,
            rtk_xyz,
            color="rgba(255, 80, 80, 0.85)",
            ps=3,
            name="RTK Camera Priors",
        )
    fig.write_html(str(out_html), include_plotlyjs="cdn")
