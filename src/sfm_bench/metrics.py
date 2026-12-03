"""Metrics aggregation, CSV persistence, and comparative benchmark plots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class MatcherMetricsRow:
    """Single row in metrics.csv summarizing one matcher's benchmark run."""

    matcher: str
    display_name: str
    kind: str
    status: str  # "ok" or "failed"
    error: str = ""

    n_images: int = 0
    n_pairs: int = 0
    n_reg_images: int = 0
    reg_ratio: float = 0.0
    n_points3D: int = 0
    mean_track_len: float = 0.0
    mean_reproj_px: float = float("nan")
    mean_matches_per_pair: float = 0.0
    median_matches_per_pair: float = 0.0

    n_fit_cams: int = 0
    n_check_cams: int = 0
    rtk_fit_rmse_xy_m: float = float("nan")
    rtk_fit_rmse_z_m: float = float("nan")
    rtk_fit_rmse_xyz_m: float = float("nan")
    rtk_check_rmse_xy_m: float = float("nan")
    rtk_check_rmse_z_m: float = float("nan")
    rtk_check_rmse_xyz_m: float = float("nan")
    rtk_check_median_xyz_m: float = float("nan")

    t_extract_s: float = 0.0
    t_match_s: float = 0.0
    t_sfm_s: float = 0.0
    t_total_s: float = 0.0
    peak_vram_mb: float = 0.0


def save_per_camera_errors_csv(
    per_cam: Dict[str, Tuple[float, float, float, bool]], out_csv: Path
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (dx, dy, dz, is_check) in sorted(per_cam.items()):
        err_xy = float(np.hypot(dx, dy))
        err_xyz = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        rows.append(
            {
                "image": name,
                "role": "check" if is_check else "fit",
                "dx_m": round(dx, 5),
                "dy_m": round(dy, 5),
                "dz_m": round(dz, 5),
                "err_xy_m": round(err_xy, 5),
                "err_xyz_m": round(err_xyz, 5),
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def upsert_metrics_csv(rows: List[MatcherMetricsRow], csv_path: Path) -> pd.DataFrame:
    """Write or update metrics.csv preserving rows from earlier partial runs if present."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([asdict(r) for r in rows])
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        old_df = old_df[~old_df["matcher"].isin(new_df["matcher"])]
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(csv_path, index=False)
    return combined


def render_comparison_plots(df: pd.DataFrame, plots_dir: Path) -> None:
    """Generate comparative bar charts across all successful matchers."""
    ok_df = df[df["status"] == "ok"].copy()
    if ok_df.empty:
        return

    plots_dir.mkdir(parents=True, exist_ok=True)
    labels = ok_df["matcher"].tolist()
    y_pos = np.arange(len(labels))

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=140)
    fig.suptitle("SfM Benchmark Comparison (image-matching-webui + pycolmap)", fontsize=14, fontweight="bold")

    # 1. Registered camera ratio (%)
    ax = axes[0, 0]
    ax.barh(y_pos, ok_df["reg_ratio"] * 100.0, color="#2b8cbe")
    ax.set_yticks(y_pos, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Registered Cameras (%)")
    ax.set_xlim(0, 105)
    ax.set_title("Camera Registration Rate")
    ax.grid(axis="x", alpha=0.3)

    # 2. 3D Points count
    ax = axes[0, 1]
    ax.barh(y_pos, ok_df["n_points3D"], color="#31a354")
    ax.set_yticks(y_pos, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("3D Sparse Points")
    ax.set_title("Reconstructed 3D Points")
    ax.grid(axis="x", alpha=0.3)

    # 3. Mean Reprojection Error (px)
    ax = axes[0, 2]
    ax.barh(y_pos, ok_df["mean_reproj_px"], color="#756bb1")
    ax.set_yticks(y_pos, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Pixels (lower is better)")
    ax.set_title("Mean Reprojection Error")
    ax.grid(axis="x", alpha=0.3)

    # 4. RTK Check RMSE XY vs Z (cm)
    ax = axes[1, 0]
    h = 0.38
    ax.barh(y_pos - h / 2, ok_df["rtk_check_rmse_xy_m"] * 100.0, height=h, label="Check XY (cm)", color="#e6550d")
    ax.barh(y_pos + h / 2, ok_df["rtk_check_rmse_z_m"] * 100.0, height=h, label="Check Z (cm)", color="#fdae6b")
    ax.set_yticks(y_pos, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE on Held-out RTK Cameras (cm, lower is better)")
    ax.set_title("RTK Check Accuracy (XY & Z)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    # 5. Runtime breakdown (s)
    ax = axes[1, 1]
    t_ext = ok_df["t_extract_s"].to_numpy()
    t_mat = ok_df["t_match_s"].to_numpy()
    t_sfm = ok_df["t_sfm_s"].to_numpy()
    ax.barh(y_pos, t_ext, label="Extract", color="#6baed6")
    ax.barh(y_pos, t_mat, left=t_ext, label="Match", color="#fd8d3c")
    ax.barh(y_pos, t_sfm, left=t_ext + t_mat, label="SfM (pycolmap)", color="#74c476")
    ax.set_yticks(y_pos, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Time (seconds)")
    ax.set_title("Stage Runtime Breakdown")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    # 6. Peak VRAM (MB)
    ax = axes[1, 2]
    ax.barh(y_pos, ok_df["peak_vram_mb"], color="#de2d26")
    ax.set_yticks(y_pos, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Peak Allocated VRAM (MB)")
    ax.set_title("GPU Memory Footprint")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(plots_dir / "summary_comparison.png", bbox_inches="tight")
    plt.close(fig)
