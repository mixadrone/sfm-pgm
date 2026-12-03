"""End-to-end benchmark orchestrator with per-matcher fault isolation and resume."""

from __future__ import annotations

import gc
import traceback
from pathlib import Path
from typing import List, Optional, Sequence

import torch

from .config import BenchConfig
from .export import export_for_metashape
from .io import prepare_images_cache
from .matchers import resolve_matcher_spec, sanitize_matcher_dir_name
from .matching import run_matcher
from .metrics import (
    MatcherMetricsRow,
    render_comparison_plots,
    save_per_camera_errors_csv,
    upsert_metrics_csv,
)
from .pairs import build_spatial_pairs, read_pairs
from .rtk import build_local_coords
from .sfm import run_sfm_and_align, select_control_cameras
from .viz import (
    save_match_visualizations,
    save_reconstruction_html,
    select_control_pairs,
)


def _banner(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def run_benchmark(
    cfg: BenchConfig,
    only_matchers: Optional[Sequence[str]] = None,
    max_images_override: Optional[int] = None,
    force: bool = False,
) -> Path:
    """Run the full SfM benchmark across configured matchers and return metrics.csv path."""
    cpu_workers = cfg.resolved_cpu_workers()
    max_imgs = max_images_override if max_images_override is not None else cfg.max_images
    matcher_names = list(only_matchers) if only_matchers else list(cfg.matchers)

    run_out_dir = cfg.output_dir / cfg.run_name
    run_cache_dir = cfg.cache_dir / cfg.run_name
    cached_images_dir = run_cache_dir / "images"
    run_out_dir.mkdir(parents=True, exist_ok=True)
    run_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Shared image cache preparation
    _banner(f"[Stage 1/3] Preparing local image cache -> {cached_images_dir}")
    local_files = prepare_images_cache(
        src_dir=cfg.images_dir,
        dst_dir=cached_images_dir,
        normalize_16bit=cfg.normalize_16bit,
        recursive=cfg.recursive_search,
        subdirs=cfg.subdirs,
        max_images=max_imgs,
        sample_seed=cfg.sample_seed,
        io_workers=cfg.io_workers,
        cpu_workers=cpu_workers,
        force=force,
    )

    # 2. Shared RTK extraction, spatial pairs, and control camera split
    _banner("[Stage 2/3] Extracting RTK priors, spatial pairs & control split")
    rtk_data = build_local_coords(local_files, io_workers=cfg.io_workers)

    pairs_path = run_out_dir / "pairs-spatial.txt"
    if force or not pairs_path.exists():
        pairs = build_spatial_pairs(
            names=rtk_data.names,
            local_xyz=rtk_data.local_xyz,
            max_pair_dist_m=cfg.max_pair_dist_m,
            pairs_path=pairs_path,
        )
    else:
        pairs = read_pairs(pairs_path)
        # Re-generate if cached image subset changed
        valid_set = set(rtk_data.names)
        if not pairs or not all(a in valid_set and b in valid_set for a, b in pairs):
            pairs = build_spatial_pairs(
                names=rtk_data.names,
                local_xyz=rtk_data.local_xyz,
                max_pair_dist_m=cfg.max_pair_dist_m,
                pairs_path=pairs_path,
            )
        else:
            print(f"[Resume] Loaded {len(pairs)} spatial pairs from {pairs_path}")

    if len(pairs) == 0:
        raise RuntimeError(
            f"0 spatial pairs found within max_pair_dist_m={cfg.max_pair_dist_m}. "
            "Increase max_pair_dist_m in your YAML config (e.g. 150-200m for oblique flights)."
        )

    control_cams = select_control_cameras(
        names=rtk_data.names,
        control_ratio=cfg.control_cam_ratio,
        seed=cfg.control_seed,
        control_file=run_out_dir / "control_cameras.txt",
        force=force,
    )
    print(
        f"[RTK Split] Fit cameras: {len(rtk_data.names) - len(control_cams)}, "
        f"Held-out check cameras: {len(control_cams)}"
    )

    sample_pairs = select_control_pairs(
        pairs=pairs,
        num_pairs=cfg.viz_num_pairs,
        seed=cfg.sample_seed,
        pairs_out_path=run_out_dir / "viz_control_pairs.txt",
    )

    # 3. Per-matcher isolated loop
    metrics_csv_path = run_out_dir / "metrics.csv"
    collected_rows: List[MatcherMetricsRow] = []

    for m_idx, matcher_key in enumerate(matcher_names, start=1):
        _banner(f"[Stage 3/3 | Matcher {m_idx}/{len(matcher_names)}] {matcher_key}")
        try:
            spec = resolve_matcher_spec(matcher_key)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[ERROR] {err_msg}")
            row = MatcherMetricsRow(
                matcher=matcher_key,
                display_name=matcher_key,
                kind="unknown",
                status="failed",
                error=err_msg,
                n_images=len(rtk_data.names),
                n_pairs=len(pairs),
            )
            collected_rows.append(row)
            upsert_metrics_csv([row], metrics_csv_path)
            continue

        dir_slug = sanitize_matcher_dir_name(spec.name)
        m_out_dir = run_out_dir / dir_slug
        m_cache_dir = run_cache_dir / dir_slug
        m_out_dir.mkdir(parents=True, exist_ok=True)
        m_cache_dir.mkdir(parents=True, exist_ok=True)

        try:
            m_res = run_matcher(
                spec=spec,
                image_dir=cached_images_dir,
                image_names=rtk_data.names,
                pairs_path=pairs_path,
                work_dir=m_cache_dir,
                overrides=cfg.matcher_overrides.get(spec.name),
                dataloader_workers=cfg.dataloader_workers,
                force=force,
            )

            # Save match visualizations on shared control pairs
            if sample_pairs:
                save_match_visualizations(
                    matcher_title=spec.display_name,
                    images_dir=cached_images_dir,
                    sample_pairs=sample_pairs,
                    features_path=m_res.features_path,
                    matches_path=m_res.matches_path,
                    out_dir=m_out_dir / "matches_png",
                )

            # Run pycolmap SfM + RTK alignment with held-out check cameras
            sfm_res = run_sfm_and_align(
                sfm_dir=m_out_dir / "sfm",
                image_dir=cached_images_dir,
                pairs_path=pairs_path,
                features_path=m_res.features_path,
                matches_path=m_res.matches_path,
                names=rtk_data.names,
                local_xyz=rtk_data.local_xyz,
                control_cams=control_cams,
                camera_mode_str=cfg.camera_mode,
                rtk_accuracy_m=cfg.rtk_accuracy_m,
                cpu_workers=cpu_workers,
                ba_refine_focal_length=cfg.ba_refine_focal_length,
                ba_refine_principal_point=cfg.ba_refine_principal_point,
                ba_refine_extra_params=cfg.ba_refine_extra_params,
                force=force,
            )

            save_per_camera_errors_csv(
                sfm_res.per_camera_errors, m_out_dir / "camera_rtk_errors.csv"
            )

            if cfg.save_plotly_html and sfm_res.model is not None:
                html_path = m_out_dir / "reconstruction_3d.html"
                if force or not html_path.exists():
                    save_reconstruction_html(
                        model=sfm_res.model,
                        out_html=html_path,
                        matcher_name=spec.display_name,
                        rtk_xyz=rtk_data.local_xyz,
                    )

            if cfg.save_metashape_export and sfm_res.model is not None:
                ms_dir = m_out_dir / "metashape"
                if force or not (ms_dir / "bundle.out").exists():
                    export_for_metashape(
                        model=sfm_res.model,
                        export_dir=ms_dir,
                        names=rtk_data.names,
                        wgs_coords=rtk_data.wgs_coords,
                        rtk_accuracy_m=cfg.rtk_accuracy_m,
                        cpu_workers=cpu_workers,
                    )

            n_imgs = len(rtk_data.names)
            t_tot = m_res.t_extract_s + m_res.t_match_s + sfm_res.t_sfm_s
            row = MatcherMetricsRow(
                matcher=spec.name,
                display_name=spec.display_name,
                kind=spec.kind,
                status="ok",
                error="",
                n_images=n_imgs,
                n_pairs=len(pairs),
                n_reg_images=sfm_res.n_reg_images,
                reg_ratio=round(sfm_res.n_reg_images / float(n_imgs), 4),
                n_points3D=sfm_res.n_points3d,
                mean_track_len=round(sfm_res.mean_track_len, 3),
                mean_reproj_px=round(sfm_res.mean_reproj_px, 4),
                mean_matches_per_pair=round(m_res.mean_matches_per_pair, 1),
                median_matches_per_pair=round(m_res.median_matches_per_pair, 1),
                n_fit_cams=sfm_res.n_fit_cams,
                n_check_cams=sfm_res.n_check_cams,
                rtk_fit_rmse_xy_m=round(sfm_res.rtk_fit_rmse_xy_m, 5),
                rtk_fit_rmse_z_m=round(sfm_res.rtk_fit_rmse_z_m, 5),
                rtk_fit_rmse_xyz_m=round(sfm_res.rtk_fit_rmse_xyz_m, 5),
                rtk_check_rmse_xy_m=round(sfm_res.rtk_check_rmse_xy_m, 5),
                rtk_check_rmse_z_m=round(sfm_res.rtk_check_rmse_z_m, 5),
                rtk_check_rmse_xyz_m=round(sfm_res.rtk_check_rmse_xyz_m, 5),
                rtk_check_median_xyz_m=round(sfm_res.rtk_check_median_xyz_m, 5),
                t_extract_s=round(m_res.t_extract_s, 2),
                t_match_s=round(m_res.t_match_s, 2),
                t_sfm_s=round(sfm_res.t_sfm_s, 2),
                t_total_s=round(t_tot, 2),
                peak_vram_mb=round(m_res.peak_vram_mb, 1),
            )
            print(
                f"[OK] {spec.name}: reg={row.n_reg_images}/{row.n_images}, "
                f"pts3D={row.n_points3D}, reproj={row.mean_reproj_px:.3f}px, "
                f"check_XY={row.rtk_check_rmse_xy_m * 100:.2f}cm, "
                f"check_Z={row.rtk_check_rmse_z_m * 100:.2f}cm, "
                f"VRAM={row.peak_vram_mb:.0f}MB, time={row.t_total_s:.1f}s"
            )
        except Exception as exc:
            tb_str = traceback.format_exc()
            (m_out_dir / "error_traceback.log").write_text(tb_str, encoding="utf-8")
            short_err = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
            print(f"[FAILED] {spec.name} -> {short_err}")
            row = MatcherMetricsRow(
                matcher=spec.name,
                display_name=spec.display_name,
                kind=spec.kind,
                status="failed",
                error=short_err[:300],
                n_images=len(rtk_data.names),
                n_pairs=len(pairs),
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        collected_rows.append(row)
        df_now = upsert_metrics_csv([row], metrics_csv_path)
        render_comparison_plots(df_now, run_out_dir / "plots")

    final_df = upsert_metrics_csv(collected_rows, metrics_csv_path)
    render_comparison_plots(final_df, run_out_dir / "plots")

    _banner(f"Benchmark complete! Summary saved to: {metrics_csv_path}")
    cols = [
        "matcher",
        "status",
        "n_reg_images",
        "n_points3D",
        "mean_reproj_px",
        "rtk_check_rmse_xy_m",
        "rtk_check_rmse_z_m",
        "t_total_s",
        "peak_vram_mb",
    ]
    existing_cols = [c for c in cols if c in final_df.columns]
    print(final_df[existing_cols].to_string(index=False))
    return metrics_csv_path
