"""Configuration schema and YAML loading for sfm_bench."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


DEFAULT_MATCHERS: List[str] = [
    "aliked+lightglue",
    "superpoint+lightglue",
    "disk+lightglue",
    "sift+lightglue",
    "xfeat",
    "xfeat+lighterglue",
    "loftr",
    "eloftr",
]


@dataclass
class BenchConfig:
    """Full benchmark configuration loaded from YAML."""

    run_name: str = "greenlake_oblique"
    images_dir: Path = Path("images")
    cache_dir: Path = Path("work_cache")
    output_dir: Path = Path("results")

    # Dataset filtering & preprocessing
    recursive_search: bool = True
    subdirs: Optional[List[str]] = None
    max_images: Optional[int] = None
    sample_seed: int = 42
    normalize_16bit: bool = False

    # Spatial pair generation & RTK accuracy
    max_pair_dist_m: float = 150.0
    rtk_accuracy_m: float = 0.03
    control_cam_ratio: float = 0.10
    control_seed: int = 42

    # Camera & pycolmap mapper settings
    camera_mode: str = "SINGLE"
    ba_refine_focal_length: bool = True
    ba_refine_principal_point: bool = False
    ba_refine_extra_params: bool = True

    # Execution & workers
    io_workers: int = 16
    cpu_workers: int = 0  # 0 means os.cpu_count()
    dataloader_workers: int = 0  # 0 is safe cross-platform default (esp. Windows)

    # Visualization & exports
    viz_num_pairs: int = 5
    save_metashape_export: bool = True
    save_plotly_html: bool = True

    # Matchers list (names from sfm_bench.matchers.MATCHER_REGISTRY)
    matchers: List[str] = field(default_factory=lambda: list(DEFAULT_MATCHERS))
    # Optional per-matcher config overrides (e.g., preprocessing.resize_max)
    matcher_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "BenchConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for key in ("images_dir", "cache_dir", "output_dir"):
            if key in raw and raw[key] is not None:
                raw[key] = Path(raw[key])
        valid_fields = {k for k in cls.__dataclass_fields__.keys()}
        unknown = set(raw.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown configuration keys in {path}: {sorted(unknown)}")
        return cls(**raw)

    def resolved_cpu_workers(self) -> int:
        import os

        if self.cpu_workers and self.cpu_workers > 0:
            return self.cpu_workers
        return os.cpu_count() or 4
