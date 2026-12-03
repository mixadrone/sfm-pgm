"""Spatial image pair generation using cKDTree over RTK XY coordinates."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree


def build_spatial_pairs(
    names: Sequence[str],
    local_xyz: np.ndarray,
    max_pair_dist_m: float,
    pairs_path: Path,
) -> List[Tuple[str, str]]:
    """Build all image pairs within horizontal radius max_pair_dist_m and write pairs file."""
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    tree = cKDTree(local_xyz[:, :2])
    pair_indices = sorted(tree.query_pairs(r=max_pair_dist_m))
    pairs: List[Tuple[str, str]] = [(names[i], names[j]) for i, j in pair_indices]
    with open(pairs_path, "w", encoding="utf-8") as f:
        f.writelines(f"{n0} {n1}\n" for n0, n1 in pairs)
    print(f"[Pairs] Generated {len(pairs)} spatial pairs within {max_pair_dist_m:.1f} m -> {pairs_path}")
    return pairs


def read_pairs(pairs_path: Path) -> List[Tuple[str, str]]:
    with open(pairs_path, "r", encoding="utf-8") as f:
        return [tuple(line.strip().split()[:2]) for line in f if line.strip()]  # type: ignore[misc]
