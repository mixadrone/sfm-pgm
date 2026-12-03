"""Multithreaded DJI XMP-RTK and EXIF GPS extraction and local AEQD projection."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import ExifTags, Image
from pyproj import Transformer
from tqdm.auto import tqdm


@dataclass
class RTKDataset:
    """Extracted camera coordinates in WGS84 and local metric AEQD frame."""

    names: List[str]
    wgs_coords: np.ndarray  # (N, 3): lat, lon, alt
    local_xyz: np.ndarray  # (N, 3): East-like X, North-like Y, Up Z in meters
    sources: List[str]  # "XMP-RTK" or "EXIF-GPS"
    aeqd_proj: str


def _read_single_rtk(
    image_path: Path,
) -> Optional[Tuple[str, float, float, float, str]]:
    with open(image_path, "rb") as f:
        header_bytes = f.read(131072)

    xmp_match = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", header_bytes, re.DOTALL)
    if xmp_match:
        xmp_str = xmp_match.group(0).decode("utf-8", errors="ignore")
        lat_m = re.search(r'drone-dji:GpsLatitude="([+-]?\d+(?:\.\d+)?)"', xmp_str)
        lon_m = re.search(r'drone-dji:GpsLongitude="([+-]?\d+(?:\.\d+)?)"', xmp_str)
        alt_m = re.search(r'drone-dji:AbsoluteAltitude="([+-]?\d+(?:\.\d+)?)"', xmp_str)
        if lat_m and lon_m and alt_m:
            return (
                image_path.name,
                float(lat_m.group(1)),
                float(lon_m.group(1)),
                float(alt_m.group(1)),
                "XMP-RTK",
            )

    with Image.open(image_path) as img:
        exif_data = img._getexif()
    if not exif_data:
        return None

    gps_info = {}
    for tag_id, value in exif_data.items():
        tag = ExifTags.TAGS.get(tag_id, tag_id)
        if tag == "GPSInfo":
            for t in value:
                gps_info[ExifTags.GPSTAGS.get(t, t)] = value[t]

    if not gps_info or "GPSLatitude" not in gps_info:
        return None

    def to_deg(val) -> float:
        d, m, s = [float(x) for x in val]
        return d + m / 60.0 + s / 3600.0

    lat = to_deg(gps_info["GPSLatitude"])
    if gps_info.get("GPSLatitudeRef") == "S":
        lat = -lat
    lon = to_deg(gps_info["GPSLongitude"])
    if gps_info.get("GPSLongitudeRef") == "W":
        lon = -lon
    alt = float(gps_info.get("GPSAltitude", 0.0))
    if gps_info.get("GPSAltitudeRef") == 1:
        alt = -alt

    return image_path.name, lat, lon, alt, "EXIF-GPS"


def build_local_coords(
    local_files: Sequence[Path], io_workers: int = 16
) -> RTKDataset:
    """Read RTK/GPS tags from images and project to local metric AEQD coordinates."""
    valid_names: List[str] = []
    wgs_list: List[Tuple[float, float, float]] = []
    sources: List[str] = []

    with ThreadPoolExecutor(max_workers=io_workers) as ex:
        results = list(
            tqdm(
                ex.map(_read_single_rtk, local_files),
                total=len(local_files),
                desc="Reading RTK/GPS",
                unit="img",
            )
        )

    for res in results:
        if res is not None:
            valid_names.append(res[0])
            wgs_list.append((res[1], res[2], res[3]))
            sources.append(res[4])

    if len(valid_names) < 3:
        raise ValueError(
            f"Found only {len(valid_names)} geotagged images (minimum 3 required)."
        )

    wgs_coords = np.array(wgs_list, dtype=np.float64)
    lat0, lon0, _ = wgs_coords[0]
    aeqd_proj = (
        f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"
    )
    transformer = Transformer.from_crs("EPSG:4979", aeqd_proj, always_xy=True)
    xs, ys, zs = transformer.transform(
        wgs_coords[:, 1], wgs_coords[:, 0], wgs_coords[:, 2]
    )
    local_xyz = np.column_stack([xs, ys, zs])

    n_rtk = sources.count("XMP-RTK")
    n_gps = sources.count("EXIF-GPS")
    print(
        f"[RTK] Coordinates loaded for {len(valid_names)} images "
        f"(XMP-RTK: {n_rtk}, EXIF-GPS: {n_gps})"
    )
    return RTKDataset(
        names=valid_names,
        wgs_coords=wgs_coords,
        local_xyz=local_xyz,
        sources=sources,
        aeqd_proj=aeqd_proj,
    )
