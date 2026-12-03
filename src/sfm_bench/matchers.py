"""Registry mapping benchmark matcher names to imcui.hloc extractor/matcher configurations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional


MatcherKind = Literal["sparse", "dense", "xfeat_pair"]


@dataclass(frozen=True)
class MatcherSpec:
    """Specification of a matcher pipeline in imcui.hloc."""

    name: str
    display_name: str
    kind: MatcherKind
    matcher_conf_name: str
    extractor_conf_name: Optional[str] = None
    notes: str = ""


# Built-in curated registry + automatic fallback to any imcui config
BUILTIN_MATCHERS: Dict[str, MatcherSpec] = {
    "aliked+lightglue": MatcherSpec(
        name="aliked+lightglue",
        display_name="ALIKED + LightGlue (Baseline)",
        kind="sparse",
        extractor_conf_name="aliked-n16",
        matcher_conf_name="aliked-lightglue",
        notes="Baseline from hloc-colmap.py (resize_max=1024)",
    ),
    "superpoint+lightglue": MatcherSpec(
        name="superpoint+lightglue",
        display_name="SuperPoint + LightGlue",
        kind="sparse",
        extractor_conf_name="superpoint_inloc",
        matcher_conf_name="superpoint-lightglue",
        notes="SuperPoint (resize_max=1600, aspect preserved) + LightGlue",
    ),
    "disk+lightglue": MatcherSpec(
        name="disk+lightglue",
        display_name="DISK + LightGlue",
        kind="sparse",
        extractor_conf_name="disk",
        matcher_conf_name="disk-lightglue",
        notes="DISK n=5000 (resize_max=1600) + LightGlue",
    ),
    "sift+lightglue": MatcherSpec(
        name="sift+lightglue",
        display_name="SIFT + LightGlue",
        kind="sparse",
        extractor_conf_name="sift",
        matcher_conf_name="sift-lightglue",
        notes="RootSIFT n=5000 + LightGlue (with scale & orientation)",
    ),
    "xfeat": MatcherSpec(
        name="xfeat",
        display_name="XFeat + MNN",
        kind="sparse",
        extractor_conf_name="xfeat",
        matcher_conf_name="NN-mutual",
        notes="Fast sparse XFeat n=5000 (resize_max=1600) + mutual NN",
    ),
    "xfeat+lighterglue": MatcherSpec(
        name="xfeat+lighterglue",
        display_name="XFeat + LighterGlue",
        kind="xfeat_pair",
        extractor_conf_name=None,
        matcher_conf_name="xfeat_lightglue",
        notes="XFeat + LighterGlue (resize_max=1024) aggregated to hloc H5",
    ),
    "xfeat_dense": MatcherSpec(
        name="xfeat_dense",
        display_name="XFeat (Semi-Dense)",
        kind="xfeat_pair",
        extractor_conf_name=None,
        matcher_conf_name="xfeat_dense",
        notes="XFeat semi-dense coarse-to-fine matching aggregated to hloc H5",
    ),
    "loftr": MatcherSpec(
        name="loftr",
        display_name="LoFTR (Outdoor)",
        kind="dense",
        extractor_conf_name=None,
        matcher_conf_name="loftr",
        notes="Detector-free semi-dense LoFTR outdoor via imcui.hloc.match_dense",
    ),
    "loftr_aachen": MatcherSpec(
        name="loftr_aachen",
        display_name="LoFTR (1024px Aspect Preserved)",
        kind="dense",
        extractor_conf_name=None,
        matcher_conf_name="loftr_aachen",
        notes="LoFTR outdoor at resize_max=1024 without forced 640x480 distortion",
    ),
    "eloftr": MatcherSpec(
        name="eloftr",
        display_name="EfficientLoFTR (Outdoor)",
        kind="dense",
        extractor_conf_name=None,
        matcher_conf_name="eloftr",
        notes="EfficientLoFTR outdoor via imcui.hloc.match_dense",
    ),
    # Extra ready-to-enable matchers from imcui
    "dedode": MatcherSpec(
        name="dedode",
        display_name="DeDoDe + Dual-Softmax",
        kind="sparse",
        extractor_conf_name="dedode",
        matcher_conf_name="Dual-Softmax",
    ),
    "superpoint+superglue": MatcherSpec(
        name="superpoint+superglue",
        display_name="SuperPoint + SuperGlue",
        kind="sparse",
        extractor_conf_name="superpoint_inloc",
        matcher_conf_name="superglue",
    ),
    "xoftr": MatcherSpec(
        name="xoftr",
        display_name="XoFTR",
        kind="dense",
        extractor_conf_name=None,
        matcher_conf_name="xoftr",
    ),
    "aspanformer": MatcherSpec(
        name="aspanformer",
        display_name="ASpanFormer",
        kind="dense",
        extractor_conf_name=None,
        matcher_conf_name="aspanformer",
    ),
    "topicfm": MatcherSpec(
        name="topicfm",
        display_name="TopicFM",
        kind="dense",
        extractor_conf_name=None,
        matcher_conf_name="topicfm",
    ),
    "roma": MatcherSpec(
        name="roma",
        display_name="RoMa (Outdoor)",
        kind="xfeat_pair",
        extractor_conf_name=None,
        matcher_conf_name="roma",
    ),
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def resolve_matcher_spec(name: str) -> MatcherSpec:
    """Resolve a matcher key from BUILTIN_MATCHERS or fallback to imcui's app.yaml / confs."""
    key = name.strip()
    if key in BUILTIN_MATCHERS:
        return BUILTIN_MATCHERS[key]

    from imcui.hloc.configs import confs_dict

    ext_confs = confs_dict["extractors"]
    mat_confs = confs_dict["matchers"]

    # Allow "<extractor>+<matcher>" dynamic syntax for any sparse pair in imcui!
    if "+" in key:
        ext_name, mat_name = key.split("+", 1)
        if ext_name in ext_confs and mat_name in mat_confs:
            return MatcherSpec(
                name=key,
                display_name=f"{ext_name} + {mat_name}",
                kind="sparse",
                extractor_conf_name=ext_name,
                matcher_conf_name=mat_name,
                notes="Dynamic sparse combination from imcui.hloc.configs",
            )

    if key in mat_confs:
        mconf = mat_confs[key]
        kind: MatcherKind = "dense" if "max_error" in mconf else "xfeat_pair"
        return MatcherSpec(
            name=key,
            display_name=key,
            kind=kind,
            extractor_conf_name=None,
            matcher_conf_name=key,
            notes="Dynamic standalone matcher from imcui.hloc.configs",
        )

    raise KeyError(
        f"Unknown matcher '{name}'. Run `sfm-bench list-matchers` to see available options."
    )


def list_all_available_matchers() -> List[MatcherSpec]:
    return list(BUILTIN_MATCHERS.values())


def sanitize_matcher_dir_name(name: str) -> str:
    return (
        name.lower()
        .replace("+", "_")
        .replace("(", "_")
        .replace(")", "")
        .replace(" ", "_")
        .replace("/", "_")
    )
