"""Command-line interface for sfm_bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import BenchConfig
from .matchers import list_all_available_matchers
from .runner import run_benchmark


def _cmd_list_matchers() -> int:
    specs = list_all_available_matchers()
    print(f"{'KEY':<24} {'KIND':<12} {'DISPLAY NAME':<32} {'NOTES'}")
    print("-" * 105)
    for s in specs:
        print(f"{s.name:<24} {s.kind:<12} {s.display_name:<32} {s.notes}")
    print(
        "\nTip: Any <extractor>+<matcher> or standalone matcher key from "
        "imcui.hloc.configs is also resolved dynamically."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sfm-bench",
        description="Evaluate image-matching-webui matchers through full pycolmap SfM with RTK metrics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the SfM benchmark from a YAML config")
    p_run.add_argument(
        "-c",
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration (e.g. configs/local.yaml or configs/colab.yaml)",
    )
    p_run.add_argument(
        "-m",
        "--matchers",
        nargs="+",
        default=None,
        help="Optional subset of matcher keys overriding the YAML list",
    )
    p_run.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of images (e.g. --max-images 20 for smoke testing)",
    )
    p_run.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional override for run_name",
    )
    p_run.add_argument(
        "--force",
        action="store_true",
        help="Recompute features, matches, and SfM from scratch ignoring cached outputs",
    )

    sub.add_parser("list-matchers", help="List built-in matchers available in sfm_bench")

    args = parser.parse_args(argv)
    if args.command == "list-matchers":
        return _cmd_list_matchers()

    if args.command == "run":
        cfg = BenchConfig.from_yaml(args.config)
        if args.run_name:
            cfg.run_name = args.run_name
        run_benchmark(
            cfg=cfg,
            only_matchers=args.matchers,
            max_images_override=args.max_images,
            force=args.force,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
