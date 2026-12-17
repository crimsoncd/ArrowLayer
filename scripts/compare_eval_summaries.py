#!/usr/bin/env python3
"""Summarize and compare evaluation summary.json files."""

import argparse
import json
import os


def summarize(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    with_dir = [row for row in rows if row["has_direction"]]
    align = [row["alpha_axis_alignment"] for row in with_dir if row["alpha_axis_alignment"] is not None]
    return {
        "name": os.path.basename(os.path.dirname(path)),
        "count": len(rows),
        "with_direction": len(with_dir),
        "mean_mse": sum(row["mse_to_gt"] for row in rows) / max(len(rows), 1),
        "mean_iou": sum(row["alpha_iou"] for row in rows) / max(len(rows), 1),
        "mean_axis_alignment": (sum(align) / len(align)) if align else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+")
    args = parser.parse_args()
    for path in args.summaries:
        summary = summarize(path)
        align = summary["mean_axis_alignment"]
        align_text = "n/a" if align is None else f"{align:.3f}"
        print(
            f"{summary['name']}: n={summary['count']} dir={summary['with_direction']} "
            f"mse={summary['mean_mse']:.4f} iou={summary['mean_iou']:.3f} "
            f"axis_align={align_text}"
        )


if __name__ == "__main__":
    main()
