#!/usr/bin/env python3
"""Plot marker-positive fraction against one subset abundance.

One point is one sample. The line is a descriptive least-squares trend.
Labels and colors are CLI arguments.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--cell-type", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title", default="")
    parser.add_argument("--x-label", default="marker-positive fraction")
    parser.add_argument("--y-label", default="proportion of immune cells")
    parser.add_argument("--point-color", default="#5C85AF")
    parser.add_argument("--line-color", default="#EB746A")
    parser.add_argument("--usable-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.table)
    if "marker_positive_fraction" not in df.columns and "fraction" in df.columns:
        df = df.rename(columns={"fraction": "marker_positive_fraction"})
    df = df[df["cell_type"].astype(str).eq(args.cell_type)].copy()
    if args.usable_only and "usable" in df.columns:
        df = df[df["usable"].astype(str).str.lower().isin(["true", "1"])]
    df = df[df["marker_positive_fraction"].notna() & df["abundance"].notna()]
    if df.empty:
        raise SystemExit("No rows left to plot")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    x = df["marker_positive_fraction"].to_numpy(dtype=float)
    y = df["abundance"].to_numpy(dtype=float)
    ax.scatter(x, y, s=46, color=args.point_color, zorder=3)
    if len(df) >= 2 and df["marker_positive_fraction"].nunique() > 1:
        x_mean = x.mean()
        y_mean = y.mean()
        beta = ((x - x_mean) * (y - y_mean)).sum() / ((x - x_mean) ** 2).sum()
        alpha = y_mean - beta * x_mean
        x_line = [x.min(), x.max()]
        ax.plot(
            x_line,
            [alpha + beta * item for item in x_line],
            color=args.line_color,
            lw=2.2,
            zorder=2,
        )
    ax.set_xlabel(args.x_label)
    ax.set_ylabel(args.y_label)
    if args.title:
        ax.set_title(args.title)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"wrote: {args.output}")


if __name__ == "__main__":
    main()
