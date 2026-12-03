#!/usr/bin/env python3
"""Sample-level T fraction, marker-positive fraction, and subset abundance.

One input row is one annotated cell. Required columns are sample, cell_type,
and lineage. A numeric marker column is required only when a marker-positive
fraction is requested.

This module keeps three quantities separate:

    t_fraction = N(T-lineage cells) / N(selected denominator)
    marker_positive_fraction = N(marker > threshold in reference cells)
                               / N(valid reference cells)
    abundance = N(cell_type, lineage) / N(selected denominator)

The analysis materials define marker-positive fraction inside a user-selected
reference population. They do not define a universal T-fraction denominator,
so that choice remains an explicit argument.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


NON_IMMUNE = {
    "nonimmune",
    "non-immune",
    "non immune",
    "unassigned",
    "undetermined",
    "",
    "na",
    "nan",
}


def norm(value: object) -> str:
    return str(value).replace("\u00a0", " ").strip()


def parse_flag(value: object, column: str) -> bool:
    """Accept documented boolean text and finite numeric 0/1.

    Missing or invalid values stop the run. They are not silently false.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise SystemExit(f"{column} contains a missing value")
    try:
        if pd.isna(value):
            raise SystemExit(f"{column} contains a missing value")
    except TypeError:
        pass
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
        raise SystemExit(f"{column} has invalid numeric flag: {value}")
    text = norm(value).lower()
    if text in {"1", "1.0", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "0.0", "false", "f", "no", "n"}:
        return False
    raise SystemExit(f"{column} has invalid flag: {value}")


def prepare_cells(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"sample", "cell_type", "lineage"}.difference(df.columns)
    if missing:
        raise SystemExit("Missing required columns: " + ", ".join(sorted(missing)))
    for column in ("sample", "cell_type", "lineage"):
        df[column] = df[column].map(norm)
    if "patient" in df.columns:
        df["patient"] = df["patient"].map(norm)
    if "is_immune" in df.columns:
        df["is_immune"] = [parse_flag(v, "is_immune") for v in df["is_immune"]]
    else:
        df["is_immune"] = ~df["lineage"].str.lower().isin(NON_IMMUNE)
    if "is_t" in df.columns:
        df["is_t"] = [parse_flag(v, "is_t") for v in df["is_t"]]
    else:
        df["is_t"] = df["lineage"].str.lower().eq("t")
    return df


def load_cells(path: Path) -> pd.DataFrame:
    return prepare_cells(pd.read_csv(path))


def load_cells_frame(df: pd.DataFrame) -> pd.DataFrame:
    return prepare_cells(df.copy())


def patient_of(sub: pd.DataFrame) -> str:
    if "patient" not in sub.columns or sub.empty:
        return ""
    return str(sub["patient"].iloc[0])


def validate_reference(df: pd.DataFrame, reference_types: list[str]) -> None:
    present = set(df["cell_type"])
    missing = [item for item in reference_types if item not in present]
    if missing:
        raise SystemExit(
            "Reference cell types not present in cell_type: " + ", ".join(missing)
        )


def marker_values(sub: pd.DataFrame, marker: str) -> pd.Series:
    values = pd.to_numeric(sub[marker], errors="coerce")
    if values.isna().any():
        bad = int(values.isna().sum())
        raise SystemExit(
            f"Marker column {marker} has {bad} missing or non-numeric values. "
            "Remove or impute them before counting; they are not treated as negative."
        )
    return values


def marker_fraction(df, marker, reference_types, threshold, min_reference_cells):
    if marker not in df.columns:
        raise SystemExit(f"Marker column not found: {marker}")
    validate_reference(df, reference_types)
    rows = []
    for sample, sub in df.groupby("sample", sort=True):
        chosen = sub[sub["cell_type"].isin(reference_types)].copy()
        values = marker_values(chosen, marker) if len(chosen) else pd.Series(dtype=float)
        n_reference = int(len(chosen))
        n_positive = int((values > threshold).sum()) if n_reference else 0
        rows.append(
            {
                "sample": sample,
                "patient": patient_of(sub),
                "marker": marker,
                "reference_cell_types": "|".join(reference_types),
                "n_reference": n_reference,
                "n_marker_positive": n_positive,
                "marker_positive_fraction": (
                    n_positive / n_reference if n_reference else float("nan")
                ),
                "usable": n_reference >= min_reference_cells,
            }
        )
    return pd.DataFrame(rows)


def t_fraction(df, denominator, min_t_cells):
    """T fraction is separate from marker-positive fraction.

    Numerator: is_t cells inside the selected denominator. A T cell marked non-immune is excluded from the immune denominator.
    Denominator choices, which must be selected explicitly:
        immune  immune cells in the sample
        all     all cells in the sample
    A lineage denominator is not offered because the result would be identically
    one for every T-lineage row.
    """
    if denominator not in {"immune", "all"}:
        raise SystemExit("T fraction denominator must be immune or all")
    rows = []
    for sample, sub in df.groupby("sample", sort=True):
        selected = sub if denominator == "all" else sub[sub["is_immune"]]
        n_t = int(selected["is_t"].sum())
        n_denom = int(len(selected))
        rows.append(
            {
                "sample": sample,
                "patient": patient_of(sub),
                "metric": "t_fraction",
                "denominator": denominator,
                "n_t": n_t,
                "n_denominator": n_denom,
                "t_fraction": n_t / n_denom if n_denom else float("nan"),
                "usable": n_t >= min_t_cells,
            }
        )
    return pd.DataFrame(rows)


def subset_abundance(df, denominator):
    immune = df[df["is_immune"]].copy()
    subsets = (
        immune.loc[immune["cell_type"].ne(""), ["cell_type", "lineage"]]
        .drop_duplicates()
        .sort_values(["lineage", "cell_type"])
    )
    rows = []
    for sample, sub in df.groupby("sample", sort=True):
        immune_sub = sub[sub["is_immune"]]
        n_all = int(len(sub))
        n_immune = int(len(immune_sub))
        lineage_n = immune_sub.groupby("lineage").size().to_dict()
        counts = immune_sub.groupby(["cell_type", "lineage"]).size().to_dict()
        for _, item in subsets.iterrows():
            cell_type = item["cell_type"]
            lineage = item["lineage"]
            n_subset = int(counts.get((cell_type, lineage), 0))
            if denominator == "immune":
                denom_n = n_immune
            elif denominator == "all":
                denom_n = n_all
            else:
                denom_n = int(lineage_n.get(lineage, 0))
            rows.append(
                {
                    "sample": sample,
                    "patient": patient_of(sub),
                    "cell_type": cell_type,
                    "lineage": lineage,
                    "denominator": denominator,
                    "n_subset": n_subset,
                    "n_denominator": denom_n,
                    "abundance": n_subset / denom_n if denom_n else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--marker")
    parser.add_argument("--reference-cell-types")
    parser.add_argument(
        "--subgroup-abundance",
        action="store_true",
        help="Calculate subgroup abundance without T-fraction or marker-fraction analysis",
    )
    parser.add_argument("--t-fraction", action="store_true")
    parser.add_argument("--t-denominator", default="immune", choices=["immune", "all"])
    parser.add_argument("--denominator", default="immune", choices=["immune", "all", "lineage"])
    parser.add_argument("--positive-threshold", type=float, default=0.0)
    parser.add_argument("--min-reference-cells", type=int, default=30)
    parser.add_argument("--min-t-cells", type=int, default=30)
    parser.add_argument("--outdir", required=True, type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.t_fraction and not args.marker and not args.subgroup_abundance:
        raise SystemExit("Request --subgroup-abundance, --t-fraction, --marker, or a combination")
    if bool(args.marker) != bool(args.reference_cell_types):
        raise SystemExit("--marker and --reference-cell-types must be supplied together")
    df = load_cells(args.cells)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.t_fraction:
        t_table = t_fraction(df, args.t_denominator, args.min_t_cells)
        t_table.to_csv(args.outdir / "t_fraction.csv", index=False)
    if args.subgroup_abundance or args.marker:
        abundance = subset_abundance(df, args.denominator)
        abundance.to_csv(args.outdir / "subset_abundance.csv", index=False)
    if args.marker:
        reference = [item.strip() for item in args.reference_cell_types.split(",") if item.strip()]
        fractions = marker_fraction(
            df, args.marker, reference, args.positive_threshold, args.min_reference_cells
        )
        merged = abundance.merge(
            fractions[
                [
                    "sample",
                    "marker",
                    "reference_cell_types",
                    "n_reference",
                    "n_marker_positive",
                    "marker_positive_fraction",
                    "usable",
                ]
            ],
            on="sample",
            how="left",
        )
        fractions.to_csv(args.outdir / "marker_fraction.csv", index=False)
        merged.to_csv(args.outdir / "fraction_abundance.csv", index=False)
    print(f"samples: {df['sample'].nunique()}")
    print(f"wrote: {args.outdir}")


if __name__ == "__main__":
    main()
