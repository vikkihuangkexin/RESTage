#!/usr/bin/env python3
"""Build the high/low interaction tables consumed by the bulk module.

main_code/STEP3 writes shap/result/<model>/<lineage>/shap_interaction_FULL.csv.
Its columns are Interaction_<cytokine>_<gene>. This script reproduces the
workspace ranking used to create high_set.csv and low_set.csv:

    mean_abs = mean(abs(SHAP interaction))
    corr = correlation between standardized SHAP values and standardized inputs

The matching input matrix is shap/input/<lineage>/<cytokine>_input.csv. If a
precomputed ranking already exists, pass it with --rank and skip the raw files.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_interaction(name):
    parts = str(name).split("_")
    if len(parts) < 3 or parts[0] != "Interaction":
        return None
    return parts[1], parts[-1]


def rank_from_step3(shap_file, input_dir):
    shap_df = pd.read_csv(shap_file)
    interaction_cols = [c for c in shap_df.columns if parse_interaction(c)]
    if not interaction_cols:
        raise SystemExit(f"No Interaction_<cytokine>_<gene> columns in {shap_file}")

    shap_df = shap_df[interaction_cols]
    input_dir = Path(input_dir)
    pieces = []
    for col in interaction_cols:
        cytokine, _gene = parse_interaction(col)
        candidates = list(input_dir.glob(f"{cytokine}_input.csv"))
        if not candidates:
            raise SystemExit(f"Missing STEP3 input for {cytokine}: {input_dir}/{cytokine}_input.csv")
        feature = pd.read_csv(candidates[0])
        if col not in feature.columns:
            raise SystemExit(f"{candidates[0]} has no column {col}")
        if len(feature) != len(shap_df):
            raise SystemExit(f"Row count differs for {col}: SHAP {len(shap_df)}, input {len(feature)}")
        pieces.append(feature[col].to_numpy(dtype=float))

    inputs = np.column_stack(pieces)
    shap_values = shap_df.to_numpy(dtype=float)
    shap_z = (shap_values - shap_values.mean(axis=0)) / shap_values.std(axis=0)
    input_z = (inputs - inputs.mean(axis=0)) / inputs.std(axis=0)
    corr = np.nanmean(shap_z * input_z, axis=0)
    rank = pd.DataFrame({
        "column_name": interaction_cols,
        "mean_abs": np.mean(np.abs(shap_values), axis=0),
        "gene": [parse_interaction(c)[1] for c in interaction_cols],
        "sasp": [parse_interaction(c)[0] for c in interaction_cols],
        "corr": corr,
    })
    return rank.sort_values("mean_abs", ascending=False)


def split_sets(rank, high_genes, low_genes):
    rank = rank.copy()
    rank["gene"] = rank["gene"].astype(str)
    high = rank[rank["gene"].isin(set(map(str, high_genes)))].copy()
    low = rank[rank["gene"].isin(set(map(str, low_genes)))].copy()
    if high.empty or low.empty:
        raise SystemExit("High or low gene list has no overlap with the STEP3 interactions")
    return high, low


def read_gene_list(path):
    table = pd.read_csv(path)
    column = "Gene" if "Gene" in table.columns else table.columns[0]
    return table[column].dropna().astype(str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shap", help="STEP3 shap_interaction_FULL.csv")
    parser.add_argument("--input-dir", help="STEP3 shap/input/<lineage> directory")
    parser.add_argument("--rank", help="Existing ranking with gene and corr columns")
    parser.add_argument("--high-genes", required=True, help="Genes allowed in the high-response table")
    parser.add_argument("--low-genes", required=True, help="Genes allowed in the low-response table")
    parser.add_argument("--high-out", required=True)
    parser.add_argument("--low-out", required=True)
    args = parser.parse_args()

    if args.rank:
        rank = pd.read_csv(args.rank)
    elif args.shap and args.input_dir:
        rank = rank_from_step3(args.shap, args.input_dir)
    else:
        raise SystemExit("Provide --rank or both --shap and --input-dir")
    if not {"gene", "corr"}.issubset(rank.columns):
        raise SystemExit("Ranking must contain gene and corr columns")

    high, low = split_sets(rank, read_gene_list(args.high_genes), read_gene_list(args.low_genes))
    Path(args.high_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.low_out).parent.mkdir(parents=True, exist_ok=True)
    high.to_csv(args.high_out, index=False)
    low.to_csv(args.low_out, index=False)
    print(f"Wrote high {len(high)} and low {len(low)}")


if __name__ == "__main__":
    main()
