#!/usr/bin/env python3
"""
04.Organ Compliance Resilience Sets.py
======================================
Produce the per-organ, per-cell-type compliance / resilience interaction tables
(`high_set` / `low_set`) that the figure scripts consume.

STEP 3 stops at `shap_interaction_FULL.csv`. This script continues from there and
writes the two tables, so they can be regenerated from a STEP 3 run instead of
being copied around.

How a table is built
--------------------
1. **Per-interaction scores.** Read `shap_interaction_FULL.csv` and
   `shap_input_merge.csv`, standardise every column, and correlate the two matrices
   column by column. Each interaction gets

       corr       does its attribution grow with its own feature value?
       mean_abs   how large the attribution is

2. **Gene-level direction.** Group interactions by gene and count the signs of
   `corr`, with a dead zone so near-zero values do not vote:

       positive = count(corr >  +dead_zone)
       negative = count(corr <  -dead_zone)
       Pos_coutri = positive > negative
       Neg_coutri = positive < negative

   Genes where both counts are zero are dropped.

3. **Cross with the marker direction.** The established project rule is:

       Pos_coutri  and gene in low_list   -> resilience gene
       Neg_coutri  and gene in high_list  -> compliance gene

   If the marker table is absent, both lists fall back to `<cell>_list.csv`, and the
   split reduces to the direction verdict alone.

4. **Expand back to interactions.** Every surviving gene contributes all of its
   interaction rows, so a side contains both signs of `corr`; the gene verdict was
   already made in step 2.

The figure then applies the sign filter (`high_set` corr < 0 for compliance,
`low_set` corr > 0 for resilience) and the `|corr|` threshold, which is why keeping
both signs here is correct.

Inputs
------
    <output-root>/senescence/<organ>/shap/result/<model>/<cell>/
        shap_interaction_FULL.csv     cells x interactions, STEP 3 `03`
        shap_input_merge.csv          the matching feature values

    <output-root>/senescence/<organ>/<cell>-all_marker_MakerWithFullGene_overlapInteraction.csv
        marker table with `p_val` and `avg_log2FC`; optional, see step 3.

Outputs
-------
    <output-root>/data_info/plot/high_set/inter/<organ>.csv
    <output-root>/data_info/plot/low_set/inter/<organ>.csv

    columns: column_name, gene, mean_abs, corr

Configuration
-------------
Follows the other STEP 3 scripts:

    RESTAGE_ORGAN         organ/cohort name, required
    RESTAGE_DATA_ROOT     base for inputs, default <repo>/data_demo
    RESTAGE_OUTPUT_ROOT   base for the data_info output, default RESTAGE_DATA_ROOT

Optional:

    RESTAGE_MODEL         default LR
    RESTAGE_CELL          lineage directory, default T
    RESTAGE_DEAD_ZONE     sign dead zone for corr, default 0.05
    RESTAGE_MARKER_P      marker p-value cutoff, default 0.1
    RESTAGE_SHAP_RESULT_DIR  direct override for the paired STEP 3 result folder
    RESTAGE_MARKER_TABLE    direct override for the marker table
    RESTAGE_GENE_LIST       direct override for the fallback gene list
    RESTAGE_SET_OUTPUT_DIR  direct override for the high_set / low_set output root

The default high_set / low_set paths contain the organ but not the lineage, so
run one lineage per output root (or set RESTAGE_SET_OUTPUT_DIR per lineage) to
avoid overwriting results.

Usage
-----
    RESTAGE_ORGAN=<organ> python "04.Organ Compliance Resilience Sets.py"

Requires: pandas, numpy, scikit-learn.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]


def env_path(name, default):
    """Read a path from the environment, resolving relative values at the repo."""
    value = Path(os.environ.get(name, str(default))).expanduser()
    if not value.is_absolute():
        value = REPO_ROOT / value
    return value.resolve()


def env_float(name, default):
    raw = os.environ.get(name, "")
    return float(raw) if raw.strip() else default


def load_matrices(result_dir):
    """Read the SHAP matrix and its matching feature matrix."""
    shap_path = result_dir / "shap_interaction_FULL.csv"
    input_path = result_dir / "shap_input_merge.csv"
    for path in (shap_path, input_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path.name} in {result_dir}. STEP 3 `03` writes the first "
                "file; the second is written alongside it by the same run."
            )

    def read_indexed(path):
        frame = pd.read_csv(path)
        id_col = next((name for name in ("sample_id", "sampleID", "sample", "Unnamed: 0")
                       if name in frame.columns), None)
        if id_col is None:
            raise ValueError(f"{path.name} needs a sample ID column")
        ids = frame[id_col]
        if ids.isna().any():
            raise ValueError(f"{path.name} contains missing sample IDs")
        ids = ids.astype(str).str.strip()
        if ids.eq("").any() or ids.duplicated().any():
            raise ValueError(f"{path.name} contains empty or duplicate sample IDs")
        frame = frame.drop(columns=[id_col])
        frame.index = ids
        return frame

    shap = read_indexed(shap_path)
    features = read_indexed(input_path)
    if set(shap.index) != set(features.index):
        raise ValueError(
            "Sample IDs differ between shap_interaction_FULL.csv and "
            "shap_input_merge.csv. Both files must come from the same STEP 3 run."
        )
    features = features.loc[shap.index]
    shared = [c for c in shap.columns if c in features.columns]
    if not shared:
        raise ValueError(
            "The two matrices share no interaction column; check that the same "
            "interaction set was used for both."
        )
    return shap[shared], features[shared]


def score_interactions(shap, features):
    """
    One row per interaction: `column_name`, `gene`, `mean_abs`, `corr`.

    Standardising each matrix first makes `corr` the column-wise Pearson
    correlation between an interaction's attributions and its own feature values,
    independent of scale.
    """
    columns = list(shap.columns)
    shap_scaled = StandardScaler().fit_transform(shap.values)
    feature_scaled = StandardScaler().fit_transform(features.values)

    left = shap_scaled - shap_scaled.mean(axis=0)
    right = feature_scaled - feature_scaled.mean(axis=0)
    numerator = (left * right).sum(axis=0)
    denominator = np.sqrt((left ** 2).sum(axis=0) * (right ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(denominator > 0, numerator / denominator, np.nan)

    table = pd.DataFrame({
        "column_name": columns,
        "gene": [str(c).split("_")[-1] for c in columns],
        "mean_abs": np.abs(shap.values).mean(axis=0),
        "corr": corr,
    })
    return table.dropna(subset=["corr"]).reset_index(drop=True)


def gene_direction(scores, dead_zone):
    """Count interaction signs per gene; returns a frame with Pos/Neg_coutri."""
    grouped = scores.groupby("gene")["corr"].apply(
        lambda values: pd.Series({
            "positive": int((values > dead_zone).sum()),
            "negative": int((values < -dead_zone).sum()),
        })
    ).unstack().fillna(0)
    grouped = grouped[~((grouped["positive"] == 0) & (grouped["negative"] == 0))]
    grouped["Pos_coutri"] = grouped["positive"] > grouped["negative"]
    grouped["Neg_coutri"] = grouped["positive"] < grouped["negative"]
    return grouped


def load_markers(marker_path, list_path, p_cutoff):
    """
    Return (high_list, low_list, source) from the marker table.

    Falls back to the interaction gene list when the marker table is absent, in
    which case both lists are identical and the split reduces to the direction
    verdict.
    """
    if marker_path.exists():
        markers = pd.read_csv(marker_path, index_col=0)
        for column in ("p_val", "avg_log2FC"):
            if column not in markers.columns:
                raise ValueError(f"{marker_path} is missing the {column!r} column.")
        significant = markers["p_val"] <= p_cutoff
        high = set(markers.index[significant & (markers["avg_log2FC"] >= 0)])
        low = set(markers.index[significant & (markers["avg_log2FC"] <= 0)])
        return high, low, marker_path.name
    if list_path.exists():
        genes = set(pd.read_csv(list_path)["gene"].astype(str))
        return genes, genes, f"{list_path.name} (fallback, both lists identical)"
    raise FileNotFoundError(
        f"Neither {marker_path.name} nor {list_path.name} exists in "
        f"{marker_path.parent}. Run the marker step first, or provide a gene list."
    )


def build_sets(scores, direction, high_genes, low_genes):
    """Expand the selected genes back to all of their interactions."""
    compliance_genes = set(direction.index[direction["Neg_coutri"]]) & high_genes
    resilience_genes = set(direction.index[direction["Pos_coutri"]]) & low_genes
    compliance = scores[scores["gene"].isin(compliance_genes)].copy()
    resilience = scores[scores["gene"].isin(resilience_genes)].copy()
    return compliance, resilience


def describe(name, frame, target):
    """Log the size of one written table."""
    if frame.empty:
        print(f"  {name:9} empty -> {target}")
        return
    negative = int((frame["corr"] < 0).sum())
    positive = int((frame["corr"] > 0).sum())
    print(f"  {name:9} {len(frame):4} rows  {frame['gene'].nunique():3} genes  "
          f"corr<0 {negative:3}  corr>0 {positive:3}")


def main():
    organ = os.environ.get("RESTAGE_ORGAN", "").strip()
    if not organ:
        raise SystemExit(
            "Set RESTAGE_ORGAN to the input organ/cohort name before running this "
            "script."
        )
    model = os.environ.get("RESTAGE_MODEL", "LR").strip() or "LR"
    cell = os.environ.get("RESTAGE_CELL", "T").strip() or "T"
    dead_zone = env_float("RESTAGE_DEAD_ZONE", 0.05)
    marker_p = env_float("RESTAGE_MARKER_P", 0.1)

    data_root = env_path("RESTAGE_DATA_ROOT", REPO_ROOT / "data_demo")
    output_root = env_path("RESTAGE_OUTPUT_ROOT", data_root)

    organ_dir = output_root / "senescence" / organ
    shap_dir = organ_dir / "shap"
    result_dir = env_path(
        "RESTAGE_SHAP_RESULT_DIR", shap_dir / "result" / model / cell)
    marker_path = env_path(
        "RESTAGE_MARKER_TABLE",
        organ_dir / f"{cell}-all_marker_MakerWithFullGene_overlapInteraction.csv")
    list_path = env_path(
        "RESTAGE_GENE_LIST", shap_dir / "result" / model / f"{cell}_list.csv")

    print("== 04.Organ Compliance Resilience Sets.py")
    print(f"   organ        {organ}")
    print(f"   model/cell   {model} / {cell}")
    print(f"   inputs       {result_dir}")

    shap, features = load_matrices(result_dir)
    scores = score_interactions(shap, features)
    print(f"   scored       {len(scores)} interactions, "
          f"{scores['gene'].nunique()} genes")

    direction = gene_direction(scores, dead_zone)
    high_genes, low_genes, marker_source = load_markers(
        marker_path, list_path, marker_p)
    print(f"   markers      {marker_source}: {len(high_genes)} up, "
          f"{len(low_genes)} down")
    print(f"   direction    {int(direction['Pos_coutri'].sum())} genes tracking up, "
          f"{int(direction['Neg_coutri'].sum())} tracking down")

    compliance, resilience = build_sets(scores, direction, high_genes, low_genes)

    plot_dir = env_path(
        "RESTAGE_SET_OUTPUT_DIR", output_root / "data_info" / "plot")
    for side, frame in (("high_set", compliance), ("low_set", resilience)):
        target = plot_dir / side / "inter" / f"{organ}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target)
        describe(side, frame, target)

    if compliance.empty and resilience.empty:
        raise SystemExit(
            "Both tables are empty. Check that the marker table and the interaction "
            "genes overlap."
        )
    print(f"   output       {plot_dir}")


if __name__ == "__main__":
    main()
