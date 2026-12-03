"""02_build_shap_matrix.py - SHAP design matrices.

Combines activation, cytokine activity and the selected gene expression into
one CSV per cytokine for the regression step.

Input
    <output-root>/senescence/<organ>/shap/by_map/
        att_map_<cell>-Cell_Top20InMap.csv (from 01).
    STEP 1 tables under <data-root>/senescence/<organ>/
        <cell>_cell_counts.txt, geneset_signature.txt, cytosig_activity.txt.

Processing
    1. Normalise the lineage counts exactly as STEP 1 does (1e5 size factor,
       log2(x + 1), per-gene centring) and transpose to cells x genes.
    2. Intersect barcodes across expression, activation and cytokine activity.
    3. Per cytokine, emit ``activate``, ``cytosig_<cytokine>`` and one
       ``gene_<gene>`` column per selected edge.

Output
    <output-root>/senescence/<organ>/shap/input/<cell>/<cytokine>_input.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_expression(expression):
    size_factor = 1e5 / expression.sum()
    normalized = expression.mul(size_factor, axis=1)
    normalized = np.log2(normalized + 1)
    return normalized.subtract(normalized.mean(axis=1), axis=0)


repo_root = Path(__file__).resolve().parents[2]
organ = os.environ.get("RESTAGE_ORGAN", "")
if not organ:
    raise SystemExit("Set RESTAGE_ORGAN to the input organ/cohort name before running this script.")

cell_type = os.environ.get("RESTAGE_CELL", "T").strip() or "T"
threshold = os.environ.get("RESTAGE_INTER_THRESHOLD", "15").strip() or "15"

data_root_value = os.environ.get("RESTAGE_DATA_ROOT")
data_root = Path(data_root_value).expanduser() if data_root_value else repo_root / "data_demo"
if not data_root.is_absolute():
    data_root = repo_root / data_root
data_root = data_root.resolve()
output_root_value = os.environ.get("RESTAGE_OUTPUT_ROOT")
output_root = Path(output_root_value).expanduser() if output_root_value else data_root
if not output_root.is_absolute():
    output_root = repo_root / output_root
output_root = output_root.resolve()

senescence_dir = data_root / "senescence" / organ
activity_dir = senescence_dir / "no_filtered" / f"max_min_index_{threshold}"
expression_path = senescence_dir / f"{cell_type}_cell_counts.txt"
edge_path = (
    output_root
    / "senescence"
    / organ
    / "shap"
    / "by_map"
    / f"att_map_{cell_type}-Cell_Top20InMap.csv"
)
input_dir = output_root / "senescence" / organ / "shap" / "input" / cell_type
input_dir.mkdir(parents=True, exist_ok=True)

if not expression_path.is_file():
    raise FileNotFoundError(
        f"Lineage expression matrix not found: {expression_path}. "
        "Set RESTAGE_CELL to the lineage whose upstream counts exist."
    )
if not edge_path.is_file():
    raise FileNotFoundError(
        f"Interaction edge table not found: {edge_path}. Run STEP 3 `01` "
        f"with RESTAGE_CELL={cell_type} first."
    )

expression = pd.read_csv(expression_path, sep="\t", index_col=0)
expression = normalize_expression(expression).T
cell_activation = pd.read_csv(activity_dir / "geneset_signature.txt", sep="\t", index_col=0)
cytokine_activity = pd.read_csv(activity_dir / "cytosig_activity.txt", sep="\t", index_col=0).T
top_edges = pd.read_csv(edge_path)

if "Proliferation" not in cell_activation.columns:
    raise ValueError(f"Expected a 'Proliferation' column in {activity_dir / 'geneset_signature.txt'}")
if not {"cy", "gene"}.issubset(top_edges.columns):
    raise ValueError(f"Expected 'cy' and 'gene' columns in the interaction table: {edge_path}")

sample_ids = expression.index.intersection(cell_activation.index).intersection(cytokine_activity.index)
if sample_ids.empty:
    raise ValueError("No matching sample IDs were found in expression, activation, and cytokine activity inputs.")

for cytokine in top_edges["cy"].dropna().astype(str).unique():
    selected_edges = top_edges.loc[top_edges["cy"].astype(str) == cytokine, "gene"].astype(str)
    missing_genes = selected_edges.loc[~selected_edges.isin(expression.columns)].unique()
    if len(missing_genes):
        raise ValueError(
            f"Genes selected from the attention map are missing from "
            f"{cell_type}-lineage expression: "
            f"{', '.join(missing_genes[:10])}"
        )
    if cytokine not in cytokine_activity.columns:
        raise ValueError(f"Cytokine {cytokine!r} is missing from {activity_dir / 'cytosig_activity.txt'}")

    design = pd.DataFrame(index=sample_ids)
    design["activate"] = cell_activation.loc[sample_ids, "Proliferation"]
    design[f"cytosig_{cytokine}"] = cytokine_activity.loc[sample_ids, cytokine]
    for gene in selected_edges:
        design[f"gene_{gene}"] = expression.loc[sample_ids, gene]

    design.to_csv(input_dir / f"{cytokine}_input.csv")
