"""01_statistical_interactions.py - attention aggregation and top-20% edges.

Compresses the per-cell attention vectors into a cytokine x gene matrix,
selects the highest-confidence edges, and writes the summary tables and
figures that 02 and 03 consume.

Input
    <attention-root>/<organ>/att_map/cytokine_fullmap.csv
        STEP 2 output: one row per gene, a ``gene_name`` column, and one column
        per cytokine-cell attention vector.

Processing
    1. Index the attention CSV by ``gene_name``, coerce values to numeric, and
       drop all-zero genes.
    2. Keep the columns of the configured lineage (RESTAGE_CELL, default T) by
       matching the final field of ``<cytokine>-<barcode>-<ID>-<group>-<cell_type>``.
    3. Average each cytokine across cells with NaN-aware means (zeros are
       excluded), producing a gene x cytokine matrix.
    4. Flatten, sort descending, and keep the top 20% (cytokine, gene) pairs.
    5. Write per-cytokine gene counts, per-gene hit counts, and summary PNGs.

Output (all under <output-root>/senescence/<organ>/shap/by_map/)
    full_attn_<cell>_mean_test.csv             mean attention (gene x cytokine)
    att_map_<cell>-Cell_Top20InMap.csv         top 20% edges (cy, gene, Value)
    <cell>_gene_interaction_counts_ByMap.csv   cytokines per gene
    <cell>-Cell_top20-gene-num.png etc.        distribution figures

``att_map_<cell>-Cell_Top20InMap.csv`` is both the 03 feature whitelist and the
final interaction edge table.
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


repo_root = Path(__file__).resolve().parents[2]
organ = os.environ.get("RESTAGE_ORGAN", "")
if not organ:
    raise SystemExit("Set RESTAGE_ORGAN to the input organ/cohort name before running this script.")

cell_type = os.environ.get("RESTAGE_CELL", "T").strip() or "T"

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
attention_root_value = os.environ.get("RESTAGE_ATTENTION_ROOT")
attention_root = (
    Path(attention_root_value).expanduser()
    if attention_root_value
    else repo_root / "outputs"
)
if not attention_root.is_absolute():
    attention_root = repo_root / attention_root
attention_root = attention_root.resolve()

attention_path = attention_root / organ / "att_map" / "cytokine_fullmap.csv"
output_dir = output_root / "senescence" / organ / "shap" / "by_map"
output_dir.mkdir(parents=True, exist_ok=True)

full_values = pd.read_csv(attention_path)
if "gene_name" not in full_values.columns:
    raise ValueError(f"Expected a 'gene_name' column in the STEP 2 attention map: {attention_path}")

full_values.index = full_values["gene_name"].astype(str)
attention_values = full_values.drop(columns=["gene_name"])
if "Unnamed: 0" in attention_values.columns:
    attention_values = attention_values.drop(columns=["Unnamed: 0"])
attention_values = attention_values.apply(pd.to_numeric, errors="coerce")
attention_values = attention_values.loc[(attention_values.fillna(0) != 0).any(axis=1)]


def select_lineage_columns(values, lineage):
    """Keep columns whose final ``-``-separated field is the lineage name.

    STEP 2 column format: ``<cytokine>-<barcode>-<ID>-<group>-<cell_type>``.
    Matching the final field avoids substring accidents such as ``-T``
    matching ``-Treg``.
    """
    suffix = f"-{lineage}"
    return [
        column
        for column in values.columns
        if column == lineage or column.endswith(suffix)
    ]


lineage_columns = select_lineage_columns(attention_values, cell_type)
if not lineage_columns:
    available = sorted(
        {str(column).rsplit("-", 1)[-1] for column in attention_values.columns}
    )
    raise ValueError(
        f"No attention columns for lineage {cell_type!r} were found in "
        f"{attention_path}. Expected columns ending with '-{cell_type}'; "
        f"available lineages: {available}"
    )
t_cell_attention = attention_values.loc[:, lineage_columns]
cytokines = sorted({column.split("-", 1)[0] for column in t_cell_attention.columns})
mean_attention = pd.DataFrame(index=t_cell_attention.index, columns=cytokines, dtype=float)
for cytokine in cytokines:
    cytokine_map = t_cell_attention.loc[
        :, [column for column in t_cell_attention.columns if column.startswith(f"{cytokine}-")]
    ].replace(0, np.nan)
    mean_attention[cytokine] = cytokine_map.mean(axis=1).fillna(0)

mean_attention.to_csv(output_dir / f"full_attn_{cell_type}_mean_test.csv")
flat_attention = mean_attention.unstack().sort_values(ascending=False)
top_count = int(len(flat_attention) * 0.2)
top_edges = flat_attention.iloc[:top_count].rename("Value").reset_index()
top_edges.columns = ["cy", "gene", "Value"]
top_edges.to_csv(output_dir / f"att_map_{cell_type}-Cell_Top20InMap.csv", index=False)

selected_per_cytokine = top_edges.groupby("cy")["gene"].agg(list)
plt.bar(selected_per_cytokine.index, selected_per_cytokine.map(len))
plt.title(cell_type)
plt.xlabel("cytokine")
plt.ylabel("gene num")
plt.xticks([])
plt.savefig(output_dir / f"{cell_type}-Cell_top20-gene-num.png")
plt.close()

gene_counts = top_edges["gene"].value_counts().sort_values(ascending=False)
gene_counts.rename_axis("gene").rename("interaction_counts").to_csv(
    output_dir / f"{cell_type}_gene_interaction_counts_ByMap.csv"
)

top_genes = gene_counts.head(20)
plt.figure(figsize=(20, 6))
plt.bar(top_genes.index, top_genes.values)
plt.title(cell_type)
plt.xlabel("Gene")
plt.ylabel("gene num")
for index, (gene, count) in enumerate(top_genes.head(15).items()):
    plt.text(index, count, gene, ha="center", va="bottom", rotation=45, fontsize=15)
plt.xticks([])
plt.savefig(output_dir / f"{cell_type}-Cell_top20-geneNum.png")
plt.close()
