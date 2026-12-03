"""02_score_ligand_receptor.py - per-sample SASP-to-T ligand-receptor scores.

Inputs
    <data-root>/senescence/<organ>/SASP_counts.txt
    <data-root>/senescence/<organ>/T_cell_counts.txt
        Counts (gene x cell) exported by 01_identify_sasp_cells.R.
    <reference-root>/human_lr_pair.txt
        Tab-delimited ligand-receptor table; columns 2 and 3 hold the symbols.
    interaction_math.cell_communication / interaction_math.phi_exp

Processing
    1. Drop cells labelled both T and SASP from the T matrix.
    2. interaction_math._norm (size factor 1e5, log2(x + 1)).
    3. Split columns by the second underscore-separated barcode field (sample
       id) and keep samples present in both matrices.
    4. For each ligand-in-SASP / receptor-in-T pair, build the exponential
       kernel exp(-(eta/x)^(p*nu)) with eta = nu = p = 1 and score it as
       S = alpha*beta/(alpha + beta).
    5. Sum the pair scores and write one matrix per sample.

Output
    <data-root>/senescence/<organ>/cell_interaction/sample/<sample>.txt
        Rows are SASP barcodes, columns are T barcodes.
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path

import interaction_math
import anndata

repo_root = Path(__file__).resolve().parents[2]
data_root_value = os.environ.get("RESTAGE_DATA_ROOT")
data_root = Path(data_root_value).expanduser() if data_root_value else repo_root / "data_demo"
if not data_root.is_absolute():
    data_root = repo_root / data_root
data_root = data_root.resolve()
reference_root_value = os.environ.get("RESTAGE_REFERENCE_ROOT")
reference_root = Path(reference_root_value).expanduser() if reference_root_value else data_root
if not reference_root.is_absolute():
    reference_root = repo_root / reference_root
reference_root = reference_root.resolve()
organ = os.environ.get("RESTAGE_ORGAN", "")
if not organ:
    raise SystemExit("Set RESTAGE_ORGAN to the input organ/cohort name before running this script.")
senescence_dir = data_root / "senescence" / organ
interaction_dir = senescence_dir / "cell_interaction"

def new_split_subsets(y):
    # split column names by underscore and group columns by the second field (sample id)
    flag_group = [v.split('_')[1] for v in y.columns]
    result = y.groupby(flag_group, axis=1)
    return result

# Create the output folder for per-sample cell interaction results.
out_dir = interaction_dir / "sample"
out_dir.mkdir(parents=True, exist_ok=True)

fpath = out_dir
verbose_flag = False

# read expression matrices for T cells and SASP cells
t_cell_exp = pd.read_csv(senescence_dir / "T_cell_counts.txt", sep="\t", index_col=0)
sasp_cell_exp = pd.read_csv(senescence_dir / "SASP_counts.txt", sep="\t", index_col=0)

# remove overlapping cells (cells labeled both as T and SASP)
common_cells = t_cell_exp.columns.intersection(sasp_cell_exp.columns)
if len(common_cells) > 0:
    t_cell_exp = t_cell_exp.drop(columns=common_cells)

# normalize using the project helper in interaction_math.py
# (assumes interaction_math._norm returns a DataFrame)
t_cell_exp = interaction_math._norm(t_cell_exp, filter=False)
sasp_cell_exp = interaction_math._norm(sasp_cell_exp, filter=False)

# split matrices by sample (group columns by sample id extracted from column names)
t_cell_exp_group = new_split_subsets(t_cell_exp)
sasp_cell_exp_group = new_split_subsets(sasp_cell_exp)

# keep only groups present in both datasets
common_group = set(t_cell_exp_group.groups.keys()).intersection(set(sasp_cell_exp_group.groups.keys()))

# read ligand-receptor pairs (expects file with at least two columns for ligand and receptor)
ligand_and_receptor = pd.read_csv(reference_root / "human_lr_pair.txt", sep="\t", header=None)
ligand_and_receptor_list = ligand_and_receptor.iloc[:, 1:3].copy()
ligand_and_receptor_list.columns = ['ligand', 'receptor']

# compute per-sample cell communication scores
for name in sorted(common_group):
    t_sub = t_cell_exp.loc[:, t_cell_exp_group.get_group(name).columns]
    sasp_sub = sasp_cell_exp.loc[:, sasp_cell_exp_group.get_group(name).columns]

    # convert to AnnData objects with cells as observations
    adata_t = anndata.AnnData(t_sub.T)
    adata_sasp = anndata.AnnData(sasp_sub.T)

    # initialize aggregated score matrix (SASP cells x T cells)
    merge = np.zeros((sasp_sub.shape[1], t_sub.shape[1]), dtype=float)

    # iterate receptor-ligand pairs and sum pairwise scores
    for i in range(ligand_and_receptor_list.shape[0]):
        cytokine = ligand_and_receptor_list.iloc[i:(i + 1), :]

        # check overlap of ligand in sender (sasp_sub) and receptor in receiver (t_sub)
        ligand_gene = cytokine.iloc[0, 0]
        receptor_gene = cytokine.iloc[0, 1]
        ligand_in_sasp = ligand_gene in sasp_sub.index
        receptor_in_t = receptor_gene in t_sub.index

        if ligand_in_sasp and receptor_in_t:
            lr_list = cytokine
            S = interaction_math.cell_communication(adata_t, adata_sasp, lr_list)
            merge = merge + S

    # save aggregated matrix with proper row/column labels
    data = np.array(merge)
    cor_result = pd.DataFrame(data=data, columns=t_sub.columns)
    cor_result.index = sasp_sub.columns
    cor_result.to_csv(fpath / f"{name}.txt", sep="\t")
