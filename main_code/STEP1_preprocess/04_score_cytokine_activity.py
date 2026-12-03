"""04_score_cytokine_activity.py - CytoSig cytokine activity and activation score.

A CytoSig ridge model estimates a z-score per SASP cytokine in each lineage
cell, and the MY_<CellType>_CELL_ACTIVATION gene set yields an activation
(Proliferation) score for the same cells.

Inputs
    <data-root>/senescence/sasp_matrix.txt
        Cytokine signature centroid matrix (rows = genes, columns = cytokines,
        CytoSig layout). Falls back to <reference-root>/sasp_matrix.txt.
    <data-root>/senescence/<organ>/<cell>_cell_counts.txt
        Lineage counts; <cell> comes from RESTAGE_CELL (default T).
    <data-root>/senescence/<organ>/SASP_counts.txt
        Used to drop cells that are also SASP cells.
    <data-root>/senescence/<organ>/cell_interaction/max_min_merge_<label>.txt
        Restricts scoring to the selected T cells.
    <reference-root>/Tres_<CellType>.kegg
        Activation gene set named MY_<CellType>_CELL_ACTIVATION.

Processing
    1. Align barcodes ('.' vs '-' when needed) and keep the selected cells.
    2. interaction_math._norm(..., centralize=True): scale to 1e5, log2(x + 1),
       then centre per gene.
    3. Cytokine activity: ridge_significance_test(signature, expression,
       alpha = 1e4); keep the t-statistic matrix.
    4. Activation score: build a 0/1 matrix from the activation gene set, add
       the study-bias background, run the ridge test, keep the Proliferation
       row.

Output
    .../no_filtered/max_min_index_<label>/cytosig_activity.txt
        Cytokine activity z-scores (cytokine x cell).
    .../no_filtered/max_min_index_<label>/geneset_signature.txt
        Activation score per lineage cell.
"""
import os
from pathlib import Path

import pandas
import numpy
import interaction_math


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

err_tol = 1e-8
verbose_flag = False
inter_threshold = os.environ.get("RESTAGE_INTER_THRESHOLD", "15").strip() or "15"
cell_type = os.environ.get("RESTAGE_CELL", "T").strip() or "T"
fpath = data_root / "senescence" / organ / "no_filtered" / f"max_min_index_{inter_threshold}"
fpath.mkdir(parents=True, exist_ok=True)
print(fpath)


def resolve_signature_path(data_root, reference_root):
    """Locate the cytokine signature matrix.

    The runtime copy under ``<data-root>/senescence/sasp_matrix.txt`` takes
    precedence; otherwise the bundled ``<reference-root>/sasp_matrix.txt`` is
    used directly, so no manual copy step is required.
    """
    runtime_path = data_root / "senescence" / "sasp_matrix.txt"
    if runtime_path.is_file():
        return runtime_path
    bundled_path = reference_root / "sasp_matrix.txt"
    if bundled_path.is_file():
        print(f"[info] Using bundled SASP signature matrix: {bundled_path}")
        return bundled_path
    raise FileNotFoundError(
        "SASP signature matrix not found. Expected a runtime copy at "
        f"{runtime_path} or the bundled reference at {bundled_path}. "
        "Set RESTAGE_REFERENCE_ROOT to <repository-root>/data_references to "
        "use the bundled matrix."
    )


signature = pandas.read_csv(resolve_signature_path(data_root, reference_root), sep='\t', index_col=0)
cell_counts_path = data_root / "senescence" / organ / f"{cell_type}_cell_counts.txt"
if not cell_counts_path.is_file():
    raise FileNotFoundError(
        f"Lineage expression matrix not found: {cell_counts_path}. "
        "Generate it with the upstream preprocessing step for the requested "
        "RESTAGE_CELL lineage."
    )
t_cell_exp = pandas.read_csv(cell_counts_path, sep="\t", index_col=0)
sasp_cell_exp = pandas.read_csv(data_root / "senescence" / organ / "SASP_counts.txt",
                                sep="\t", index_col=0)
# Exclude cells present in both the T-cell and SASP matrices.
common_cells = t_cell_exp.columns.intersection(sasp_cell_exp.columns)
t_cell_exp = t_cell_exp.drop(columns=common_cells)
chosen_cell = pandas.read_csv(
    data_root / "senescence" / organ / "cell_interaction" /
    f"max_min_merge_{inter_threshold}.txt", sep="\t"
)
if len(t_cell_exp.columns) and "." not in t_cell_exp.columns[0]:
    chosen_cell.columns = chosen_cell.columns.str.replace(".", "-", regex=False)
t_cell_exp_2 = t_cell_exp.loc[:, chosen_cell.columns]
expression = interaction_math._norm(t_cell_exp_2, filter=False, centralize=True)
print(expression.shape)
print(chosen_cell.shape)

def profile_geneset_signature(expression, cell_type):
    signature = []
    kegg_path = reference_root / f'Tres_{cell_type}.kegg'
    if not kegg_path.is_file():
        raise FileNotFoundError(
            f"Activation gene-set table not found: {kegg_path}. "
            "Set RESTAGE_REFERENCE_ROOT to <repository-root>/data_references "
            "or add the lineage-specific Tres_<CellType>.kegg file."
        )
    fin = open(kegg_path)
    for l in fin:
        fields = l.strip().split('\t')

        s = fields[2:]
        signature.append(pandas.Series(numpy.ones(len(s)), index=s, name=fields[0]))
    fin.close()

    signature = pandas.concat(signature, axis=1, join='outer', sort=False)
    signature.fillna(0, inplace=True)

    common = expression.index.intersection(signature.index)
    signature, expression = signature.loc[common], expression.loc[common]

    background = signature.mean(axis=1)
    background.name = 'study bias'

    X = signature.loc[:, [f'MY_{cell_type}_CELL_ACTIVATION']].mean(axis=1)
    X.name = 'Proliferation'

    X = pandas.concat([background, X], axis=1, join='inner')

    result = interaction_math.ridge_significance_test(X, expression, alpha=0, alternative="two-sided", nrand=0,
                                             verbose=verbose_flag)

    return result[2].loc['Proliferation']


def interaction_test(expression, X, y):
    from statsmodels.stats.multitest import multipletests

    signal = X.loc[:, 'pivot']
    failed = []
    merge = []
    for gid, arr in expression.iterrows():
        X.loc[:, 'partner'] = arr
        X.loc[:, 'interaction'] = arr * signal
        # other covariates have no sufficient variation
        if arr.std() < err_tol or X.loc[:, 'interaction'].std() < err_tol: continue
        try:
            y = pandas.DataFrame(y)
            result = interaction_math.ridge_significance_test(X, y, alpha=0, alternative="two-sided", nrand=0,
                                                     flag_normalize=False, verbose=verbose_flag)
        except ArithmeticError:
            failed.append(gid)
            continue
        tvalue = result[2].loc['interaction'].iloc[0]
        pvalue = result[3].loc['interaction'].iloc[0]

        merge.append(pandas.Series([tvalue, pvalue], index=['t', 'p'], name=gid))

    result = pandas.concat(merge, axis=1, join='inner').transpose()
    result['q'] = multipletests(result['p'], method='fdr_bh')[1]

    return result

###############################################################
# compute signaling activity
result_signaling = interaction_math.ridge_significance_test(signature, expression, alpha=1E4, verbose=verbose_flag)
# get the z-scores
result_signaling = result_signaling[2]
result_signaling.to_csv(fpath / "cytosig_activity.txt", sep="\t")
###############################################################
# compute proliferation signature
result_prolifertion = profile_geneset_signature(expression, cell_type)
result_prolifertion.to_csv(fpath / "geneset_signature.txt", sep="\t")