import os
from pathlib import Path

import pandas
import numpy
import CytoSig
import fun_def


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
inter_threshold = "15"
CellType='T'
fpath = data_root / "senescence" / organ / "no_filtered" / f"max_min_index_{inter_threshold}"
fpath.mkdir(parents=True, exist_ok=True)
print(fpath)
# The cytokine signature matrix is a project input.
signature = pandas.read_csv(data_root / "senescence" / "sasp_matrix.txt", sep='\t', index_col=0)
t_cell_exp = pandas.read_csv(data_root / "senescence" / organ / f"{CellType}_cell_counts.txt",
                             sep="\t", index_col=0)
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
expression = fun_def._norm(t_cell_exp_2, filter=False, centralize=True)
print(expression.shape)
print(chosen_cell.shape)

def profile_geneset_signature(expression,CellType):
    signature = []
    fin = open(reference_root / f'Tres_{CellType}.kegg')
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

    X = signature.loc[:, [f'MY_{CellType}_CELL_ACTIVATION']].mean(axis=1)
    X.name = 'Proliferation'

    X = pandas.concat([background, X], axis=1, join='inner')

    result = CytoSig.ridge_significance_test(X, expression, alpha=0, alternative="two-sided", nrand=0,
                                             verbose=verbose_flag)

    return result[2].loc['Proliferation']


def interaction_test(expression, X, y):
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
            result = CytoSig.ridge_significance_test(X, y, alpha=0, alternative="two-sided", nrand=0,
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
result_signaling = fun_def.ridge_significance_test(signature, expression, alpha=1E4, verbose=verbose_flag)
# get the z-scores
result_signaling = result_signaling[2]
result_signaling.to_csv(fpath / "cytosig_activity.txt", sep="\t")
###############################################################
# compute proliferation signature
result_prolifertion = profile_geneset_signature(expression,CellType)
result_prolifertion.to_csv(fpath / "geneset_signature.txt", sep="\t")