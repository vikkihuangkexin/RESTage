# STEP 1 - Preprocessing and signal activity scoring

[STEP 2 - Training](../STEP2.Training/README.md) consumes the expression and
activity outputs from this step. STEP 1 uses R and Python scripts and can be
run independently of the later steps.

## Configuration and inputs

Set `RESTAGE_ORGAN` to the input organ/cohort name. Set `RESTAGE_DATA_ROOT` to
the directory containing the input data and receiving generated files; it
defaults to `<repository-root>/data_demo`. Every script resolves its paths
from its own location, so the caller's current working directory does not
affect file lookup.

Required external inputs:

| Path under `<data-root>` | Used by | Contract |
|---|---|---|
| `data_impute/<organ>_ori.rds` | `00.impute.R` | Raw Seurat object |
| `human_lr_pair.txt` | `02.cell_interaction_2.py` | Tab-delimited table; columns 2 and 3 are ligand and receptor |
| `senescence/sasp_matrix.txt` | `04.activity.py` | Cytokine signature matrix; rows are cytokines and columns are genes |
| `Tres_T.kegg` | `04.activity.py` | T-cell activation gene set in the format read by the script |

The Seurat object and expression tables must include the metadata and gene /
cell identifiers used by the scripts, including age, cell type, and sample
labels. These data files and the analysis dependencies are not bundled here.

## Run order

Run each command with the same organ and data root:

```bash
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  Rscript "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/00.impute.R"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  Rscript "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/01.senescence_cell_identify.R"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  python "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/02.cell_interaction_2.py"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  Rscript "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/03.merge.R"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  python "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/04.activity.py"
```

`<repository-root>` and `<data-root>` may be absolute paths. The organ is
required; there is no cohort default. The communication threshold remains
`0.15` and its output label remains `15`.

## Scripts and outputs

| Script | Purpose | Main outputs under `<data-root>` |
|---|---|---|
| `00.impute.R` | QC, cell filtering, and SAVER imputation | `data_impute/seurat.impute.rds`, `data_impute/impute.txt`, `seurat_QC.rds`, and `QC/` |
| `01.senescence_cell_identify.R` | SASP scoring, cell labels, marker/enrichment analysis, and counts export | `data_impute/seurat.rds`, `senescence/<organ>/SASP_counts.txt`, `senescence/<organ>/T_cell_counts.txt`; additional tables and plots are written under `data_impute/` |
| `02.cell_interaction_2.py` | Per-sample SASP-to-T-cell ligand-receptor scores | `senescence/<organ>/cell_interaction/sample/<sample>.txt` |
| `03.merge.R` | Per-sample max-min normalization and selection of communicating T cells | `senescence/<organ>/cell_interaction/max_min/<sample>.txt` and `max_min_merge_15.txt` |
| `04.activity.py` | CytoSig cytokine activity and T-cell activation scoring | `senescence/<organ>/no_filtered/max_min_index_15/cytosig_activity.txt` and `geneset_signature.txt` |

The main cross-step contract is gene-by-cell tab-delimited counts plus matching
cell identifiers. `02` uses the project's `_norm` helper in `fun_def.py` and
the same normalization parameters as that helper; the communication and
activity formulas are unchanged.

## Dependencies and limitations

- R: Seurat, SAVER, escape, AUCell, MAST, gprofiler2, clusterProfiler,
  org.Hs.eg.db, limma, edgeR, and the packages loaded by the analysis script.
- Python: pandas, NumPy, SciPy, anndata, statsmodels, CytoSig, and the
  `ridge_significance` extension used by the local `fun_def.py`.
- External input files and package versions must be supplied by the user.
  Parsing and syntax checks alone do not validate an end-to-end analysis.
