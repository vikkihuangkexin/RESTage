# RESTage workflow map and compact examples

This page maps the four core stages and the optional analyses: the data shape
handed from one stage to the next, and the commands that produce it.
Dimensions below describe file schemas, not fixed cohort sizes. Dependencies are
collected in the [requirements inventory](../REQUIREMENTS.md), and each stage's
scripts document their own inputs and outputs.

## Core workflow

```mermaid
flowchart LR
  S1["STEP 1<br/>QC, labels, activity"] --> S2["STEP 2<br/>tokenize, train, attention"]
  S2 --> S3["STEP 3<br/>filter interactions, SHAP"]
  S1 --> S3
  S1 --> S4["STEP 4<br/>cell fractions and abundance"]
  S3 --> FIG["Optional figures"]
  S4 --> FIG
```

STEP 1 and the STEP 2 preparation step run in R; tokenisation, training,
attention, SHAP and STEP 4 run in Python. `run_step{1,2,3}.py` read
`config.yaml`, export the values as `RESTAGE_*` variables and call the stage's
scripts in order.

## STEP 1: preprocessing and signal scoring

**Data flow:** Seurat object (`genes × cells`, with per-cell metadata) → QC and
imputation → SASP/T-cell subsets (`genes × selected cells`) → ligand–receptor
communication (`SASP cells × T cells`, per sample) → selected T-cell barcode
list → cytokine activity (`cytokines × selected T cells`) and activation score
(`one score per selected T cell`).

Metadata carried between operations: cell barcode, sample/ID, age or age group,
cell type and SASP label. STEP 2 additionally reads `group`, `ident`, `ID`,
`cluster_id_2` and the ordered positive/negative gene tables.

**Representative outputs:** QC violin and feature-scatter PDFs; UMAP and
cell-type plots; cell-cycle and marker plots; GO/KEGG enrichment tables;
per-sample communication matrices; `cytosig_activity.txt` and
`geneset_signature.txt`.

```bash
python run_step1.py --organ <organ> --data-root <organ-data-root>
# equivalent to running, in order:
Rscript "main_code/STEP1_preprocess/00_impute_counts.R"
Rscript "main_code/STEP1_preprocess/01_identify_sasp_cells.R"
python  "main_code/STEP1_preprocess/02_score_ligand_receptor.py"
Rscript "main_code/STEP1_preprocess/03_merge_interaction_scores.R"
python  "main_code/STEP1_preprocess/04_score_cytokine_activity.py"
```

Use a dedicated data root per organ, because imputation intermediates such as
`seurat.impute.rds` and `seurat.rds` have shared names inside a root. The input
must be named `<organ>_ori.rds`.

## STEP 2: tokenisation, training and attention

**Data flow:** STEP 1 Seurat/loom plus positive/negative gene sets → Geneformer
token dataset (one record per cell; up to 2,047 gene tokens plus the virtual
CLS, 2,048 positions total) → stratified folds → checkpoints and cell/gene
evaluation → attention table (positive genes × cell/cytokine columns).

Key fields: barcode, sample/ID, age/group, cell type, SASP label, gene token IDs
and gene labels. `label_ensembl.csv` holds the positive and negative ENSEMBL ID
columns; `run_config.json` records alpha/beta, the seed and the run settings.

**Representative diagnostics:** cell- and gene-level ROC outputs for
classification, checkpoint and configuration files, and `cytokine_fullmap.csv`
for downstream filtering. `--tasks regression` reports regression metrics in
place of classification ROC plots.

```bash
python run_step2.py --organ <organ> --data-root <organ-data-root> --seed 42
# loss-weight grid over the same data
python "main_code/STEP2_training/run_alpha_beta.py" \
  --training-script "main_code/STEP2_training/03_train_multitask.py" \
  --organ <organ> --pairs 1:1 0.5:1 0.5:2 --output-root runs/<organ>
```

## STEP 3: attention filtering and interaction validation

**Data flow:** STEP 2 attention (`genes × cell/cytokine columns`) plus STEP 1
activity/expression → mean attention (`genes × cytokines`) → top-edge table
(`one row per cytokine–gene edge`, columns `cy`, `gene`, `Value`) → SHAP design
table (`cells × [activation, cytokine activity, gene expression]`) → interaction
contributions (`cells × candidate edges`).

Row alignment uses the cell barcode, cytokine, cell type, threshold label and
gene symbol. `shap_interaction_FULL.csv` stores the interaction contribution
matrix and keeps the sample identifiers for downstream association tests.

The lineage is selected with `RESTAGE_CELL` (default `T`), matching the final
`<cell_type>` field of the STEP 2 attention columns, and the scripts read
`<cell>_cell_counts.txt` plus the configured threshold directory
(`RESTAGE_INTER_THRESHOLD`, default `15`). Fig 4G panels come from
`analysis/figure/plot_shap_dot_bar.py`; the ssGSEA/TIMER/CIBERSORT correlation
panels belong to the bulk module.

```bash
python run_step3.py --organ <organ> --cell T
# equivalent to running, in order:
python "main_code/STEP3_attention_filtering/01_statistical_interactions.py"
python "main_code/STEP3_attention_filtering/02_build_shap_matrix.py"
python "main_code/STEP3_attention_filtering/03_fit_linear_shap.py"
python "main_code/STEP3_attention_filtering/04_build_resilience_gene_sets.py"
```

## STEP 4: single-cell fractions and immune-subgroup abundance

**Data flow:** annotated cell table (one row per cell) → per-sample T-cell
fraction and subgroup counts/fractions → optional marker-positive fraction
merge → point-line plot. Required fields are `sample`, `cell_type` and
`lineage`; optional `patient`, `is_immune`, `is_t` and numeric marker columns
add grouping and marker analysis.

For a cell table with *N* rows and *S* unique samples, `t_fraction.csv` has up to
*S* rows, `subset_abundance.csv` has one row per observed sample/subgroup
combination (zero-filled according to the selected denominator), and
`marker_fraction.csv` has up to *S* rows per marker.

```bash
bash "main_code/STEP4_cell_fraction/examples/run_fraction_abundance_demo.sh"
```

The bundled example cell table has 18 records, three samples, one marker column
and the required annotation fields. The demo writes `t_fraction.csv`,
`marker_fraction.csv`, `subset_abundance.csv`, `fraction_abundance.csv` and
`demo_pointline.png` into a temporary directory.

## Optional analysis modules

| Module | Extends | Input → output |
|---|---|---|
| `analysis/sasp_reference/` | STEP 1/2 reference preparation | GEO query/cache or local table → normalised SASP/cytokine gene references with source metadata |
| `analysis/bulk_immune_profiling/` | downstream bulk validation | genes × samples expression plus gene sets → ssGSEA scores; imported or computed deconvolution fractions → sample-level correlation tables and plots |
| `analysis/gptcelltype/` | annotation before STEP 4 | marker summaries or Seurat RDS plus an explicit label set → audited subgroup labels, with a rule-based fallback |
| `analysis/figure/` | figure assembly | analysis tables and matrices → SHAP, UMAP, SASP and correlation plot families |
| `main_code/STEP4_cell_fraction/` | STEP 4 | annotated cell rows → sample-level T fraction, subgroup abundance and marker-fraction plots |

Each module's README and `examples/` directory hold its exact commands; run its
demo in an environment that contains that module's dependencies.
