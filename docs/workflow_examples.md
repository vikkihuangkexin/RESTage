# RESTage workflow map and compact examples

This page maps the repository's four core stages and optional analyses. It
shows representative commands and data shapes; it does not bundle cohort data
or reproduce full source code. Dimensions below describe file schemas, not
fixed cohort sizes. Cell and gene counts vary by dataset and preprocessing.
Dependencies for every stage and analysis are collected in the
[project-wide requirements inventory](../REQUIREMENTS.md).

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

The core steps have separate R and Python runtimes and explicit intermediate
files. Run each stage in its own configured environment. Optional analysis
modules extend particular stages; they are not hidden inside one master run.

## STEP 1: preprocessing and signal scoring

**Data flow:** Seurat object (`genes × cells`, with per-cell metadata) → QC and
imputation → SASP/T-cell subsets (`genes × selected cells`) → ligand–receptor
communication (`SASP cells × T cells`, per sample) → selected T-cell barcode
list → cytokine activity (`cytokines × selected T cells`) and activation score
(`one score per selected T cell`).

The metadata carried between operations includes cell barcode, sample/ID, age
or age group, cell type, and SASP label. The exact available columns depend on
the input Seurat object. STEP 2 additionally expects `group`, `ident`, `ID`,
`cluster_id_2` and the ordered positive/negative gene tables.

**Representative outputs/diagnostics:** QC violin and feature-scatter PDFs;
UMAP/cell-type plots; cell-cycle and marker plots; GO/KEGG enrichment outputs;
per-sample communication matrices; `cytosig_activity.txt` and
`geneset_signature.txt`. These are produced by the STEP 1 R and Python scripts;
the README for the stage lists their current filenames.

**Command template:**

```bash
# Use a separate data root for each organ because imputation intermediates
# such as seurat.impute.rds and seurat.rds have shared names inside that root.
export RESTAGE_ORGAN="<organ>"
export RESTAGE_DATA_ROOT="<organ-specific-data-root>"
export RESTAGE_REFERENCE_ROOT="<repository-root>/data_references"
Rscript "main_code/STEP1.Preprocess&RidgeRegression/00.impute.R"
Rscript "main_code/STEP1.Preprocess&RidgeRegression/01.senescence_cell_identify.R"
python "main_code/STEP1.Preprocess&RidgeRegression/02.cell_interaction_2.py"
Rscript "main_code/STEP1.Preprocess&RidgeRegression/03.merge.R"
python "main_code/STEP1.Preprocess&RidgeRegression/04.activity.py"
```

The scripts now resolve paths from their own locations and read the organ and
roots from the listed environment variables. The input must be named
`<organ>_ori.rds`; the remaining STEP 1 and STEP 2 inputs must follow the
contracts in their READMEs. The data root should be dedicated to one organ per
run because intermediate Seurat filenames are shared within it.

## STEP 2: tokenization, training, and attention

**Data flow:** STEP 1 Seurat/loom + positive/negative gene sets → Geneformer
token dataset (one record per cell; up to 2,047 gene tokens plus virtual CLS,
2,048 positions total) → stratified training folds → checkpoints and
cell/gene evaluation → attention table (positive genes by cell/cytokine
columns).

Key fields include barcode, sample/ID, age/group, cell type, SASP label, gene
token IDs, and gene labels. `label_ensembl.csv` has positive and negative
ENSEMBL ID columns; training manifests record alpha/beta and run settings.

**Representative diagnostics:** cell- and gene-level ROC outputs for
classification; checkpoint/configuration files; `cytokine_fullmap.csv` for
downstream filtering. Regression runs produce regression metrics rather than
classification ROC plots.

**Command example:**

```bash
export RESTAGE_ORGAN="<organ>"
Rscript "main_code/STEP2.Training/01.seurat2arrow.R"
python "main_code/STEP2.Training/02.tokenizer.py" \
  --organ "<organ>" --data-root "<data-root>"
python "main_code/STEP2.Training/03.training.py" \
  --organ "<organ>" --data-root "<data-root>" \
  --pretrained-model "<pretrained-geneformer-model>" \
  --alpha 1 --beta 1 --result-root "<result-root>"
python "main_code/STEP2.Training/04.att_map_saving.py" \
  --organ "<organ>" --data-root "<data-root>" \
  --model-dir "<trained-model-dir>" --output-dir "<attention-output>"
```

For a loss-weight grid, use the existing generic `run_alpha_beta.py` with
`--pairs`, `--training-script`, `--output-root`, and optionally `--dry-run`.
STEP 2 `01` currently reads from its legacy `data_demo` layout; make that input
layout available or wait for the path/configuration refactor before expecting
the command block to run unchanged.

## STEP 3: attention filtering and interaction validation

**Data flow:** STEP 2 attention (`genes × cell/cytokine columns`) plus STEP 1
activity/expression → mean attention (`genes × cytokines`) → top-edge table
(`one row per cytokine–gene edge`, columns `cy`, `gene`, `Value`) → SHAP design
table (`cells × [activation, cytokine activity, gene expression features]`)
→ interaction contributions (`cells × candidate edges`).

Metadata needed to align rows includes cell barcode, cytokine, cell type,
threshold and gene symbol. `shap_interaction_FULL.csv` stores the interaction
contribution matrix; retain sample identifiers when needed for downstream
association tests.

**Figures/diagnostics:** the main STEP 3 scripts primarily write tables and a
model explainer. The separate `figure` delivery contains candidate SHAP dot/bar
panels, but its Figure 4G mapping is not yet verified. The ssGSEA/TIMER/CIBERSORT
correlation panels belong to the bulk module and should not be duplicated here.

A source/artifact audit confirms historical attention aggregation and SHAP
outputs covered dataset-specific lineages beyond T. The current checked-in
implementation is T-only, so it removes analyses used in prior results. The
lineage metadata columns are a candidate source for per-dataset selection, but
the producer and schema of non-T expression/activity/activation inputs and the
threshold field still need an upstream contract trace. Do not treat the current
T-only scripts as a complete reproduction of historical STEP 3.

**Command status:** the scripts are configured with environment variables
(`RESTAGE_ORGAN`, `RESTAGE_DATA_ROOT`, `RESTAGE_OUTPUT_ROOT`,
`RESTAGE_ATTENTION_ROOT`) and write under
`<output-root>/senescence/<organ>/shap/`. They do not accept command-line
options:

```bash
export RESTAGE_ORGAN="<organ>"
export RESTAGE_DATA_ROOT="<data-root>"
export RESTAGE_OUTPUT_ROOT="<output-root>"
export RESTAGE_ATTENTION_ROOT="<attention-root>"
python "main_code/STEP3.FilteringAttentionMap/01.Statistical Interactions.py"
python "main_code/STEP3.FilteringAttentionMap/02.Linear SHAP Input.py"
python "main_code/STEP3.FilteringAttentionMap/03.Linear SHAP Regression.py"
```

These scripts require the STEP 2 attention CSV and the STEP 1
activity/expression tables described in the stage README; no end-to-end run is
implied without those inputs.

## STEP 4: single-cell fractions and immune-subgroup abundance

**Data flow:** annotated cell table (one row per cell) → per-sample T-cell
fraction and subgroup counts/fractions → optional marker-positive fraction
merge → point-line plot. Required fields are `sample`, `cell_type`, and
`lineage`; optional `patient`, `is_immune`, `is_t`, and numeric marker columns
add grouping and marker analysis.

For a cell table with *N* rows and *S* unique samples, `t_fraction.csv` has up
to *S* rows; `subset_abundance.csv` has one row per observed sample/subgroup
combination (including zero-filled subsets according to the selected
denominator); `marker_fraction.csv` has up to *S* rows per marker. These are
schema-derived dimensions, not counts from a private study.

**Runnable example:**

```bash
bash "main_code/STEP4.SingleCellTCellFractionAndImmuneSubgroupAbundance/examples/run_fraction_abundance_demo.sh"
```

The included synthetic cell table contains 18 cell records, three samples,
one marker column, and the required annotation fields. The demo writes
`t_fraction.csv`, `marker_fraction.csv`, `subset_abundance.csv`,
`fraction_abundance.csv`, and `demo_pointline.png` into a temporary directory.

## Optional analysis modules

| Module | Extends | Input → output |
|---|---|---|
| `analysis/sasp_reference/` | STEP 1/2 reference preparation | GEO query/cache or local table → normalized SASP/cytokine gene references with source metadata |
| `analysis/bulk_ssgsea_timer_cibersort/` | downstream bulk validation | genes × samples expression + gene sets → ssGSEA scores; imported or optionally computed deconvolution fractions → sample-level correlation tables and plots |
| `analysis/gptcelltype/` | optional annotation before STEP 4 | marker summaries or Seurat RDS + explicit label set → audited subgroup labels; manual/rule fallback is available |
| `main_code/STEP4.SingleCellTCellFractionAndImmuneSubgroupAbundance/` | STEP 4 | annotated cell rows → sample-level T fraction/subgroup abundance and marker-fraction plots |
| `figure/` (candidate delivery under review) | figure assembly | existing analysis tables/matrices → SHAP, UMAP, SASP and correlation plot families; not yet part of the project checkout |

Each module's README and `examples/` directory are the source of its current
commands. Run its demo separately in an environment containing that module's
dependencies.

## Shell orchestration decision

The stages are clear enough to keep as separate commands, and their R/Python
dependencies differ. STEP 1 and STEP 3 now accept environment-variable
configuration; STEP 2 has a dedicated alpha/beta runner; STEP 4 and some
optional modules have isolated demos. A project-wide `run_pipeline.sh` is not
added because the stages still use different runtime environments, pretrained
models and external inputs, and STEP 2's R preparation script retains a legacy
`data_demo` layout. A dispatcher can be reconsidered after those contracts are
uniform and each stage has a verified input preflight and smoke test. It should
only select/order stages, forward configurations, log exit codes, and support
`--steps`/`--dry-run`; it should not install packages, manage credentials, or
blur intermediate-file boundaries.
