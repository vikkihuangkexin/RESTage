# STEP 1 - Preprocessing and signal activity scoring

**RESTage pipeline - Step 1 of 4**

[STEP 1](./README.md) - [STEP 2](../STEP2.Training/README.md) - [STEP 3](../STEP3.FilteringAttentionMap/README.md)

See the [compact workflow example and data-shape map](../../docs/workflow_examples.md#step-1-preprocessing-and-signal-scoring).

STEP 1 starts from a raw single-cell expression matrix and produces the cell
labels, gene evidence, and expression tables used by STEP 2: quality control,
SAVER imputation, SASP-cell identification, SASP-to-T-cell communication
scoring, and CytoSig cytokine/T-cell activation scoring.

| Item | Description |
|---|---|
| Upstream input | Raw Seurat object `<data-root>/data_impute/<organ>_ori.rds` |
| Downstream step | [STEP 2 - Training](../STEP2.Training/README.md) |
| Entry scripts | `00` -> `01` -> `02` -> `03` -> `04` |
| Main outputs | `SASP_counts.txt`, `T_cell_counts.txt`, `max_min_merge_15.txt`, `cytosig_activity.txt`, `geneset_signature.txt` |

---

## Contents

- [Configuration](#configuration)
- [Required inputs](#required-inputs)
- [Workflow overview](#workflow-overview)
- [Directory contents](#directory-contents)
- [Dependencies](#dependencies)
- [Quick start](#quick-start)
- [Script details](#script-details)
- [Input/output contract](#inputoutput-contract)
- [Results passed to STEP 2](#results-passed-to-step-2)
- [Known constraints](#known-constraints)

## Configuration

Every script resolves its paths from its own location, so the caller's current
working directory does not affect file lookup. Configuration is read from
environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `RESTAGE_ORGAN` | none (required) | Organ/cohort name used in input and output paths. There is no built-in cohort default. |
| `RESTAGE_DATA_ROOT` | `<repository-root>/data_demo` | Root for cohort inputs and generated files. |
| `RESTAGE_REFERENCE_ROOT` | `RESTAGE_DATA_ROOT` | Root for shared reference tables (`human_lr_pair.txt`, `Tres_<CellType>.kegg`, `sasp_matrix.txt`). Set it to `<repository-root>/data_references` to use the bundled references. |
| `RESTAGE_CELL` | `T` | Lineage used by `04`: reads `<cell>_cell_counts.txt`, `Tres_<cell>.kegg`, and `MY_<cell>_CELL_ACTIVATION`. |
| `RESTAGE_INTER_THRESHOLD` | `15` | Interaction-threshold label used in `max_min_index_*` / `max_min_merge_*` filenames. |

Use a separate `RESTAGE_DATA_ROOT` for each organ run. Files such as
`data_impute/seurat.impute.rds`, `data_impute/seurat.rds`, and the QC outputs
have shared names within the root and are overwritten by a later organ run.

`<repository-root>`, `<data-root>`, and `<reference-root>` may be absolute
paths. The analytical parameters are unchanged: the SASP score threshold is
the 90th percentile, the interaction threshold is `0.15` (written as `15` in
filenames), and normalization keeps the original size-factor and
log2-plus-centering steps.

## Required inputs

| Path | Used by | Contract |
|---|---|---|
| `<data-root>/data_impute/<organ>_ori.rds` | `00` | Raw Seurat object with `nFeature_RNA`, `nCount_RNA`, and `orig.ident`; an `age` column is required later by `01`. |
| `<reference-root>/human_lr_pair.txt` | `02` | Tab-delimited ligand-receptor table; columns 2 and 3 are ligand and receptor symbols. |
| `<data-root>/senescence/sasp_matrix.txt` | `04` | Cytokine signature matrix in CytoSig centroid layout: rows are genes and columns are cytokines. Bundled at `<reference-root>/sasp_matrix.txt`; `04` falls back to that copy when the runtime path is absent. |
| `<reference-root>/Tres_<CellType>.kegg` | `04` | Activation gene sets named `MY_<CellType>_CELL_ACTIVATION`; bundled under `data_references/` for `T`. |

## Workflow overview

```mermaid
flowchart TD
    A["data_impute/<organ>_ori.rds"] --> B["00.impute.R<br/>QC + SAVER"]
    B --> C["data_impute/seurat.impute.rds"]
    C --> D["01.senescence_cell_identify.R<br/>SASP scoring"]
    D --> E["data_impute/seurat.rds"]
    D --> F["senescence/<organ>/SASP_counts.txt"]
    D --> G["senescence/<organ>/T_cell_counts.txt"]
    LR["human_lr_pair.txt"] --> H["02.cell_interaction_2.py"]
    F --> H
    G --> H
    H --> I["cell_interaction/sample/*.txt"]
    I --> J["03.merge.R"]
    J --> K["cell_interaction/max_min_merge_15.txt"]
    K --> L["04.activity.py"]
    F --> L
    G --> L
    SIG["senescence/sasp_matrix.txt"] --> L
    KEGG["Tres_<CellType>.kegg"] --> L
    L --> M["cytosig_activity.txt"]
    L --> N["geneset_signature.txt"]
    E --> S2["STEP 2"]
    K --> S2
    M --> S2
    N --> S2
```

## Directory contents

| File | Purpose |
|---|---|
| [`00.impute.R`](./00.impute.R) | Quality control and SAVER imputation |
| [`01.senescence_cell_identify.R`](./01.senescence_cell_identify.R) | SASP scoring, marker/enrichment analysis, counts export |
| [`02.cell_interaction_2.py`](./02.cell_interaction_2.py) | Per-sample SASP-to-T ligand-receptor scores |
| [`03.merge.R`](./03.merge.R) | Max-min normalization and strong-communication cell selection |
| [`04.activity.py`](./04.activity.py) | CytoSig cytokine activity and T-cell activation scores |
| [`fun_def.py`](./fun_def.py) | Shared normalization, communication kernel, and ridge-test helpers |

## Dependencies

The scripts use separate R and Python runtimes. See the project-wide [requirements inventory](../../REQUIREMENTS.md) for package lists and validation notes. Install only the packages needed by the scripts you run.

## Quick start

Run each command with the same organ and data root; the examples use neutral
placeholders and no command depends on a hidden working directory:

```bash
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  Rscript "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/00.impute.R"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  Rscript "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/01.senescence_cell_identify.R"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_REFERENCE_ROOT="<reference-root>" \
  python "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/02.cell_interaction_2.py"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
  Rscript "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/03.merge.R"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_REFERENCE_ROOT="<reference-root>" \
  python "<repository-root>/main_code/STEP1.Preprocess&RidgeRegression/04.activity.py"
```

Before running, place `<organ>_ori.rds` in the layout shown above. The
`sasp_matrix.txt` signature matrix is bundled under
`<repository-root>/data_references/`; `04` reads it directly when
`<data-root>/senescence/sasp_matrix.txt` is absent, so no manual copy step is
required as long as `RESTAGE_REFERENCE_ROOT` points at `data_references`. The
repository does not include cohort expression data.

## Script details

### `00.impute.R`: QC and SAVER imputation

**Purpose**: remove low-quality cells and impute dropout-affected counts so
that downstream scoring uses more stable expression values.

**Input**: `<data-root>/data_impute/<organ>_ori.rds`. The script changes to
`<data-root>` internally and then uses `data_impute/<organ>_ori.rds`.

**Processing**

1. Compute `percent.mt` (`^MT-`) and write UMI, gene-count, and mitochondrial
   distribution plots plus quantile summaries.
2. Filter cells: `nFeature_RNA > 200`, `1000 < nCount_RNA < 20000`, `percent.mt < 10`.
3. `SAVER::saver(counts, ncores = 4, size.factor = 1)`; a chunked variant for
   large matrices is kept as comments (`pred.genes` slices + `combine.saver`).
4. Write the imputed matrix and rebuild a Seurat object.

**Outputs**

| File | Content |
|---|---|
| `<data-root>/data_impute/impute.txt` | Imputed expression matrix (gene x cell) |
| `<data-root>/data_impute/seurat.impute.rds` | Imputed Seurat object with the original `meta.data` |
| `<data-root>/seurat_QC.rds` | QC-filtered Seurat object |
| `<data-root>/QC/QC-VlnPlot.pdf`, `QC-gene_frequency.txt`, `QC-FeatureScatter.pdf` | QC tables and figures |

---

### `01.senescence_cell_identify.R`: SASP-cell identification

**Purpose**: score each cell with the `SEN_Mayo` SASP gene set, define the top
10% as SASP cells, validate senescence/cell-cycle/age-group patterns, and
export SASP and T-cell counts.

**Input**: `<data-root>/data_impute/seurat.impute.rds`; metadata must provide
`age`, `cell_type`, `ident`, and `seurat_clusters`.

**Processing**

1. Age groups: `age <= 60` -> `mid`, `age > 60` -> `old` (`meta.data$group`).
2. `escape::enrichIt(obj, groups = 1000, cores = 8)` produces the `SEN_Mayo` AUCell score.
3. Threshold at `quantile(SEN_Mayo, 0.90)`; set `cluster_id_2` to `"SASP cells"` or `"Other"`;
   save `seurat.rds`.
4. Plots and tests: UMAP, cell-type UMAP, `CDKN1A/B`, `CDKN2A/B`, `TGFB1`, `CellCycleScoring`,
   a chi-squared phase test, and SASP/Other proportions by age group.
5. Differential expression: `FindMarkers(test.use = "MAST", only.pos = TRUE, logfc.threshold = 0.2, min.pct = 0.1)`,
   followed by GO/KEGG/Reactome enrichment (`gprofiler2`, `clusterProfiler`).
6. Export counts (the script re-reads `seurat.rds`):
   - `cluster_id_2 == "SASP cells"` -> `SASP_counts.txt`
   - `cell_type == "T"` -> `T_cell_counts.txt`

**Outputs**

| File | Content |
|---|---|
| `<data-root>/data_impute/seurat.rds` | Seurat object with `SEN_Mayo`, `cluster_id_2`, `group`, `Phase` |
| `<data-root>/senescence/<organ>/SASP_counts.txt` | SASP-cell counts (gene x cell) |
| `<data-root>/senescence/<organ>/T_cell_counts.txt` | T-cell counts (gene x cell) |
| `<data-root>/data_impute/txt/`, `csv/`, `*.pdf` | Marker tables, enrichment results, and violin plots |

> `SASP_counts.txt` and `T_cell_counts.txt` are the only expression entry
> points for the downstream Python scripts, so their barcodes must stay
> consistent with the metadata.

---

### `02.cell_interaction_2.py`: ligand-receptor communication

**Purpose**: quantify, per sample, how strongly SASP cells signal to T cells,
producing a SASP x T score matrix.

**Inputs**

- `<data-root>/senescence/<organ>/T_cell_counts.txt` and `SASP_counts.txt`
- `<reference-root>/human_lr_pair.txt` (columns 2 and 3 are ligand and receptor)
- `cell_communication` and `phi_exp` from [`fun_def.py`](./fun_def.py)

**Processing**

1. Drop cells labeled both T and SASP (remove the shared barcodes from the T matrix).
2. Normalize with `fun_def._norm` (size factor 1e5, `log2(x + 1)`).
3. Split columns by the second underscore-separated field (sample id) and keep samples present in both matrices.
4. For each ligand-receptor pair where the ligand is in SASP and the receptor is in T, compute the
   exponential kernel `exp(-(eta/x)^(p*nu))` (defaults `eta = nu = 1, p = 1`) and the
   `S = alpha*beta/(alpha + beta)` score.
5. Sum all ligand-receptor scores and write one matrix per sample.

**Output**: `<data-root>/senescence/<organ>/cell_interaction/sample/<sample>.txt`
(rows = SASP barcodes, columns = T barcodes).

---

### `03.merge.R`: max-min normalization and strong-communication selection

**Purpose**: remove sample-level scale differences and select the T cells that
clearly receive SASP signals; this set becomes STEP 2's modeling population.

**Input**: `<data-root>/senescence/<organ>/cell_interaction/sample/*.txt`

**Processing**

1. Max-min normalize each sample matrix: `(a - min(a)) / (max(a) - min(a))` ->
   `cell_interaction/max_min/<sample>.txt`.
2. Keep T-cell columns whose normalized maximum exceeds `0.15` (`inter_threshold`).
3. Take the union across samples and write `max_min_merge_15.txt`.

**Outputs**

| File | Content |
|---|---|
| `<data-root>/senescence/<organ>/cell_interaction/max_min_merge_15.txt` | Selected T-cell barcodes (STEP 2 `CCC` set) |
| `<data-root>/senescence/<organ>/cell_interaction/max_min/<sample>.txt` | Normalized score matrices |

---

### `04.activity.py`: cytokine activity and activation score

**Purpose**: convert expression into pathway activity. A CytoSig ridge model
estimates a z-score per SASP cytokine in each lineage cell, and
`MY_<CellType>_CELL_ACTIVATION` (`RESTAGE_CELL`, default `T`) yields an
activation (Proliferation) score.

**Inputs**

| File | Description |
|---|---|
| `<data-root>/senescence/sasp_matrix.txt` | Cytokine signature centroid matrix (rows = genes, columns = cytokines, CytoSig layout); falls back to `<reference-root>/sasp_matrix.txt` |
| `<data-root>/senescence/<organ>/<cell>_cell_counts.txt` | Lineage counts; `<cell>` comes from `RESTAGE_CELL` (default `T`) |
| `<data-root>/senescence/<organ>/SASP_counts.txt` | Used to drop cells that are also SASP cells |
| `<data-root>/senescence/<organ>/cell_interaction/max_min_merge_15.txt` | Restricts scoring to selected T cells |
| `<reference-root>/Tres_<CellType>.kegg` | Activation gene set (`MY_<CellType>_CELL_ACTIVATION`) |
| [`fun_def.py`](./fun_def.py) | `_norm`, `ridge_significance_test` |

**Processing**

1. Align barcodes (`.` vs `-` when needed) and keep only the selected lineage cells.
2. `_norm(..., centralize=True)`: scale to 1e5, `log2(x + 1)`, then center per gene.
3. **Cytokine activity**: `ridge_significance_test(signature, expression, alpha = 1e4)`; keep the t-statistic matrix.
4. **Activation score**: build a 0/1 gene-set matrix from the `MY_<CellType>_CELL_ACTIVATION` row, add the
   study-bias background, run the ridge test, and keep the `Proliferation` row.

**Outputs**

| File | Content |
|---|---|
| `<data-root>/senescence/<organ>/no_filtered/max_min_index_15/cytosig_activity.txt` | Cytokine activity z-scores (cytokine x cell) |
| `<data-root>/senescence/<organ>/no_filtered/max_min_index_15/geneset_signature.txt` | Activation score per lineage cell |

---

### `fun_def.py`: shared helpers

| Function | Purpose |
|---|---|
| `_norm` | Library-size normalization (1e5) + `log2(x + 1)`, optional per-gene centering |
| `phi_exp` | Exponential kernel that maps expression to a 0-1 weight |
| `cell_communication` | `alpha*beta/(alpha + beta)` communication score from ligand/receptor weights |
| `ridge_significance_test` | Align genes, standardize, and call `ridge_significance.fit` |
| `interaction_test` | Ridge significance test for gene x signal interaction terms |
| `split_subsets` / `change_index` | Split columns by sample / build unique barcodes |

## Input/output contract

Paths below are relative to the configured roots.

| File | Producer | Consumer | Format / content |
|---|---|---|---|
| `data_impute/<organ>_ori.rds` | external input | `00` | Raw Seurat object |
| `data_impute/seurat.impute.rds` | `00` | `01` | Imputed Seurat object |
| `data_impute/seurat.rds` | `01` | STEP 2 `01` | Adds `SEN_Mayo`, `cluster_id_2`, `group` |
| `senescence/<organ>/SASP_counts.txt`, `T_cell_counts.txt` | `01` | `02`, `04`, STEP 2, STEP 3 | Counts (gene x cell) |
| `senescence/<organ>/cell_interaction/sample/*.txt` | `02` | `03` | SASP x T communication scores |
| `senescence/<organ>/cell_interaction/max_min_merge_15.txt` | `03` | `04`, STEP 2 `01` | Selected T-cell barcodes |
| `.../no_filtered/max_min_index_15/cytosig_activity.txt` | `04` | STEP 2 `01`, STEP 3 | Cytokine x cell activity |
| `.../no_filtered/max_min_index_15/geneset_signature.txt` | `04` | STEP 2 `01`, STEP 3 | Activation score per cell |

## Results passed to STEP 2

```text
RDS (Seurat)  --00--> RDS + TXT (expression)
RDS           --01--> RDS (labels) + TXT (counts, gene x cell)
TXT (counts)  --02--> TXT (SASP x T scores, per sample)
TXT (scores)  --03--> TXT (selected T-cell barcodes)
TXT (barcodes) --04--> TXT (cytokine x cell activity) + TXT (activation score)
```

All cross-language handoff uses tab-delimited text, CSV, or RDS, so column names
and barcode spelling are the interface contract.

## Known constraints

- Cohort expression data, the `CytoSig` package with its local
  `ridge_significance` extension, and the R analysis packages are not bundled.
  `sasp_matrix.txt` is bundled under `data_references/`; `04` falls back to it
  when the runtime copy is missing. Syntax checks do not constitute an
  end-to-end validation.
- `01` requires the `age`, `cell_type`, `ident`, and `seurat_clusters` metadata columns and
  writes most intermediate tables into `<data-root>/data_impute/`; use one data root
  per organ so shared intermediate filenames do not overwrite another run.
- `02` splits samples from the second underscore-separated barcode field and relies on a pandas
  version that supports `groupby(..., axis=1)`.
- `04` selects the `MY_<CellType>_CELL_ACTIVATION` row from `Tres_<CellType>.kegg`, which matches
  the bundled reference tables.

Previous step: none. Next step: [STEP 2 - Dataset construction and model training](../STEP2.Training/README.md).
