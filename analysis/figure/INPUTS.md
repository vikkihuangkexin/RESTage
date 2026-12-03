# Inputs and output layout

These scripts are generic across organs. They do not encode any one dataset's
layout beyond the conventions below:

---

## 1. Output layout

All four scripts write into the same tree, so one `--out-dir` can hold the whole
figure set. Per-dataset panels go into a directory named after the dataset; panels
pooled across datasets sit at the top level.

```
<out-dir>/
├── compliance_shap_dot.svg              Fig 4G, per side (not per dataset)
├── compliance_shap_bar.svg
├── resilience_shap_dot.svg
├── resilience_shap_bar.svg
├── ALL_shap_dot.svg
├── ALL_shap_bar.svg
├── merge_N_corr_violin.pdf              pooled across datasets
├── <dataset>/
│   ├── <dataset>_corr_violin.pdf
│   ├── <dataset>_umap_celltype.pdf
│   ├── <dataset>_umap_ageGroup.pdf
│   ├── <dataset>_<cell>_umap_shap_gene.pdf
│   └── <dataset>_umap_sasp.pdf
└── ...
```

Every per-dataset file starts with the dataset name, so `<dataset>_*` collects one
dataset's panels across scripts, and the dataset directory keeps them together:

| script | file |
|---|---|
| `fig4G_shap_dot_bar.py` | `<side>_shap_{dot,bar}.<fmt>` — top level |
| `cytokine_correlation_violin.R` | `<dataset>/<dataset>_corr_violin.pdf` |
| `umap_shap_gene_expression.R` | `<dataset>/<dataset>_umap_celltype.pdf`, `…_umap_ageGroup.pdf`, `…_<cell>_umap_shap_gene.pdf` |
| `umap_sasp_cell_highlight.R` | `<dataset>/<dataset>_umap_sasp.pdf` |

Fig 4G is the exception: its panels pool every dataset into one matrix, so they
are written once at the top level rather than per dataset.

`--fmt` selects `svg`/`png`/`pdf` for the Fig 4G panels; the R scripts always emit
PDF.

---

## 2. Input conventions

Each script takes a metadata directory holding one CSV per dataset. The header is
what marks a file as a dataset, so unrelated CSVs in the same directory are
ignored. Beyond that, the four scripts read different fields.

### `fig4G_shap_dot_bar.py`

```
<metadata-dir>/<dataset>.csv                      needs a `data_path` column
<metadata-dir>/plot/high_set/inter/<dataset>.csv  column_name, gene, corr
<metadata-dir>/plot/low_set/inter/<dataset>.csv   column_name, gene, corr

<data_path>/shap/result/<model>/<cell>/shap_interaction_FULL.csv
<data_path>/shap/result/<model>/<cell>/shap_input_merge.csv
```

`--high-set` / `--low-set` relocate the interaction tables; each accepts a
directory or a single file path. `--cell-type` names the lineage directory under
`shap/result/<model>/`, default `T`; `Mono`, `Macro` and `Monocytes` all resolve to
`Mono`.

The interaction tables come in two `column_name` dialects:

```
Interaction_<cytokine>_<gene>          most datasets
cytosig_<cytokine>_x_gene_<gene>       seen in some cohort tables
```

`to_interaction_name()` normalises both with `split("_")[1]` and
`split("_")[-1]`. A stricter parser yields empty matrices for one dialect. The
constraint it imposes on any regenerated table: neither the cytokine nor the gene
token may contain an underscore.

`high_set` rows with `corr < 0` become compliance, `low_set` rows with `corr > 0`
become resilience. Asymmetric on purpose: the sign filter is applied to different
tables, not to different signs of one table.

STEP 3 writes the same `sample_id` order to both files. Its set generator checks
the IDs and reorders the feature matrix to match the SHAP matrix before scoring.
Figure 4G reads the resulting paired matrices from the same run.

### How `high_set` and `low_set` are built

These tables are produced by [`04.Organ Compliance Resilience Sets.py`](../../main_code/STEP3.FilteringAttentionMap/04.%20Organ%20Compliance%20Resilience%20Sets.py),
which continues from the paired STEP 3 SHAP and feature matrices and writes the
per-dataset `high_set` and `low_set` interaction tables consumed here.

**Stage 1 — per-interaction scores.** The STEP 3 set generator reads
`shap_interaction_FULL.csv` and `shap_input_merge.csv`, standardises each matrix
column-wise with `StandardScaler`, correlates the two column by column, and
calculates one row per interaction:

| column | meaning |
|---|---|
| `column_name` | `Interaction_<cytokine>_<gene>` |
| `gene` | gene token parsed out of `column_name` |
| `mean_abs` | mean absolute SHAP value of that column — its importance |
| `corr` | column-wise correlation between SHAP values and feature values |

The per-interaction scores are used directly to build the output tables.

`corr` therefore answers a specific question: *for this interaction, do the cells
with a larger feature value also get a larger SHAP attribution, or a smaller one?*
Positive means the attribution grows with the feature; negative means it shrinks.

**Stage 2 — gene-level direction.** The script groups interactions by gene and
counts correlation signs, with a 0.05 default dead zone so near-zero values do
not vote:

```python
positive = (corr >  0.05).sum()      # per gene
negative = (corr < -0.05).sum()      # per gene
Pos_coutri = positive > negative     # gene whose interactions mostly track upward
Neg_coutri = positive < negative     # gene whose interactions mostly track downward
```

Genes where both counts are zero are dropped. This collapses many interactions into
one verdict per gene.

**Stage 3 — cross with marker direction.** The verdict is then crossed with the
marker table's own direction, which supplies which genes are up or down in the
comparison of interest (`p_val <= RESTAGE_MARKER_P`, default `0.1`, split at
`avg_log2FC >= 0` / `<= 0`):

| rule | result | file |
|---|---|---|
| `Pos_coutri` **and** gene in `low_list` | resilience gene | `plot/low_set/inter/<dataset>.csv` |
| `Neg_coutri` **and** gene in `high_list` | compliance gene | `plot/high_set/inter/<dataset>.csv` |

The surviving genes are then expanded back to **all** of their interactions, so a
row in these files can carry either sign of `corr` — the sign was already decided at
the gene level.

The marker table is read as
`<data_path>/<cell>-all_marker_MakerWithFullGene_overlapInteraction.csv`. A
fallback gene table can be supplied with `RESTAGE_GENE_LIST`; its genes populate
both marker lists.

**Output layout.** The STEP 3 script writes
`<output-root>/data_info/plot/{high_set,low_set}/inter/<dataset>.csv`, with
`column_name`, `gene`, `mean_abs`, and `corr`. Metadata CSVs live in
`<output-root>/data_info/<dataset>.csv`; their `data_path` points to
`<output-root>/senescence/<dataset>`. For alternate layouts, the producer accepts
`RESTAGE_SHAP_RESULT_DIR`, `RESTAGE_MARKER_TABLE`, `RESTAGE_GENE_LIST`, and
`RESTAGE_SET_OUTPUT_DIR` overrides.

### `cytokine_correlation_violin.R`

```
<metadata-dir>/<dataset>.csv     needs a `threshold` column
<senescence-root>/<dataset>/<subset>
                                 --subset supplies %s = threshold, default
                                 test_3_1/no_filtered/max_min_index_%s_new/cor_result.txt
```

Correlation tables have `<group>_r` / `<group>_p` column pairs; only the `r`
columns are read. Keeping every column would plot p-values on the same axis.

`--cytokine-list` is an optional two-column whitelist; it applies to the pooled
panel only.

### `umap_shap_gene_expression.R`

```
<metadata-dir>/<dataset>.csv     needs data_path
<data_path>/<--rds-name>         Seurat object with raw counts
<--gene-table>                   wide CSV, one <cell>_half column per cell type
```

Cell types are derived from the `<cell>_half` columns of the gene table, so adding
a cell type is a matter of adding a column. `_full` columns are accepted but not
required; use `--cell-types` to override the derived list.

### `umap_sasp_cell_highlight.R`

```
<metadata-dir>/<dataset>.csv     needs data_path
<data_path>/<--rds-name>         Seurat object with a stored UMAP
```

`--group-by` names the metadata column (default `cluster_id_2`) and `--highlight`
names the level to accent. An absent level stops the run instead of falling back to
a positional colour vector.

---

## 3. Path arguments

Every path is an argument. Each also falls back to an environment variable, so a
batch run need not repeat them; unset and unpassed means the run stops with a
message rather than guessing a location.

| argument | variable |
|---|---|
| `--data-info-dir` | `FIGURE_DATA_INFO_DIR` |
| `--senescence-root` | `FIGURE_SENESCENCE_ROOT` |
| `--gene-table` | `FIGURE_SHAP_GENE_TABLE` |
| `--out-dir` (`cytokine_correlation_violin.R`) | `FIGURE_ORGAN_COR_OUT` |
| `--out-dir` (`umap_shap_gene_expression.R`) | `FIGURE_UMAP_SHAPGEN_OUT` |
| `--out-dir` (`umap_sasp_cell_highlight.R`) | `FIGURE_SASP_UMAP_OUT` |
| `--cytokine-list` | `FIGURE_CYTOKINE_LIST` |

---

## 4. Example files

`examples/` mirrors the output tree, so the naming can be checked without running
anything:

```
examples/
├── compliance_shap_dot.svg
├── compliance_shap_bar.svg
├── resilience_shap_dot.svg
├── resilience_shap_bar.svg
├── ALL_shap_dot.svg
├── ALL_shap_bar.svg
├── merge_N_corr_violin.pdf
├── <dataset>/
│   ├── <dataset>_corr_violin.pdf
│   ├── <dataset>_umap_sasp.pdf
│   ├── <dataset>_umap_celltype.pdf
│   └── <dataset>_<cell>_umap_shap_gene.pdf
└── ...
```

The bundled directory names are concrete instances of `<dataset>`; the pattern is
what matters.

---

## 5. Provenance

Each script is a standalone extraction of a block inside an analysis workspace
script, with paths turned into arguments. The source file is named in the header of
each script. That workspace is separate from this repository and is not modified.

Differences from the source:

- `fig4G_shap_dot_bar.py`: matrices are built once and passed around; the gene
  lists are defined once; missing interaction columns are intersected with what the
  SHAP file contains instead of raising `KeyError`.
- `cytokine_correlation_violin.R`: only the odd (`_r`) columns are read; the pooled
  panel filters the cytokine whitelist on rows, where the names live.
- `umap_shap_gene_expression.R`: cell types come from the gene table rather than a
  hard-coded list, and the gene list is intersected with `rownames(counts)` so
  `FeaturePlot` cannot fail on an unknown feature.
- `umap_sasp_cell_highlight.R`: colours are assigned by level name rather than by
  position in `cols = c("grey", "<accent>")`.
