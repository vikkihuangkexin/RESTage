# STEP 3 - Attention filtering and SHAP validation

**RESTage pipeline - Step 3 of 4**

[STEP 1](../STEP1.Preprocess&RidgeRegression/README.md) - [STEP 2](../STEP2.Training/README.md) - [STEP 3](./README.md)

See the [compact workflow example and data-shape map](../../docs/workflow_examples.md#step-3-attention-filtering-and-interaction-validation).

The STEP 2 attention map contains one value per cell, cytokine, and gene.
STEP 3 compresses lineage-specific attention into interpretable edges, keeps
the highest 20% cytokine-gene edges, and fits regression-backed SHAP
attributions for explicit cytokine-by-gene product features. The lineage is
selectable with `RESTAGE_CELL` (default `T`); the upstream inputs must be
generated for that lineage.

| Item | Description |
|---|---|
| Upstream input | STEP 2 `att_map/cytokine_fullmap.csv` plus STEP 1 activity/expression tables |
| Downstream use | Candidate SASP-target edges, gene-importance ranking, and resilience-marker selection |
| Entry scripts | `01` -> `02` -> `03` -> `04` |
| Main outputs | `att_map_<cell>-Cell_Top20InMap.csv`, paired SHAP and feature matrices, `high_set` / `low_set` interaction tables |

---

## Contents

- [Configuration](#configuration)
- [Workflow overview](#workflow-overview)
- [Directory contents](#directory-contents)
- [Dependencies](#dependencies)
- [Quick start](#quick-start)
- [Script details](#script-details)
- [Input/output contract](#inputoutput-contract)

## Configuration

All scripts resolve paths from their own location and are configured with
environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `RESTAGE_ORGAN` | none (required) | Organ/cohort name used in input and output paths |
| `RESTAGE_DATA_ROOT` | `<repository-root>/data_demo` (legacy fallback) | Root for STEP 1 inputs |
| `RESTAGE_OUTPUT_ROOT` | `RESTAGE_DATA_ROOT` | Root for STEP 3 outputs |
| `RESTAGE_ATTENTION_ROOT` | `<repository-root>/outputs` | Root that contains `<organ>/att_map/cytokine_fullmap.csv` (the STEP 2 result root) |
| `RESTAGE_CELL` | `T` | Lineage name; must match the final `<cell_type>` field of the attention columns and the `<cell>_cell_counts.txt` input |
| `RESTAGE_INTER_THRESHOLD` | `15` | Threshold label used in the STEP 1 `max_min_index_*` directory name |

The scripts read the lineage from `RESTAGE_CELL` (default `T`) and the
threshold label from `RESTAGE_INTER_THRESHOLD` (default `15`). A read-only
source/artifact trace confirms that earlier attention aggregation and SHAP
outputs included dataset-specific non-T lineages. Historical
`data_information.csv` stores candidate lineages in columns (some files have a
second-row header), while the old `02` lookups for `cell_type` and `threshold`
do not match that schema. Non-T runs therefore require STEP 1 expression,
activity, and interaction inputs generated for that same lineage; the exact
historical threshold producer is still being traced.

The default `high_set` / `low_set` paths contain the organ but not the lineage,
so run one lineage per output root or set `RESTAGE_SET_OUTPUT_DIR` per lineage.

## Workflow overview

```mermaid
flowchart TD
    A["STEP2: <attention-root>/<organ>/att_map/cytokine_fullmap.csv"] --> B["01.Statistical Interactions.py"]
    B --> C["shap/by_map/full_attn_<cell>_mean_test.csv"]
    B --> D["shap/by_map/att_map_<cell>-Cell_Top20InMap.csv"]
    D --> E["02.Linear SHAP Input.py"]
    I["STEP1: cytosig_activity.txt"] --> E
    J["STEP1: geneset_signature.txt"] --> E
    K["STEP1: <cell>_cell_counts.txt"] --> E
    E --> F["shap/input/<cell>/<cytokine>_input.csv"]
    F --> G["03.Linear SHAP Regression.py"]
    D --> G
    G --> H["shap/result/<model>/<cell>/shap_interaction_FULL.csv + shap_input_merge.csv + explainer.pkl"]
    H --> I["04.Organ Compliance Resilience Sets.py"]
    I --> J["data_info/plot/{high,low}_set/inter/<organ>.csv"]
```

## Directory contents

| File | Purpose |
|---|---|
| [`01.Statistical Interactions.py`](./01.Statistical%20Interactions.py) | Aggregate attention, select the top 20% edges, and write summary tables/figures |
| [`02.Linear SHAP Input.py`](./02.Linear%20SHAP%20Input.py) | Build the SHAP design matrices from STEP 1 inputs and the selected edges |
| [`03.Linear SHAP Regression.py`](./03.Linear%20SHAP%20Regression.py) | Fit LR/RF/SVR/MLP models and write SHAP attributions |
| [`04.Organ Compliance Resilience Sets.py`](./04.Organ%20Compliance%20Resilience%20Sets.py) | Score paired SHAP/features, apply marker direction, and write Fig 4G interaction tables |

## Dependencies

See the project-wide [requirements inventory](../../REQUIREMENTS.md) for Python packages and validation limits.

## Quick start

```bash
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_OUTPUT_ROOT="<output-root>" RESTAGE_ATTENTION_ROOT="<attention-root>" \
RESTAGE_CELL="<cell>" RESTAGE_INTER_THRESHOLD="15" \
  python "<repository-root>/main_code/STEP3.FilteringAttentionMap/01.Statistical Interactions.py"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_OUTPUT_ROOT="<output-root>" RESTAGE_CELL="<cell>" \
  python "<repository-root>/main_code/STEP3.FilteringAttentionMap/02.Linear SHAP Input.py"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_OUTPUT_ROOT="<output-root>" RESTAGE_CELL="<cell>" \
  python "<repository-root>/main_code/STEP3.FilteringAttentionMap/03.Linear SHAP Regression.py"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_OUTPUT_ROOT="<output-root>" \
  python "<repository-root>/main_code/STEP3.FilteringAttentionMap/04.Organ Compliance Resilience Sets.py"
```

Before running, point `RESTAGE_ATTENTION_ROOT` at the STEP 2 result root that
contains `<organ>/att_map/cytokine_fullmap.csv`, and confirm the STEP 1
activation/expression files exist under `<data-root>`.

## Script details

### `01.Statistical Interactions.py`: attention aggregation and top-20% edges

**Purpose**: compress per-cell attention into a cytokine x gene mean matrix,
select the highest-confidence edges, and write summary tables and figures.

**Inputs**

| File | Use |
|---|---|
| `<attention-root>/<organ>/att_map/cytokine_fullmap.csv` | STEP 2 output; one column per cytokine-cell attention vector, one row per gene, with a `gene_name` column |
| `<data-root>/senescence/<organ>/no_filtered/max_min_index_15/cytosig_activity.txt` | Cytokine activity (used later by `02`) |
| `<data-root>/senescence/<organ>/no_filtered/max_min_index_15/geneset_signature.txt` | Activation response (used later by `02`) |
| `<data-root>/senescence/<organ>/<cell>_cell_counts.txt` | Candidate gene expression (used later by `02`) |

**Processing**

1. Read the attention CSV, use `gene_name` as the index, drop the CSV index column,
   coerce attention values to numeric, and remove all-zero genes.
2. Keep columns for the configured lineage (`RESTAGE_CELL`, default `T`) by matching the final
   `<cell_type>` field; the expected column format is
   `<cytokine>-<barcode>-<ID>-<group>-<cell_type>`.
3. Average each cytokine across cells in a NaN-aware way (zeros are excluded from the mean),
   producing a gene x cytokine matrix.
4. Flatten the matrix, sort descending, and keep the top 20% (cytokine, gene) pairs as
   `att_map_<cell>-Cell_Top20InMap.csv` (columns `cy`, `gene`, `Value`).
5. Write per-cytokine gene counts, per-gene hit counts, and summary PNGs.

**Outputs** (all under `<output-root>/senescence/<organ>/shap/by_map/`)

| File | Content |
|---|---|
| `full_attn_<cell>_mean_test.csv` | Mean attention matrix (gene x cytokine) |
| `att_map_<cell>-Cell_Top20InMap.csv` | Top 20% edges |
| `<cell>_gene_interaction_counts_ByMap.csv` | Number of cytokines per gene |
| `<cell>-Cell_top20-gene-num.png`, `<cell>-Cell_top20-geneNum.png` | Distribution figures |

> `att_map_<cell>-Cell_Top20InMap.csv` is both the `03` feature whitelist and the
> final interaction edge table.

---

### `02.Linear SHAP Input.py`: SHAP design matrices

**Purpose**: combine activation, cytokine activity, and selected gene expression
into one CSV per cytokine for the regression step.

**Inputs**: `shap/by_map/att_map_<cell>-Cell_Top20InMap.csv` (from `01`),
`<cell>_cell_counts.txt`, `geneset_signature.txt`, and `cytosig_activity.txt` from STEP 1.

**Processing**

1. Normalize the lineage counts exactly as STEP 1 does (1e5 size factor, `log2(x + 1)`, per-gene centering) and transpose to cells x genes.
2. Intersect cell barcodes across expression, activation, and cytokine activity.
3. For each cytokine in the edge table, build `activate`, `cytosig_<cytokine>`, and one
   `gene_<gene>` column per selected edge; fail with a clear error if a required
   gene, cytokine, or column is missing.

**Output**: `<output-root>/senescence/<organ>/shap/input/<cell>/<cytokine>_input.csv`.

---

### `03.Linear SHAP Regression.py`: SHAP attributions

**Purpose**: fit regression models for lineage activation and attribute predictions to
explicit cytokine-by-gene product features.

**Inputs**: `<output-root>/senescence/<organ>/shap/input/<cell>/*_input.csv` and
`shap/by_map/att_map_<cell>-Cell_Top20InMap.csv`.

**Processing**

1. Read every per-cytokine design matrix, keep `activate` as the response, concatenate
   the predictors, and align the response.
2. Add explicit interaction features: `Interaction_<cy>_<gene> = cytosig_<cy> * gene_<gene>`.
3. `train_test_split(test_size = 0.33, random_state = 42)`.
4. Fit `LR`, `RF`, `SVR` (linear kernel), and `MLP` (100x100, `lbfgs`).
5. Explain the full design matrix and keep the interaction-feature columns.

**Outputs** (per model under `<output-root>/senescence/<organ>/shap/result/<model>/<cell>/`)

| File | Content |
|---|---|
| `shap_interaction_FULL.csv` | SHAP attribution per edge-product feature, indexed by sample id |
| `shap_input_merge.csv` | Matching interaction-feature values with the same sample IDs and column order |
| `explainer.pkl` | Fitted SHAP explainer |

These values are SHAP attributions for explicit product features, not a pairwise
SHAP interaction-value matrix.

### `04.Organ Compliance Resilience Sets.py`: marker-direction interaction tables

**Purpose**: calculate each interaction's feature/SHAP correlation, vote on a
direction per gene, cross that direction with the marker table, and write the
`high_set` and `low_set` tables consumed by Fig 4G.

**Inputs**: the paired `shap_interaction_FULL.csv` and `shap_input_merge.csv` from
`03`, plus `<organ>/<cell>-all_marker_MakerWithFullGene_overlapInteraction.csv`.
The two matrices are joined by sample ID and must contain the same IDs.

**Direction rule**: `Pos_coutri` plus a marker in `low_list` is written to
`low_set` (resilience); `Neg_coutri` plus a marker in `high_list` is written to
`high_set` (compliance). Marker lists use `p_val <= RESTAGE_MARKER_P` and the
sign of `avg_log2FC`.

**Outputs**: `<output-root>/data_info/plot/{high_set,low_set}/inter/<organ>.csv`.
Each table contains `column_name`, `gene`, `mean_abs`, and `corr`.

Path overrides for nonstandard input layouts are `RESTAGE_SHAP_RESULT_DIR`,
`RESTAGE_MARKER_TABLE`, `RESTAGE_GENE_LIST`, and `RESTAGE_SET_OUTPUT_DIR`.

## Input/output contract

| File | Producer | Consumer | Description |
|---|---|---|---|
| `<attention-root>/<organ>/att_map/cytokine_fullmap.csv` | STEP 2 `04` | `01` | Per-cell attention matrix with a `gene_name` column |
| `shap/by_map/full_attn_<cell>_mean_test.csv` | `01` | downstream plotting | Mean attention matrix |
| `shap/by_map/att_map_<cell>-Cell_Top20InMap.csv` | `01` | `02`, `03` | Candidate edges |
| `shap/input/<cell>/<cytokine>_input.csv` | `02` | `03` | SHAP design matrices |
| `shap/result/<model>/<cell>/shap_interaction_FULL.csv` | `03` | `04`, figure module | SHAP attribution per edge |
| `shap/result/<model>/<cell>/shap_input_merge.csv` | `03` | `04`, figure module | Matching interaction-feature values |
| `data_info/plot/{high_set,low_set}/inter/<organ>.csv` | `04` | Figure 4G | Marker-filtered interaction rows and direction scores |

Interface requirements:

- **Column format**: attention columns must follow
  `<cytokine>-<barcode>-<ID>-<group>-<cell_type>`. `01` keeps columns whose
  final field equals `RESTAGE_CELL` (default `T`) and reads the cytokine name
  as the text before the first `-`.
- **Gene identity**: `gene_name` values from the STEP 2 `pos_S` order must match the
  gene symbols in `<cell>_cell_counts.txt`; missing genes stop `02` with an error.
- **Barcodes**: expression, activation, and cytokine activity are joined on their cell
  barcodes, so the same identifier convention must be used upstream.

`03` computes SHAP values for explicit `cytosig_<cytokine> * gene_<gene>` product
features. It is not a pairwise SHAP interaction-value estimator.

---

Previous step: [STEP 2 - Training and attention extraction](../STEP2.Training/README.md)
Return to: [STEP 1 - Preprocessing and signal activity scoring](../STEP1.Preprocess&RidgeRegression/README.md)
