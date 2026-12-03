# STEP 3 · Attention filtering and SHAP validation

**RESTage pipeline · Step 3 of 4** —
[STEP 1](../STEP1_preprocess/README.md) · [STEP 2](../STEP2_training/README.md) · [STEP 3](./README.md)

The STEP 2 attention map holds one value per cell, cytokine and gene. STEP 3
compresses lineage attention into interpretable edges, keeps the top 20 %
cytokine–gene pairs, and fits regression-backed SHAP attributions for explicit
cytokine × gene product features. Script-level inputs, steps and outputs are
documented at the top of each file; run the stage with `python run_step3.py`.

| Item | Value |
|---|---|
| Order | `01` → `02` → `03` → `04` |
| Upstream inputs | STEP 2 `att_map/cytokine_fullmap.csv`, STEP 1 activity/expression tables |
| Downstream use | Candidate SASP target edges, gene importance ranking, resilience markers |
| Main outputs | `att_map_<cell>-Cell_Top20InMap.csv`, SHAP and feature matrices, `high_set` / `low_set` |

| Script | Role |
|---|---|
| [`01_statistical_interactions.py`](./01_statistical_interactions.py) | Aggregate attention, select top 20 % edges, write summary tables |
| [`02_build_shap_matrix.py`](./02_build_shap_matrix.py) | Build per-cytokine SHAP design matrices |
| [`03_fit_linear_shap.py`](./03_fit_linear_shap.py) | Fit LR/RF/SVR/MLP and write SHAP attributions |
| [`04_build_resilience_gene_sets.py`](./04_build_resilience_gene_sets.py) | Score paired SHAP/features and write the compliance/resilience tables |

```mermaid
flowchart LR
    A["STEP2 att_map/cytokine_fullmap.csv"] --> B["01 attention aggregation"]
    B --> C["att_map_<cell>-Cell_Top20InMap.csv"]
    D["STEP1 activity + counts"] --> E["02 SHAP design matrices"]
    C --> E
    E --> F["03 SHAP regressions"]
    C --> F
    F --> G["04 compliance / resilience sets"]
```

| Setting | Default | Meaning |
|---|---|---|
| `RESTAGE_ATTENTION_ROOT` | `<repository-root>/outputs` | Root holding `<organ>/att_map/cytokine_fullmap.csv` |
| `RESTAGE_OUTPUT_ROOT` | `RESTAGE_DATA_ROOT` | Root for STEP 3 outputs |
| `RESTAGE_CELL` | `T` | Lineage; must match the `<cell_type>` field of the attention columns |
| `RESTAGE_INTER_THRESHOLD` | `15` | Threshold label in the STEP 1 `max_min_index_*` directory |
| `RESTAGE_SEED` | `42` | Train/test split and stochastic estimators |

`config.yaml` supplies the same values, plus the SHAP model selected by
`RESTAGE_MODEL`. The default `high_set` / `low_set` paths contain the organ but
not the lineage, so run one lineage per output root.
