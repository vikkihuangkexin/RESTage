# STEP 3 - Attention filtering and SHAP validation

STEP 3 consumes the attention map from STEP 2 and expression/activity outputs
from STEP 1. It aggregates T-cell attention, selects the highest 20% of
cytokine-gene edges, builds regression inputs, and calculates SHAP
attributions for explicit cytokine-by-gene product features.

## Configuration and inputs

`RESTAGE_ORGAN` is required. `RESTAGE_DATA_ROOT` defaults to
`<repository-root>/data_demo`. `RESTAGE_OUTPUT_ROOT` defaults to the data root
and controls STEP 3 outputs. `RESTAGE_ATTENTION_ROOT` defaults to
`<repository-root>/outputs`; set it to the result root passed to STEP 2 if
attention maps were written elsewhere. All paths are resolved independently
of the caller's current working directory.

Required inputs:

| Path | Producer | Contract |
|---|---|---|
| `<attention-root>/<organ>/att_map/cytokine_fullmap.csv` | STEP 2 `04.att_map_saving.py` | CSV with `gene_name` and one column per cytokine-cell attention vector |
| `<data-root>/senescence/<organ>/T_cell_counts.txt` | STEP 1 | Tab-delimited gene-by-cell counts |
| `<data-root>/senescence/<organ>/no_filtered/max_min_index_15/geneset_signature.txt` | STEP 1 | Cell-level activation values, including `Proliferation` |
| `<data-root>/senescence/<organ>/no_filtered/max_min_index_15/cytosig_activity.txt` | STEP 1 | Cytokine-by-cell activity table |

The workflow analyzes T cells. It does not read `data_information.csv`; the
STEP 1 interaction threshold remains `0.15` (`15` in filenames).

## Run order

```bash
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_OUTPUT_ROOT="<output-root>" RESTAGE_ATTENTION_ROOT="<attention-root>" \
  python "<repository-root>/main_code/STEP3.FilteringAttentionMap/01.Statistical Interactions.py"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_OUTPUT_ROOT="<output-root>" \
  python "<repository-root>/main_code/STEP3.FilteringAttentionMap/02.Linear SHAP Input.py"
RESTAGE_ORGAN="<organ>" RESTAGE_DATA_ROOT="<data-root>" \
RESTAGE_OUTPUT_ROOT="<output-root>" \
  python "<repository-root>/main_code/STEP3.FilteringAttentionMap/03.Linear SHAP Regression.py"
```

`<repository-root>`, `<data-root>`, `<output-root>`, and `<attention-root>`
may be absolute paths. The same organ and output root must be used for all
three scripts.

## Outputs

All outputs are under `<output-root>/senescence/<organ>/shap/`:

| Script | Outputs |
|---|---|
| `01.Statistical Interactions.py` | `by_map/full_attn_T_mean_test.csv`, `by_map/att_map_T-Cell_Top20InMap.csv`, gene-count CSV, and summary PNGs |
| `02.Linear SHAP Input.py` | `input/T/<cytokine>_input.csv`, containing activation, cytokine activity, and selected gene expression by sample |
| `03.Linear SHAP Regression.py` | `result/<model>/T/shap_interaction_FULL.csv` and `explainer.pkl` for LR, RF, SVR, and MLP |

The regression CSV contains SHAP attributions for the explicit
`cytosig_<cytokine> * gene_<gene>` product features, with sample IDs as its
index. It is not a pairwise SHAP interaction-value matrix.

## Dependencies and limitations

- Python: pandas, NumPy, matplotlib, scikit-learn, and SHAP.
- The STEP 2 attention output and STEP 1 data listed above must exist and
  contain matching gene and sample identifiers. Missing required columns,
  genes, cytokines, or shared samples stop the relevant script with an error.
- These scripts can validate syntax and input/output contracts locally, but a
  full regression run requires the external project data and Python
  dependencies. No end-to-end result is implied by the examples.
