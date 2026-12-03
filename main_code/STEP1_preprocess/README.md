# STEP 1 · Preprocessing and signal activity scoring

**RESTage pipeline · Step 1 of 4** —
[STEP 1](./README.md) · [STEP 2](../STEP2_training/README.md) · [STEP 3](../STEP3_attention_filtering/README.md)

Turns a raw single-cell matrix into the labels, gene evidence and expression
tables STEP 2 consumes: QC and SAVER imputation, SASP-cell identification,
SASP-to-T-cell communication scoring, then CytoSig cytokine and activation
scoring. Each script documents its own inputs, steps and outputs at the top of
the file; run the whole stage with `python run_step1.py`.

| Item | Value |
|---|---|
| Entry | `python run_step1.py` (or `Rscript`/`python` each script in order) |
| Order | `00` → `01` → `02` → `03` → `04` |
| Upstream input | `<data-root>/data_impute/<organ>_ori.rds` |
| Downstream | [STEP 2 · Training](../STEP2_training/README.md) |

| Script | Role |
|---|---|
| [`00_impute_counts.R`](./00_impute_counts.R) | QC and SAVER imputation |
| [`01_identify_sasp_cells.R`](./01_identify_sasp_cells.R) | SEN_Mayo scoring, SASP labels, counts export |
| [`02_score_ligand_receptor.py`](./02_score_ligand_receptor.py) | Per-sample SASP → T communication scores |
| [`03_merge_interaction_scores.R`](./03_merge_interaction_scores.R) | Max-min normalisation, strong-communication selection |
| [`04_score_cytokine_activity.py`](./04_score_cytokine_activity.py) | Cytokine activity and lineage activation scores |
| [`interaction_math.py`](./interaction_math.py) | Normalisation, communication kernel, ridge test |

```mermaid
flowchart LR
    A["<organ>_ori.rds"] --> B["00 QC + SAVER"]
    B --> C["01 SASP labels"]
    C --> D["SASP_counts.txt / T_cell_counts.txt"]
    D --> E["02 per-sample scores"]
    E --> F["03 max_min_merge_15.txt"]
    F --> G["04 cytosig_activity.txt + geneset_signature.txt"]
    C --> H["seurat.rds"]
    H --> S2["STEP 2"]
    G --> S2
```

Paths come from `config.yaml` and reach the scripts as `RESTAGE_ORGAN`,
`RESTAGE_DATA_ROOT`, `RESTAGE_REFERENCE_ROOT`, `RESTAGE_CELL`,
`RESTAGE_INTER_CUTOFF` and `RESTAGE_INTER_THRESHOLD`. Use one data root per
organ, because the `data_impute/` filenames are shared inside a root.
