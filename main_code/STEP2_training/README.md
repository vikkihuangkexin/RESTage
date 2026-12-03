# STEP 2 · Training and attention extraction

**RESTage pipeline · Step 2 of 4** —
[STEP 1](../STEP1_preprocess/README.md) · [STEP 2](./README.md) · [STEP 3](../STEP3_attention_filtering/README.md)

Converts the STEP 1 pathway results into supervised tasks, trains the RESTage
multitask Transformer, and exports attention maps. Two questions are modelled:
**is this cell senescent**, and **which genes take part in SASP–T-cell
interaction**. Script-level inputs, steps and outputs are documented at the top
of each file; run the stage with `python run_step2.py`.

| Item | Value |
|---|---|
| Order | `01` → `02` → `03` → `04` |
| Upstream inputs | STEP 1 `seurat.rds`, `cytosig_activity.txt`, `geneset_signature.txt`, `max_min_merge_<label>.txt` |
| Downstream | [STEP 3 · Attention filtering](../STEP3_attention_filtering/README.md) |
| Main outputs | `<organ>.dataset`, `label_ensembl.csv`, `ksplit*/models/`, `att_map/cytokine_fullmap.csv` |

| Script | Role |
|---|---|
| [`01_export_seurat_arrow.R`](./01_export_seurat_arrow.R) | Correlation-based positive/negative genes, loom and metadata export |
| [`02_tokenize_cells.py`](./02_tokenize_cells.py) | Geneformer tokenisation, label merge, 2047-gene cap |
| [`03_train_multitask.py`](./03_train_multitask.py) | 5-fold CV, dual-task training, AUC evaluation |
| [`04_export_attention.py`](./04_export_attention.py) | Forward pass and attention map export |
| [`model.py`](./model.py) | Encoder wiring, virtual CLS, two heads, alpha/beta loss |
| [`run_alpha_beta.py`](./run_alpha_beta.py) | Sequential alpha/beta grid with a `runs.json` manifest |
| `sequence_utils.py`, `cls_tokens.py`, `data_collator.py`, `metadata_utils.py` | Sequence/label alignment, CLS token sets, batch padding, portable run metadata |

## Tasks

1. **Gene level**: SASP cytokines negatively correlated with T-cell activation,
   and their target genes, are positive samples; uncorrelated genes are negative.
2. **Cell level**: `group == "old"` → 1, `group == "youth"` → 0.

## Data layout

```text
<data-root>/
  data_impute/            seurat.rds, seurat_cccFullGene_P.rds, *.impute.loom
  senescence/<organ>/
    SASP_counts.txt, T_cell_counts.txt
    no_filtered/max_min_index_<label>/   cytosig_activity.txt, geneset_signature.txt
    cell_interaction/max_min_merge_<label>.txt
    Training/             pos_P.csv, neg_P.csv, data_information.csv,
                          <organ>.dataset, label_ensembl.csv
```

Hyperparameters (`alpha`, `beta`, epochs, learning rate, batch size, subsample
size, freeze layers, seed, determinism), the pretrained backbone and the result
root come from `config.yaml`. `--metadata-mode full` records absolute paths in
`run_config.json`; the default keeps them relative. Cohort sizes and peak memory
are listed in the top-level README.
