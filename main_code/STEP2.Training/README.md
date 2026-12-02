# STEP 2 · Training and Attention Extraction

**RESTage pipeline · Step 2 of 4**

[STEP 1](../STEP1.Preprocess&RidgeRegression/README.md) · [STEP 2](./README.md) · [STEP 3](../STEP3.FilteringAttentionMap/README.md)

See the [compact workflow example and data-shape map](../../docs/workflow_examples.md#step-2-tokenization-training-and-attention).

This step converts the pathway-level results from STEP 1 into supervised learning tasks, trains the RESTage multitask Transformer, and exports attention maps for interpretation. It addresses two questions: **Is this cell senescent?** and **Which genes are involved in SASP–T-cell interactions?**

| Item | Description |
|---|---|
| Upstream inputs | STEP 1 `seurat.rds`, `cytosig_activity.txt`, `geneset_signature.txt`, and `max_min_merge_15.txt` |
| Downstream step | [STEP 3 · Attention filtering and SHAP](../STEP3.FilteringAttentionMap/README.md) |
| Entry scripts | `01` → `02` → `03` → `04` |
| Main outputs | `<organ>.dataset`, `label_ensembl.csv`, `ksplit*/models/pytorch_model.bin`, `cytokine_fullmap.csv` |

---

## Contents

- [Questions addressed by this step](#questions-addressed-by-this-step)
- [Workflow overview](#workflow-overview)
- [Directory contents](#directory-contents)
- [Model architecture](#model-architecture)
- [Dependencies](#dependencies)
- [Quick start](#quick-start)
- [Script details](#script-details)
  - `01.seurat2arrow.R`: build labels and export a loom file
  - `02.tokenizer.py`: Geneformer tokenization
  - `03.training.py`: 5-fold cross-validation and multitask training
  - `04.att_map_saving.py`: extract attention maps
  - `model.py`: RESTage model definition
- [Input/output contract](#inputoutput-contract)
- [Common issues](#common-issues)

## Questions addressed by this step

STEP 1 produces pathway-level activity, activation, and communication metrics, but these are not yet supervised labels. STEP 2 does three things:

1. **Define the gene-level task**: SASP cytokines negatively correlated with T-cell activation and their target genes are positive samples; genes uncorrelated with cytokines are negative samples.
2. **Define the cell-level task**: `group == "old"` → 1 and `group == "mid"` → 0.
3. **Train and interpret the model**: attach two classification heads to one encoder and perform 5-fold cross-validation. After training, extract attention from the sixth layer to obtain a “cytokine → gene” attention matrix.

## Workflow overview

```mermaid
flowchart TD
    A["STEP1: seurat.rds"] --> B["01.seurat2arrow.R"]
    C["STEP1: cytosig_activity.txt"] --> B
    D["STEP1: geneset_signature.txt"] --> B
    E["cytokine_list.txt + cytokine/*.csv"] --> B
    F["STEP1: max_min_merge_15.txt"] --> B
    B --> G["Training/pos_P.csv"]
    B --> H["Training/neg_P.csv"]
    B --> I["Training/data_information.csv"]
    B --> J["seurat_cccFullGene_P.rds + loom"]
    G --> K["02.tokenizer.py"]
    H --> K
    J --> K
    K --> L["Training/<organ>.dataset"]
    K --> M["Training/label_ensembl.csv"]
    L --> N["03.training.py"]
    M --> N
    N --> O["ksplitN/models/pytorch_model.bin"]
    N --> P["AUC curves and metrics"]
    O --> Q["04.att_map_saving.py"]
    L --> Q
    P --> S3["STEP 3"]
    Q --> R["outputs/<organ>/att_map/cytokine_fullmap.csv"]
    R --> S3
```

## Directory contents

| File | Purpose |
|---|---|
| [`01.seurat2arrow.R`](./01.seurat2arrow.R) | Select positive and negative genes by correlation; build a loom file and metadata |
| [`02.tokenizer.py`](./02.tokenizer.py) | Convert loom to a Hugging Face Dataset and merge label files |
| [`03.training.py`](./03.training.py) | 5-fold cross-validation, dual-task training, and AUC evaluation |
| [`04.att_map_saving.py`](./04.att_map_saving.py) | Run a forward pass and extract attention maps |
| [`model.py`](./model.py) | RESTage model definition (virtual CLS, alpha/beta loss) |
| [`run_alpha_beta.py`](./run_alpha_beta.py) | Sequential alpha/beta loss-weight runner with dry-run and manifests |
| [`sequence_utils.py`](./sequence_utils.py) | 2048/2047 sequence handling and gene/cell label alignment |
| [`cls_tokens.py`](./cls_tokens.py) | Shared derivation of the CLS gene/SASP token sets |
| [`data_collator.py`](./data_collator.py) | Pads nested `(gene, cell)` labels consistently |
| [`tests/`](./tests/) | Focused unit tests for CLS, truncation, reload and the runner |

## Model architecture

- **Backbone**: the pretrained Geneformer BERT (6 encoder layers, 4 attention heads, hidden size 256; see the pretrained `config.json` for the actual configuration).
- **Virtual CLS token**: one learned vector is prepended at position 0 through `inputs_embeds`. It does **not** consume a Geneformer token id and does **not** grow the pretrained vocabulary.
  - The sequence holds at most **2048 total positions**, so at most **2047 gene tokens**; `02.tokenizer.py` and the training scripts cap gene tokens at 2047 and update `length` before labels are created.
  - Initialization: `CLS_initial = 0.5 * (mean(pretrained gene-token embeddings) + mean(pretrained SASP/cytokine-token embeddings))`. The gene mean uses every non-special gene in the Geneformer vocabulary; special tokens such as `<pad>` and `<mask>` are excluded. The SASP ids come from the first `cy_num` ENSEMBL entries of `pos_P.csv`, preserving the ordering written by `01.seurat2arrow.R`.
  - Older fine-tuned checkpoints have no `cls_token_embedding`; those load with a warning and the CLS vector is initialized from the documented formula. **Results based on the CLS require retraining.**
- **Two heads**:
  - `classifier`: classifies gene positions `1:` (the virtual CLS is dropped), so logits match the unchanged per-gene labels;
  - `classifier_cell`: classifies the pooled position-0 representation (the virtual CLS).
- **Loss**: `loss = alpha * loss_cell + beta * loss_gene`; defaults `alpha = beta = 1` reproduce the previous `loss_cell + loss_gene` behavior. Both values are CLI options and are recorded in `run_config.json` and in the output directory name.
- **Return value**: `{'loss', 'cls': SequenceClassifierOutput, 'token': TokenClassifierOutput}`. Attention tensors include a CLS row/column; `strip_cls_from_attentions` removes it before gene-by-gene mapping.

## Alpha/beta runs and checkpoint compatibility

Run a loss-weight grid sequentially with the generic runner. It forwards every pair to `03.training.py`, keeps one result directory per pair, streams logs, writes a `runs.json` manifest, and exits nonzero if any job fails.

```bash
python "main_code/STEP2.Training/run_alpha_beta.py" \
  --training-script "main_code/STEP2.Training/03.training.py" \
  --organ "<organ>" \
  --pairs 1:1 0.5:1 0.5:2 \
  --output-root "runs/<organ>"

# Inspect the exact commands without starting training:
python "main_code/STEP2.Training/run_alpha_beta.py" \
  --training-script "main_code/STEP2.Training/03.training.py" \
  --organ "<organ>" --pairs 1:1 0.5:2 --output-root "runs/<organ>" --dry-run
```

By default the runner records portable metadata: interpreter basenames and paths relative to `--output-root`/the working directory, never absolute caller mounts. Use `--metadata-mode full` when the exact local paths are required.

Both training and attention extraction accept `--data-root`, `--pretrained-model`/`--model-dir`, `--result-root`/`--output-dir`, and the usual hyperparameters; no cohort list, GPU number, username, or server name is hard-coded. Select a GPU with `CUDA_VISIBLE_DEVICES` or the runner's `--cuda-visible-devices`.

`03.training.py` also accepts `--metadata-mode portable|full` for `run_config.json` (portable by default: relative paths/basenames only). With `--tasks regression`, fractional cell targets are preserved by label building, padding and the MSE loss instead of being truncated to integers.


## Dependencies

STEP 2 combines R preparation with Python model training. See the project-wide [requirements inventory](../../REQUIREMENTS.md) for packages and external model assets.

## Quick start

```bash
RESTAGE_ORGAN="<organ>" Rscript "main_code/STEP2.Training/01.seurat2arrow.R"
python  "main_code/STEP2.Training/02.tokenizer.py" --organ "<organ>"
python  "main_code/STEP2.Training/03.training.py" --organ "<organ>" --alpha 1 --beta 1
python  "main_code/STEP2.Training/04.att_map_saving.py" --organ "<organ>" --model-dir "<trained-model-dir>"
```

Set `RESTAGE_ORGAN` to the input cohort/organ name before running `01.seurat2arrow.R`; the script has no organ-specific default. All three Python entry points have `--help` with the full option list. Paths default to repository-relative demo locations (`data_demo`, `check`, `demo_model`, `outputs/<organ>`) and can be overridden. Each fold of `03.training.py` writes model weights to `<result-root>/<organ>/.../ksplit<i>/models/`; pass that fold directory (or its `models/` subdirectory) to `04`.


## Script details

### `01.seurat2arrow.R`: build labels and export a loom file

**Purpose**: Convert cytokine activity, T-cell activation, and the communicating-cell set into gene-level binary labels, and package the expression matrix as a loom file readable by Geneformer.

**Inputs**

| File | Purpose |
|---|---|
| `data_demo/data_impute/seurat.rds` | Expression matrix and metadata (`group`, `ident`, `ID`) |
| `.../no_filtered/max_min_index_15/cytosig_activity.txt` | Cytokine activity in each T cell |
| `.../no_filtered/max_min_index_15/geneset_signature.txt` | Activation score for each T cell |
| `data_demo/cytokine_list.txt` | Candidate SASP cytokine list |
| `data_demo/cytokine/<CYTOKINE>.csv` | Downstream target genes for each cytokine |
| `.../cell_interaction/max_min_merge_15.txt` | Strongly communicating T cells (`CCC`) |
| `data_demo/gene_info_table.csv`, `org.Hs.eg.db` | Identifier mapping |

**Processing**

1. **Determine direction**: For each cell, calculate the Pearson correlation between cytokine activity and the T-cell activation score. Retain cytokines with `p < 0.01` and `r < 0`, and write them to `saspActivation$cellActivation_P0.01CorrLowThan0.txt`.
2. **Positive genes**: Take negatively correlated cytokines that are also in `cytokine_list` and the expression matrix as seed genes. Add each cytokine's target genes from `data_demo/cytokine/<CY>.csv`, map `SYMBOL → ENSEMBL`, and deduplicate to create `pos_P.csv`.
3. **Negative genes**: In CCC T cells, calculate the correlation between each positive cytokine's activity and the expression of every gene. Retain genes with `p > 0.01` (uncorrelated genes), intersect them across cytokines, rank by mean `|r|`, and select as many genes as there are positive genes to create `neg_P.csv`.
4. **DEG (auxiliary)**: Perform `limma-voom` differential expression analysis of T cells (`old - mid`), restricted to the positive-gene set.
5. **Replace expression values**: Replace the expression values for cytokine rows with CytoSig activity values.
6. **Export loom**: Write `row_attrs/gene_name`, `row_attrs/ensembl_id`, and `col_attrs/n_counts`.
7. **Summarize metadata**: Record values such as `cy_num` (number of cytokines) in `data_information.csv` for `03` and `04` to read.

**Outputs**

| File | Contents |
|---|---|
| `Training/pos_P.csv` / `Training/neg_P.csv` | Positive/negative samples with `SYMBOL, ENSEMBL` |
| `Training/data_information.csv` | Statistics such as `cy_num` |
| `seurat_cccFullGene_P.rds` | Seurat object containing only CCC T cells |
| `seurat.impute.loom` | Geneformer input |

> Positive and negative samples enter the model as **ENSEMBL** IDs. The `SYMBOL` order in `pos_P.csv` also determines the row order in the attention map, so do not reorder it later.

---

### `02.tokenizer.py`: Geneformer tokenizer

**Purpose**: Convert loom data into rank-value token sequences and create the training label file.

**Inputs**: Loom directory (default `data_demo/data_impute`), metadata mapping
`{"ID":"ID", "age":"age", "group":"group", "cluster_id_2":"sasp", "ident":"cell_type", "CellID":"barcode"}`, and `pos_P.csv` / `neg_P.csv`.

**Processing**

1. `TranscriptomeTokenizer(custom_attr_name_dict, nproc = 16)` retains six metadata fields.
2. `tokenize_data(..., prefix = organ, file_format = "loom")` writes the HF dataset; the script then caps gene tokens at **2047** and updates `length` so one position stays free for the virtual CLS.
3. Read the `ENSEMBL` columns from the positive and negative sample files and combine them into `label_ensembl.csv` (columns: `SASP_interaction`, `non_interaction`).

**Outputs**

| File | Contents |
|---|---|
| `Training/<organ>.dataset` | Hugging Face `Dataset` (`input_ids`, `length`, and metadata) |
| `Training/<organ>_metadata.csv` | Metadata for each cell |
| `Training/label_ensembl.csv` | Positive/negative ENSEMBL ID lists |

---

### `03.training.py`: 5-fold cross-validation and multitask training

**Purpose**: Fine-tune RESTage while freezing the lower layers, and evaluate gene-level and cell-level classification performance.

**Inputs**: `data_demo/gene_info_table.csv`, `Training/label_ensembl.csv`, `Training/<organ>.dataset`, `Training/data_information.csv`, and `demo_model/`.

**Processing**

1. `targets = positive IDs + negative IDs`, `labels = 1/0`; `nsplits = min(5, min(n_pos, n_neg) - 1)`.
2. Run `StratifiedKFold(shuffle = True, random_state = 0)` for each fold:
   - `train_index |= range(0, cl_num)`: keep the first `cl_num` targets (cytokine genes) in every training fold;
   - `eval_index` retains only target indices with positions `> cl_num`, evaluating only downstream genes;
   - use `data.filter` to select cells containing target genes for the fold;
   - take `min(10000, 60%)` for training and split half of the remainder for validation and half for out-of-sample testing.
3. **Labels**: Map tokens through `label_dict` to 1/0 and assign `-100` to all others; cell labels are `old → 1` and `mid → 0`.
4. **Model**: `RESTage(BertConfig(pretrained_model), [2, 2], modelpath=pretrained_model, alpha=..., beta=..., cls_init_gene_token_ids=..., cls_init_sasp_token_ids=...)`; `freeze_layers = 4` (only the final 2 of 6 layers and the two heads are fine-tuned). The CLS vector is initialized with the documented formula before training.
5. **Hyperparameters**: `max_total_positions = 2048`, `max_gene_tokens = 2047`, `lr = 5e-2`, `batch = 20`, `epochs = 10`, `warmup = 500`, `linear` schedule, `adamw`, and `weight_decay = 1e-3`. `--alpha` and `--beta` set the cell/gene loss weights (default `1`/`1`).
6. **Evaluation**: `outputs["token"].logits` → gene-level; `outputs["cls"].logits` → cell-level. Compute `roc_curve / auc / confusion_matrix`; across folds, calculate the sample-size-weighted mean TPR and AUC standard deviation.

**Outputs**

| File | Contents |
|---|---|
| `check/<organ>/multi_class_group_fullGene_<date>_.../ksplit<i>/models/pytorch_model.bin` | Weights for each fold (including `cls_token_embedding`) |
| `<output>/run_config.json` | alpha/beta, CLS initialization metadata, and hyperparameters |
| `ksplit<i>/auc_cell.{png,pdf}`, `auc_gene.{png,pdf}` | Per-fold ROC curves |
| `<output>/cell_data.csv`, `gene_data.csv` | Aggregated ROC curve points (`fpr / tpr / AUC / sd`) |

---

### `04.att_map_saving.py`: extract attention maps

**Purpose**: Run a forward pass with the trained model and export the attention from each cell's cytokine token to other genes.

**Inputs**: `Training/{label_ensembl.csv,pos_P.csv,neg_P.csv}`, `Training/<organ>.dataset` (legacy `<organ>_fullGene.dataset` fallback), `demo_model/`, and `data_information.csv`.

**Processing**

1. Filter an `evalset` using the evaluation genes from the first fold (one forward pass only).
2. Call `model(..., output_attentions=True)`; `attentions` has shape `(layers, batch, heads, seq_len, seq_len)`, where `seq_len` includes the virtual CLS.
3. Remove the CLS row/column with `strip_cls_from_attentions`; the remaining positions map one-to-one to `input_ids` gene tokens.
4. **Average over the 4 heads** and select the **sixth layer (`--layer-index 5` by default)**.
5. Map token IDs back to ENSEMBL IDs and gene symbols, then restore and sort row/column names.
6. For cytokine tokens present in each cell, extract their attention values over the `pos_S` genes.
7. Encode column names as `"<cytokine>-<barcode>-<ID>-<group>-<cell_type>"`.

**Output**: `outputs/<organ>/att_map/cytokine_fullmap.csv` (first column `gene_name`; each remaining column is an attention vector for one “cytokine × cell”).

---

### `model.py`: RESTage definition

| Component | Description |
|---|---|
| Backbone | Pretrained Geneformer BERT |
| Virtual CLS | Learned vector at position 0, prepended through `inputs_embeds` |
| Gene head | `classifier`: positions `1:` → 2 classes |
| Cell head | `classifier_cell`: pooled position-0 CLS → 2 classes |
| Loss | `alpha * loss_cell + beta * loss_gene` |
| Output | `{'loss', 'cls', 'token'}` |

## Input/output contract

| File | Producer | Consumer | Description |
|---|---|---|---|
| `Training/pos_P.csv`, `neg_P.csv` | `01` | `02`, `04` | Positive/negative sample genes |
| `Training/data_information.csv` | `01` | `03`, `04`, STEP 3 | `cy_num` and related metadata |
| `seurat.impute.loom` | `01` | `02` | Geneformer input |
| `Training/<organ>.dataset` | `02` | `03`, `04` | Tokenized cells |
| `Training/label_ensembl.csv` | `02` | `03`, `04` | Token-to-label mapping |
| `ksplit*/models/pytorch_model.bin` | `03` | `04` | Weights for each fold |
| `cytokine_fullmap.csv` | `04` | STEP 3 | Attention matrix |

Format conversion chain:

```text
RDS + TXT (activity/activation/communication)
        --01--> CSV (positive/negative sample genes) + RDS + LOOM
LOOM    --02--> HF Dataset + CSV (label_ensembl)
Dataset --03--> pytorch_model.bin × 5 folds + AUC plots
Dataset + weights --04--> CSV (cytokine_fullmap)
```

## Common issues

| Location | Issue | Resolution |
|---|---|---|
| `01` | `CT` and `merged_cy1` are undefined in `subset(..., ident == CT)` | Specify a cell type (for example, `"T"`) and define the positive-sample variable |
| `01` | The loom file is written to `no_filtered/max_min_index_15/` after an earlier `setwd`, but `02` reads from `data_demo/data_impute` | Align the loom paths |
| `01` | `data_information.csv` actually contains only `sample` and `cy_num` | Add the `cell_type` / `threshold` fields needed by STEP 3 |
| `02` | Requires the loom `col_attrs` to contain `ID/age/group/cluster_id_2/ident/CellID` | Missing metadata fields cause an error |
| `03` | Newer `transformers` versions renamed `evaluation_strategy` to `eval_strategy` | Use the argument name supported by the installed version |
| `03` | Raises an error if `ksplit0/models/pytorch_model.bin` already exists in the output directory | Use a new directory or remove the old results |
| `04` | Prefers `Training/<organ>.dataset` and falls back to the legacy `<organ>_fullGene.dataset` | Pass `--dataset` explicitly if neither name matches |
| `04` | `model_dir` defaults to `demo_model`, but `Generate` expects `<model_dir>/models` | Pass the training output directory for `ksplit<i>` |
| `04` | Missing metadata columns (`ID/group/cell_type/barcode`) previously failed batch access | Resolved: missing columns fall back to `idx_*/bc_i/NA` |

---

Previous step: [STEP 1 · Preprocessing and signal activity scoring](../STEP1.Preprocess&RidgeRegression/README.md)
Next step: [STEP 3 · Attention aggregation, filtering, and SHAP validation](../STEP3.FilteringAttentionMap/README.md)
