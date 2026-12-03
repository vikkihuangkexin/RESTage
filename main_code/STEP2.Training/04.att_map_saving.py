#!/usr/bin/env python3
"""
Generate attention maps and related outputs from a trained RESTage model.

The model prepends a virtual CLS at position 0, so attention matrices have one
extra row/column. ``strip_cls_from_attentions`` removes it before token ids are
mapped to gene symbols.
"""

import argparse
import os
import math
import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.model_selection import StratifiedKFold
import torch
from transformers import BertConfig
from tqdm.notebook import tqdm
from collections import defaultdict
from geneformer.pretrainer import token_dictionary

from cls_tokens import build_cls_token_sets
from model import RESTage, load_restage_checkpoint, strip_cls_from_attentions
from metadata_utils import resolve_reference_asset
from sequence_utils import MAX_GENE_TOKENS, cap_dataset_example

PAD_TOKEN_ID = token_dictionary.get("<pad>")
if PAD_TOKEN_ID is None:
    raise ValueError("Geneformer token dictionary has no '<pad>' token")

# ---------- Helper functions ----------

def prep_inputs(genegroup1, genegroup2, id_type, gene_name_id_dict):
    """
    Convert two gene groups (by gene_name or ensembl_id) to token ids and labels.
    Returns (targets_array, labels_array, nsplits)
    """
    if id_type == "gene_name":
        targets1 = [gene_name_id_dict[gene] for gene in genegroup1 if gene_name_id_dict.get(gene) in token_dictionary]
        targets2 = [gene_name_id_dict[gene] for gene in genegroup2 if gene_name_id_dict.get(gene) in token_dictionary]
    elif id_type == "ensembl_id":
        targets1 = [gene for gene in genegroup1 if gene in token_dictionary]
        targets2 = [gene for gene in genegroup2 if gene in token_dictionary]
    else:
        raise ValueError("id_type must be 'gene_name' or 'ensembl_id'")

    targets1_id = [token_dictionary[gene] for gene in targets1]
    targets2_id = [token_dictionary[gene] for gene in targets2]

    targets = np.array(targets2_id + targets1_id)
    labels = np.array([1] * len(targets2_id) + [0] * len(targets1_id))

    nsplits = min(5, min(len(targets2_id), len(targets1_id)) - 1)
    assert nsplits > 2, "Not enough examples to create at least 3 splits"

    print(f"# positive targets: {len(targets2_id)}\n# negative targets: {len(targets1_id)}\n# splits: {nsplits}")
    return targets, labels, nsplits


def preprocess_classifier_batch(cell_batch, max_len, pad_token_id):
    """
    Pad input_ids, attention_mask and (gene, cell) labels consistently.

    Gene tokens are capped at ``MAX_GENE_TOKENS`` because the model prepends the
    virtual CLS itself; labels are capped and padded in the same operation.
    """
    if max_len is None:
        max_len = max([len(i) for i in cell_batch["input_ids"]])
    max_len = min(int(max_len), MAX_GENE_TOKENS)

    def pad_label_example(example):
        input_ids = list(example["input_ids"])[:max_len]
        pad = max_len - len(input_ids)
        example["input_ids"] = input_ids + [pad_token_id] * pad
        example["attention_mask"] = [1] * (max_len - pad) + [0] * pad

        labels = example.get("labels")
        if labels is not None and len(labels) >= 2:
            gene_labels = list(labels[0])[:max_len] + [-100] * pad
            cell_label = labels[1][0]
            example["labels"] = [gene_labels, [cell_label] * max_len]
        return example

    return cell_batch.map(pad_label_example)


def find_largest_div(N, K):
    """
    Return the largest integer <= N that is divisible by K.
    """
    rem = N % K
    return N if rem == 0 else N - rem


def find_keys_by_value_optimized_defaultdict(d, values):
    """
    Reverse lookup optimized with a defaultdict prepared on the fly.
    For a list of values, return corresponding keys (first match) or the value itself if not found.
    """
    reverse_dict = defaultdict(list)
    for k, v in d.items():
        reverse_dict[v].append(k)
    return [reverse_dict[v][0] if v in reverse_dict else v for v in values]


def column_or_default(batch, name, default):
    """Return a Dataset column when present, otherwise ``default``."""
    return batch[name] if name in batch.column_names else default


# ---------- Attention-map extraction and saving ----------

def save_mask(data, idx, gene_names, out_dir, layer_name):
    """
    Save a heatmap image and CSV of the provided matrix `data`.
    - data: 2D numpy array
    - gene_names: list-like column/row names
    - out_dir: directory to save files
    - layer_name: string to include in filenames
    """
    os.makedirs(out_dir, exist_ok=True)
    cmap = plt.get_cmap("viridis")
    plt.pcolor(data, cmap=cmap)
    plt.colorbar()
    plt.title("Attention map")
    img_path = os.path.join(out_dir, f"mask_{layer_name}_{idx}.png")
    plt.savefig(img_path)
    plt.close()

    df = pd.DataFrame(data, index=gene_names, columns=gene_names)
    csv_path = os.path.join(out_dir, f"mask_{layer_name}_{idx}.csv")
    df.to_csv(csv_path)


def classifier_predict(model, evalset, forward_batch_size, output_dir, pos_S, gene_id_dict, cy_id, cy_id_dict, cy_inputsID_dict, layer_idx=5):
    """
    Run model in inference mode over `evalset`, extract attention maps (mean of heads),
    and save per-example attention matrices for cytokines of interest.
    - model: a PyTorch model (can be DataParallel)
    - evalset: HF Dataset
    - forward_batch_size: batch size for inference
    - output_dir: directory where outputs will be written
    - pos_S: ordered list of gene symbols used as reference column order
    - gene_id_dict: mapping from Ensembl -> gene symbol (or similar)
    - cy_id: list of token ids corresponding to cytokines of interest
    - cy_id_dict: mapping from token id -> gene symbol for cytokines
    - cy_inputsID_dict: mapping used to convert inputs to cytokine ids (if relevant)
    """
    model.eval()
    evalset_len = len(evalset)
    max_divisible = find_largest_div(evalset_len, forward_batch_size)
    if len(evalset) - max_divisible == 1:
        evalset_len = max_divisible

    max_eval_len = max(evalset.select([i for i in range(evalset_len)])["length"])
    max_eval_len = min(int(max_eval_len), MAX_GENE_TOKENS)
    device = next(model.parameters()).device

    rows = []
    # header with gene list
    header_df = pd.DataFrame({"gene_name": pos_S})
    rows.append(header_df)

    for start in tqdm(range(0, evalset_len, forward_batch_size)):
        max_range = min(start + forward_batch_size, evalset_len)
        batch_evalset = evalset.select([i for i in range(start, max_range)])
        padded_batch = preprocess_classifier_batch(
            batch_evalset, max_eval_len, PAD_TOKEN_ID
        )
        padded_batch.set_format(type="torch")

        input_ids = padded_batch["input_ids"]
        attn_mask = padded_batch["attention_mask"]
        label_batch = (
            padded_batch["labels"] if "labels" in padded_batch.column_names else None
        )
        IDs = column_or_default(
            padded_batch, "ID", [f"idx_{i}" for i in range(len(input_ids))]
        )
        groups = column_or_default(
            padded_batch, "group", ["NA"] * len(input_ids)
        )
        cell_types = column_or_default(
            padded_batch, "cell_type", ["NA"] * len(input_ids)
        )
        barcodes = column_or_default(
            padded_batch, "barcode", [f"bc_{i}" for i in range(len(input_ids))]
        )

        model_inputs = {
            "input_ids": input_ids.to(device),
            "attention_mask": attn_mask.to(device),
            "output_attentions": True,
        }
        if label_batch is not None:
            model_inputs["labels"] = label_batch.to(device)

        with torch.no_grad():
            outputs = model(**model_inputs)

            # attentions: tuple(layers) each (batch, heads, seq, seq). The
            # model prepended CLS, so drop its row/column before mapping
            # positions back to gene tokens.
            attentions = strip_cls_from_attentions(outputs["cls"].attentions)
            attn_stack = torch.stack(attentions)  # (num_layers, batch, heads, genes, genes)
            # mean across heads dimension -> (num_layers, batch, genes, genes)
            attn_mean_heads = attn_stack.mean(dim=2).cpu().numpy()

            # Example: use the configured layer index (default: 6th layer).
            if layer_idx >= attn_mean_heads.shape[0]:
                layer_idx = 0
            layer_matrix = attn_mean_heads[layer_idx]  # shape (batch, seq_len, seq_len)

            for idx_in_batch in range(layer_matrix.shape[0]):
                seq_matrix = layer_matrix[idx_in_batch]  # (seq_len, seq_len)
                input_seq = list(input_ids[idx_in_batch].cpu().numpy())
                # Map token ids back to ensembl ids then to gene symbols
                ensmbl_list = find_keys_by_value_optimized_defaultdict(token_dictionary, input_seq)
                symbol_list = find_keys_by_value_optimized_defaultdict(gene_id_dict, ensmbl_list)

                # Ensure we sort and align to symbol_list
                maps_df = pd.DataFrame(seq_matrix, index=symbol_list, columns=symbol_list)
                maps_df.sort_index(axis=0, inplace=True)
                maps_df.sort_index(axis=1, inplace=True)

                # Identify cytokine columns that are in the input sequence
                cytokine_tokens = [tok for tok in cy_id if tok in input_seq]
                cytokine_symbols = []
                for tok in cytokine_tokens:
                    # convert token id to symbol if mapping exists; fallback to token id
                    cytokine_symbols.append(cy_id_dict.get(tok, tok))

                # For each cytokine symbol, extract column values ordered by pos_S and append to final rows
                for cy_sym in cytokine_symbols:
                    col_values = [maps_df.get(cy_sym, {}).get(g, 0) if cy_sym in maps_df.columns else 0 for g in pos_S]
                    col_name = f"{cy_sym}-{barcodes[idx_in_batch]}-{IDs[idx_in_batch]}-{groups[idx_in_batch]}-{cell_types[idx_in_batch]}"
                    rows.append(pd.DataFrame({col_name: col_values}))

    # Concatenate and save
    final_df = pd.concat(rows, axis=1)
    os.makedirs(output_dir, exist_ok=True)
    final_df.to_csv(os.path.join(output_dir, "cytokine_fullmap.csv"))
    print("Predict end")


# ---------- Minimal cross-validation helpers (kept for compatibility) ----------

def get_cross_valid_metrics(all_tpr, all_roc_auc, all_tpr_wt):
    """
    Weighted mean TPR and AUC SD across folds.
    """
    wts = [count / sum(all_tpr_wt) for count in all_tpr_wt]
    all_weighted_tpr = [a * b for a, b in zip(all_tpr, wts)]
    mean_tpr = np.sum(all_weighted_tpr, axis=0)
    mean_tpr[-1] = 1.0
    all_weighted_roc_auc = [a * b for a, b in zip(all_roc_auc, wts)]
    roc_auc = np.sum(all_weighted_roc_auc)
    roc_auc_sd = math.sqrt(np.average((np.array(all_roc_auc) - roc_auc) ** 2, weights=wts))
    return mean_tpr, roc_auc, roc_auc_sd


# ---------- Generate function to load model and call prediction ----------

def Generate(data, targets, labels, nsplits, subsample_size, training_args, freeze_layers, model_dir, out_dir, helpers, forward_batch_size=20, layer_idx=5):
    """
    Load a model from `model_dir/models` and run classifier_predict on the
    evaluation set of the first fold.

    - helpers: dict with required auxiliary mappings:
        { 'pos_S', 'gene_id_dict', 'cy_id', 'cy_id_dict', 'cy_inputsID_dict',
          'cls_init_gene_token_ids', 'cls_init_sasp_token_ids',
          'cls_init_exclude_token_ids' }
    """
    model_dir_models = os.path.join(model_dir, "models")
    checkpoint_dir = model_dir_models if os.path.isdir(model_dir_models) else model_dir
    if not os.path.isfile(os.path.join(checkpoint_dir, "config.json")):
        raise FileNotFoundError(
            f"{checkpoint_dir} does not contain config.json; pass the trained "
            "model directory (or its 'models' subdirectory)."
        )

    # minimal splitting to pick evalset for attention extraction (keeps original logic)
    skf = StratifiedKFold(n_splits=nsplits, random_state=0, shuffle=True)
    for train_index, eval_index in skf.split(targets, labels):
        # filter dataset entries that contain any eval tokens
        targets_eval = targets[eval_index]
        label_dict_eval = dict(zip(targets_eval, np.array(labels)[eval_index]))

        def if_contains_eval_label(example):
            return not set(label_dict_eval.keys()).isdisjoint(example["input_ids"])

        evalset = data.filter(if_contains_eval_label, num_proc=1)
        # We use the full evalset for attention extraction; break after first fold
        break

    # prepare output path for attention maps
    att_map_dir = os.path.join(out_dir, "att_map")
    os.makedirs(att_map_dir, exist_ok=True)

    # load model config and trained weights (including the CLS parameter)
    model_config = BertConfig(checkpoint_dir)
    num_labels_cell = 2  # classification mode; adjust if regression needed
    cls_kwargs = {
        "cls_init_gene_token_ids": helpers["cls_init_gene_token_ids"],
        "cls_init_sasp_token_ids": helpers["cls_init_sasp_token_ids"],
        "cls_init_exclude_token_ids": helpers["cls_init_exclude_token_ids"],
    }
    model = RESTage(
        model_config,
        [2, num_labels_cell],
        modelpath=checkpoint_dir,
        **cls_kwargs,
    )
    load_restage_checkpoint(model, checkpoint_dir, **cls_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model = model.to(device)

    # run prediction and save cytokine maps
    classifier_predict(
        model=model,
        evalset=evalset,
        forward_batch_size=forward_batch_size,
        output_dir=att_map_dir,
        pos_S=helpers["pos_S"],
        gene_id_dict=helpers["gene_id_dict"],
        cy_id=helpers["cy_id"],
        cy_id_dict=helpers["cy_id_dict"],
        cy_inputsID_dict=helpers.get("cy_inputsID_dict", {}),
        layer_idx=layer_idx,
    )


# ---------- Main entry point ----------

def main(
    organ,
    cl_num,
    data_root="data_demo",
    model_dir="demo_model",
    output_dir=None,
    dataset_path=None,
    reference_root=None,
    batch_size=20,
    layer_idx=5,
    seed=42,
):
    """
    Extract per-cell cytokine attention vectors for the given cohort.
    """
    # Load gene metadata (data root override, then bundled references)
    reference_root = reference_root or data_root
    gene_info_path = resolve_reference_asset(
        data_root, reference_root, "gene_info_table.csv"
    )
    gene_info = pd.read_csv(gene_info_path, index_col=0)
    gene_name_id_dict = dict(zip(gene_info["gene_name"], gene_info["ensembl_id"]))

    training_dir = os.path.join(data_root, "senescence", organ, "Training")
    dosage_tfs = pd.read_csv(os.path.join(training_dir, "label_ensembl.csv"), header=0)
    dosage_pos = pd.read_csv(os.path.join(training_dir, "pos_P.csv"), header=0)

    pos_S = list(dosage_pos["SYMBOL"])
    pos_E = list(dosage_pos["ENSEMBL"])

    # Prepared cytokine token ids using the established pos_P order
    cy_num = cl_num
    cy_id = [token_dictionary[gene] for gene in pos_E[:cy_num] if gene in token_dictionary]
    cy_em = [gene for gene in pos_E[:cy_num] if gene in token_dictionary]

    gene_token_ids, sasp_token_ids, special_token_ids = build_cls_token_sets(
        os.path.join(training_dir, "pos_P.csv"), cy_num, token_dictionary
    )

    # simple gene id -> symbol mapping (example)
    gene_id_dict = {ens: sym for ens, sym in zip(pos_E, pos_S)}

    sensitive = dosage_tfs["SASP_interaction"].dropna()
    insensitive = dosage_tfs["non_interaction"].dropna()
    targets, labels, nsplits = prep_inputs(insensitive, sensitive, "ensembl_id", gene_name_id_dict)

    # Accept both the documented <organ>.dataset and the legacy
    # <organ>_fullGene.dataset name.
    if dataset_path is None:
        candidates = [
            os.path.join(training_dir, f"{organ}.dataset"),
            os.path.join(training_dir, f"{organ}_fullGene.dataset"),
        ]
        dataset_path = next((path for path in candidates if os.path.isdir(path)), candidates[0])

    train_dataset = load_from_disk(dataset_path)
    # Reserve the CLS position before filtering on gene tokens.
    train_dataset = train_dataset.map(cap_dataset_example)
    shuffled = train_dataset.shuffle(seed=seed)

    # Training args placeholders (kept to match original function signature)
    training_args = {
        "learning_rate": 5e-2,
        "do_train": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "num_train_epochs": 1,
    }

    # Output dir for attention maps and results
    out_dir = output_dir or os.path.join("outputs", organ)
    os.makedirs(out_dir, exist_ok=True)

    # Helper dict passed to Generate
    helpers = {
        "pos_S": pos_S,
        "gene_id_dict": gene_id_dict,
        "cy_id": cy_id,
        "cy_id_dict": {token_dictionary[g]: g for g in cy_em},
        "cy_inputsID_dict": {},  # keep empty or fill if needed
        "cls_init_gene_token_ids": gene_token_ids,
        "cls_init_sasp_token_ids": sasp_token_ids,
        "cls_init_exclude_token_ids": special_token_ids,
    }

    # Call Generate to produce attention maps
    Generate(
        data=shuffled,
        targets=targets,
        labels=labels,
        nsplits=nsplits,
        subsample_size=10000,
        training_args=training_args,
        freeze_layers=4,
        model_dir=model_dir,
        out_dir=out_dir,
        helpers=helpers,
        forward_batch_size=batch_size,
        layer_idx=layer_idx,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract cytokine-to-gene attention maps from a trained "
        "RESTage model whose virtual CLS is at position 0.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--organ", required=True, help="Cohort/organ name")
    parser.add_argument(
        "--cl-num",
        type=int,
        default=None,
        help="Number of SASP/cytokine seed genes; read from "
        "data_information.csv when omitted",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("RESTAGE_DATA_ROOT", "data_demo"),
        help="Data root (repository-relative or absolute)",
    )
    parser.add_argument(
        "--reference-root",
        default=os.environ.get("RESTAGE_REFERENCE_ROOT", ""),
        help="Reference root for bundled assets such as gene_info_table.csv "
        "(default: --data-root; use <repository-root>/data_references for the "
        "bundled references)",
    )
    parser.add_argument(
        "--model-dir",
        default="demo_model",
        help="Trained model directory (contains config.json; a 'models/' "
        "subdirectory is resolved automatically)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: outputs/<organ>)",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Tokenized .dataset path (default: <training_dir>/<organ>.dataset, "
        "legacy <organ>_fullGene.dataset fallback)",
    )
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--layer-index", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if args.cl_num is None:
        data_info_path = os.path.join(
            args.data_root, "senescence", args.organ, "data_information.csv"
        )
        data_info = pd.read_csv(data_info_path)
        cl_num = int(data_info["cy_num"].tolist()[0])
    else:
        cl_num = args.cl_num
    main(
        organ=args.organ,
        cl_num=cl_num,
        data_root=args.data_root,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        dataset_path=args.dataset,
        reference_root=args.reference_root or None,
        batch_size=args.batch_size,
        layer_idx=args.layer_index,
        seed=args.seed,
    )
