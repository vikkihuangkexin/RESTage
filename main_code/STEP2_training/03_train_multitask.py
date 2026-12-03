#!/usr/bin/env python3
"""RESTage multitask training and 5-fold cross-validation.

Inputs
------
``<data-root>/senescence/<organ>/Training/<organ>.dataset``
    Geneformer-tokenised cells written by ``02_tokenize_cells.py``.
``<data-root>/senescence/<organ>/Training/label_ensembl.csv``
    Gene labels (``SASP_interaction`` / ``non_interaction``).
``<data-root>/senescence/<organ>/Training/pos_P.csv``, ``neg_P.csv``
    Positive/negative gene sets; the first ``cl_num`` rows of ``pos_P.csv``
    define the SASP/cytokine tokens used by the virtual CLS initialisation.

Outputs
-------
``<result-root>/<organ>/multi_<tasks>_group_fullGene_*/ksplit<k>/``
    Per-fold ``pytorch_model.bin``, AUC curves and metric tables, plus
    ``run_config.json`` recording every hyperparameter and the seed.

Reproducibility
---------------
``--seed`` (default ``42``) is applied to ``random``, ``numpy``, ``torch``,
``transformers`` and the ``Trainer``. ``--deterministic`` additionally enables
``torch.use_deterministic_algorithms`` and disables cuDNN autotuning; it is off
by default so that the default run keeps cuDNN throughput.

All data, model and output locations are CLI arguments so the script is not
bound to a specific machine, user or cohort. The virtual CLS position is
reserved by capping gene tokens at ``MAX_GENE_TOKENS`` (2047) before labels are
created.
"""
import argparse
import datetime
import json
import math
import os
import random
from dataclasses import fields as dataclass_fields

import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold
import torch
from transformers import BertConfig, Trainer, set_seed as transformers_set_seed
from transformers.training_args import TrainingArguments
from tqdm.notebook import tqdm
from geneformer.pretrainer import token_dictionary

from cls_tokens import build_cls_token_sets
from data_collator import RestageDataCollator
from metadata_utils import portable_path, resolve_reference_asset
from model import CLS_INIT_FORMULA, RESTage
from sequence_utils import (
    MAX_GENE_TOKENS,
    MAX_MODEL_POSITIONS,
    build_cell_labels,
    build_gene_labels,
    cap_dataset_example,
)


def cap_dataset(dataset, num_proc=1):
    """Reserve the CLS position by capping gene tokens and updating length."""
    return dataset.map(cap_dataset_example, num_proc=num_proc)


def set_global_seed(seed, deterministic=False):
    """Seed every generator the training path touches.

    ``torch.manual_seed`` covers CPU and all CUDA devices, ``numpy``/``random``
    cover data subsampling and shuffling, and ``transformers.set_seed`` sets the
    Hugging Face side (dropout and dataloader workers). ``deterministic`` is an
    explicit opt-in that trades throughput for bit-exact reruns.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    transformers_set_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def build_training_args(**kwargs):
    """Build ``TrainingArguments`` across transformers releases.

    transformers renamed ``evaluation_strategy`` to ``eval_strategy``; the
    pinned environment uses the new name, and this shim keeps an older release
    working by mapping the field onto whatever the installed dataclass exposes.
    """
    supported = {field.name for field in dataclass_fields(TrainingArguments)}
    if "eval_strategy" not in supported and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return TrainingArguments(**kwargs)


def main(
    organ,
    cl_num,
    alpha=1.0,
    beta=1.0,
    data_root="data_demo",
    result_root="check",
    pretrained_model="demo_model",
    reference_root=None,
    tasks="class",
    epochs=10,
    learning_rate=5e-2,
    batch_size=20,
    subsample_size=10_000,
    freeze_layers=4,
    num_proc=1,
    seed=42,
    deterministic=False,
    metadata_mode="portable",
):
    set_global_seed(seed, deterministic=deterministic)

    # Read gene metadata and create mapping from gene name to Ensembl id
    reference_root = reference_root or data_root
    gene_info_path = resolve_reference_asset(
        data_root, reference_root, "gene_info_table.csv"
    )
    gene_info = pd.read_csv(gene_info_path, index_col=0)
    gene_name_id_dict = dict(zip(gene_info["gene_name"], gene_info["ensembl_id"]))

    training_dir = os.path.join(data_root, "senescence", organ, "Training")
    result_dir = os.path.join(result_root, organ)
    os.makedirs(result_dir, exist_ok=True)
    pad_token_id = token_dictionary.get("<pad>")
    if pad_token_id is None:
        raise ValueError("Geneformer token dictionary has no '<pad>' token")

    # Whether to reinitialize embeddings (kept for compatibility)
    reset_embedding = False

    # Prepare target token ids and labels from two gene groups
    def prep_inputs(genegroup1, genegroup2, id_type):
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

        # Positive class for group2, negative for group1
        targets = np.array(targets2_id + targets1_id)
        labels = np.array([1] * len(targets2_id) + [0] * len(targets1_id))

        nsplits = min(5, min(len(targets2_id), len(targets1_id)) - 1)
        assert nsplits > 2, "Not enough examples to create at least 3 splits"

        print(f"# targets positive: {len(targets2_id)}\n# targets negative: {len(targets1_id)}\n# splits: {nsplits}")
        return targets, labels, nsplits

    # Load label file for the organ and prepare positive/negative gene sets
    dosage_tfs = pd.read_csv(os.path.join(training_dir, "label_ensembl.csv"), header=0)
    sensitive = dosage_tfs["SASP_interaction"].dropna()
    insensitive = dosage_tfs["non_interaction"].dropna()

    targets, labels, nsplits = prep_inputs(insensitive, sensitive, "ensembl_id")

    # CLS initialization token sets. SASP ids follow the established pos_P order.
    gene_token_ids, sasp_token_ids, special_token_ids = build_cls_token_sets(
        os.path.join(training_dir, "pos_P.csv"), cl_num, token_dictionary
    )
    print(
        f"[cls] gene-token population={len(gene_token_ids)}, "
        f"SASP/cytokine tokens={len(sasp_token_ids)}, formula={CLS_INIT_FORMULA}"
    )

    # Load dataset saved with HuggingFace datasets and reserve the CLS position
    # before any per-gene labels or filters are built.
    train_dataset = load_from_disk(os.path.join(training_dir, f"{organ}.dataset"))
    train_dataset = cap_dataset(train_dataset, num_proc=num_proc)
    shuffled_train_dataset = train_dataset.shuffle(seed=seed)
    subsampled_train_dataset = shuffled_train_dataset

    # Padding and formatting helper for batches before model forward pass.
    # input_ids, attention_mask and the nested (gene, cell) labels are padded to
    # the same gene-token length; the model prepends the CLS itself.
    def preprocess_classifier_batch(cell_batch, max_len):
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
                gene_labels = list(labels[0])[:max_len]
                gene_labels = gene_labels + [-100] * pad
                cell_label = labels[1][0]
                example["labels"] = [gene_labels, [cell_label] * max_len]
            return example

        padded_batch = cell_batch.map(pad_label_example)
        return padded_batch

    # Softmax helper for converting logits to probabilities
    def py_softmax(vector):
        e = np.exp(vector)
        return e / e.sum()

    # Simple vote helper to map token logits to predicted class
    def vote(logit_pair):
        a, b = logit_pair
        if a > b:
            return 0
        elif b > a:
            return 1
        else:
            return "tie"

    # Plotting and metric helpers
    def auc_plot(predict_logits, predict_labels, ksplit_output_dir, label_type, mean_fpr):
        logits_by_cell = torch.cat(predict_logits)
        all_logits = logits_by_cell.reshape(-1, logits_by_cell.shape[2])
        labels_by_cell = torch.cat(predict_labels)
        all_labels = torch.flatten(labels_by_cell)
        paired = [item for item in list(zip(all_logits.tolist(), all_labels.tolist())) if item[1] != -100]
        y_pred = [vote(item[0]) for item in paired]
        y_true = [item[1] for item in paired]
        logits_list = [item[0] for item in paired]
        y_score = [py_softmax(item)[1] for item in logits_list]
        conf_mat = confusion_matrix(y_true, y_pred)
        fpr, tpr, _ = roc_curve(y_true, y_score)

        plt.plot(fpr, tpr)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC")
        plt.savefig(os.path.join(ksplit_output_dir, f"auc_{label_type}.png"))
        plt.savefig(os.path.join(ksplit_output_dir, f"auc_{label_type}.pdf"))
        plt.close()

        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        return [fpr, tpr, interp_tpr, conf_mat]

    def auc_plot_C(predict_logits, predict_labels, ksplit_output_dir, label_type, mean_fpr):
        # Same as auc_plot but handles different logits shape for cell-level predictions
        all_logits = torch.cat(predict_logits)
        labels_by_cell = torch.cat(predict_labels)
        all_labels = torch.flatten(labels_by_cell)
        paired = [item for item in list(zip(all_logits.tolist(), all_labels.tolist())) if item[1] != -100]
        y_pred = [vote(item[0]) for item in paired]
        y_true = [item[1] for item in paired]
        logits_list = [item[0] for item in paired]
        y_score = [py_softmax(item)[1] for item in logits_list]
        conf_mat = confusion_matrix(y_true, y_pred)
        fpr, tpr, _ = roc_curve(y_true, y_score)

        plt.plot(fpr, tpr)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC")
        plt.savefig(os.path.join(ksplit_output_dir, f"auc_{label_type}.png"))
        plt.savefig(os.path.join(ksplit_output_dir, f"auc_{label_type}.pdf"))
        plt.close()

        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        return [fpr, tpr, interp_tpr, conf_mat]

    # Helper: largest integer <= N divisible by K
    def find_largest_div(N, K):
        rem = N % K
        return N if (rem == 0) else N - rem

    # Evaluate model on an evaluation dataset in batches and compute metrics
    def classifier_predict_multi(model, evalset, forward_batch_size, mean_fpr, ksplit_output_dir):
        predict_logits_C = []
        predict_labels_C = []
        predict_logits_G = []
        predict_labels_G = []
        model.eval()

        evalset_len = len(evalset)
        max_divisible = find_largest_div(evalset_len, forward_batch_size)
        if len(evalset) - max_divisible == 1:
            evalset_len = max_divisible

        max_evalset_len = max(evalset.select([i for i in range(evalset_len)])["length"])
        max_evalset_len = min(int(max_evalset_len), MAX_GENE_TOKENS)
        device = next(model.parameters()).device

        for i in range(0, evalset_len, forward_batch_size):
            max_range = min(i + forward_batch_size, evalset_len)
            batch_evalset = evalset.select([j for j in range(i, max_range)])
            padded_batch = preprocess_classifier_batch(batch_evalset, max_evalset_len)
            padded_batch.set_format(type="torch")

            input_data_batch = padded_batch["input_ids"]
            attn_msk_batch = padded_batch["attention_mask"]
            label_batch = padded_batch["labels"]

            with torch.no_grad():
                outputs = model(
                    input_ids=input_data_batch.to(device),
                    attention_mask=attn_msk_batch.to(device),
                    labels=label_batch.to(device),
                )
                predict_logits_G += [torch.squeeze(outputs["token"].logits.to("cpu"))]
                predict_labels_G += [torch.squeeze(label_batch[:, 0, :].to("cpu"))]
                predict_logits_C += [torch.squeeze(outputs["cls"].logits.to("cpu"))]
                predict_labels_C += [torch.squeeze(label_batch[:, 1][:, 0].to("cpu"))]

        cellauc = auc_plot_C(predict_logits_C, predict_labels_C, ksplit_output_dir, "cell", mean_fpr)
        geneauc = auc_plot(predict_logits_G, predict_labels_G, ksplit_output_dir, "gene", mean_fpr)
        return cellauc, geneauc

    # Compute weighted mean TPR and AUC standard deviation across folds
    def get_cross_valid_metrics(all_tpr, all_roc_auc, all_tpr_wt):
        wts = [count / sum(all_tpr_wt) for count in all_tpr_wt]
        all_weighted_tpr = [a * b for a, b in zip(all_tpr, wts)]
        mean_tpr = np.sum(all_weighted_tpr, axis=0)
        mean_tpr[-1] = 1.0
        all_weighted_roc_auc = [a * b for a, b in zip(all_roc_auc, wts)]
        roc_auc = np.sum(all_weighted_roc_auc)
        roc_auc_sd = math.sqrt(np.average((all_roc_auc - roc_auc) ** 2, weights=wts))
        return mean_tpr, roc_auc, roc_auc_sd

    # Cross-validation training and evaluation
    def cross_validate(data, targets, labels, nsplits, subsample_size, training_args, freeze_layers, output_dir, num_proc):
        model_dir_test = os.path.join(output_dir, "ksplit0/models/pytorch_model.bin")
        if os.path.isfile(model_dir_test):
            raise Exception("Model already saved to this directory.")

        num_classes = len(set(labels))
        mean_fpr = np.linspace(0, 1, 100)

        all_tpr_C, all_roc_auc_C, all_tpr_wt_C = [], [], []
        confusion_C = np.zeros((num_classes, num_classes))

        all_tpr_G, all_roc_auc_G, all_tpr_wt_G = [], [], []
        confusion_G = np.zeros((num_classes, num_classes))
        label_dicts = []

        skf = StratifiedKFold(n_splits=nsplits, random_state=seed, shuffle=True)
        iteration_num = 0

        for train_index, eval_index in tqdm(skf.split(targets, labels)):
            # Ensure a set of control tokens always in train_index (original logic kept)
            train_index = sorted(set(train_index) | set(range(0, cl_num)))
            eval_index = [i for i in eval_index if i > cl_num]

            if len(labels) > 500:
                nsplits = 3
                if iteration_num == 3:
                    break

            targets_train, targets_eval = targets[train_index], targets[eval_index]
            labels_train, labels_eval = labels[train_index], labels[eval_index]
            label_dict_train = dict(zip(targets_train, labels_train))
            label_dict_eval = dict(zip(targets_eval, labels_eval))
            label_dicts.append((iteration_num, targets_train, targets_eval, labels_train, labels_eval))

            # Filter functions for dataset examples containing train/eval tokens
            def if_contains_train_label(example):
                return not set(label_dict_train.keys()).isdisjoint(example["input_ids"])

            def if_contains_eval_label(example):
                return not set(label_dict_eval.keys()).isdisjoint(example["input_ids"])

            # Filter datasets for this fold
            trainset = data.filter(if_contains_train_label, num_proc=num_proc)
            evalset = data.filter(if_contains_eval_label, num_proc=num_proc)

            # Subsample and split evaluation set into in-fold and OOS evaluation
            training_size = min(subsample_size, int(len(trainset) * 0.6))
            trainset_min = trainset.select([i for i in range(training_size)])
            eval_size = len(evalset) - training_size
            half_training_size = round(eval_size / 2)
            evalset_train_min = evalset.select([i for i in range(training_size, training_size + half_training_size)])
            evalset_oos_min = evalset.select([i for i in range(training_size + half_training_size, training_size + eval_size)])

            # Label generation functions (classification)
            if tasks != "regression":

                def generate_train_labels(example):
                    example = cap_dataset_example(example)
                    label_cell = 1 if example["group"] == "old" else 0
                    gene_labels = build_gene_labels(example["input_ids"], label_dict_train)
                    example["labels"] = (
                        gene_labels.tolist(),
                        build_cell_labels(len(example["input_ids"]), label_cell).tolist(),
                    )
                    return example

                def generate_eval_labels(example):
                    example = cap_dataset_example(example)
                    label_cell = 1 if example["group"] == "old" else 0
                    gene_labels = build_gene_labels(example["input_ids"], label_dict_eval)
                    example["labels"] = (
                        gene_labels.tolist(),
                        build_cell_labels(len(example["input_ids"]), label_cell).tolist(),
                    )
                    return example
            else:
                # Regression mode kept for completeness
                def generate_train_labels(example):
                    example = cap_dataset_example(example)
                    label_cell = example["age"]
                    gene_labels = build_gene_labels(example["input_ids"], label_dict_train)
                    example["labels"] = (
                        gene_labels.tolist(),
                        build_cell_labels(len(example["input_ids"]), label_cell).tolist(),
                    )
                    return example

                def generate_eval_labels(example):
                    example = cap_dataset_example(example)
                    label_cell = example["age"]
                    gene_labels = build_gene_labels(example["input_ids"], label_dict_eval)
                    example["labels"] = (
                        gene_labels.tolist(),
                        build_cell_labels(len(example["input_ids"]), label_cell).tolist(),
                    )
                    return example

            # Apply label mapping to datasets
            trainset_labeled = trainset_min.map(generate_train_labels)
            evalset_train_labeled = evalset_train_min.map(generate_eval_labels)
            evalset_oos_labeled = evalset_oos_min.map(generate_eval_labels)

            # Create per-split output directories
            ksplit_output_dir = os.path.join(output_dir, f"ksplit{iteration_num}")
            ksplit_model_dir = os.path.join(ksplit_output_dir, "models/")

            model_output_file = os.path.join(ksplit_model_dir, "pytorch_model.bin")
            if os.path.isfile(model_output_file):
                raise Exception("Model already saved to this directory.")

            os.makedirs(ksplit_output_dir, exist_ok=True)
            os.makedirs(ksplit_model_dir, exist_ok=True)

            # Initialize model and optionally freeze lower layers
            model_config = BertConfig(pretrained_model)
            num_labels_cell = 1 if tasks == "regression" else 2
            model = RESTage(
                model_config,
                [2, num_labels_cell],
                modelpath=pretrained_model,
                alpha=alpha,
                beta=beta,
                cls_init_gene_token_ids=gene_token_ids,
                cls_init_sasp_token_ids=sasp_token_ids,
                cls_init_exclude_token_ids=special_token_ids,
            )

            if freeze_layers is not None:
                modules_to_freeze = model.bert.encoder.layer[:freeze_layers]
                for module in modules_to_freeze:
                    for param in module.parameters():
                        param.requires_grad = False

            if reset_embedding:
                import torch.nn as nn
                for modules in model.bert.embeddings.modules():
                    if isinstance(modules, (nn.Linear, nn.Embedding)):
                        modules.weight.data.normal_(mean=0.0, std=model_config.initializer_range)
                    elif isinstance(modules, nn.LayerNorm):
                        modules.bias.data.zero_()
                        modules.weight.data.fill_(1.0)
                    if isinstance(modules, nn.Linear) and modules.bias is not None:
                        modules.bias.data.zero_()
                # Keep the CLS vector consistent with the reset embeddings.
                model.initialize_cls_embedding(
                    gene_token_ids, sasp_token_ids, special_token_ids
                )

            # Device placement is left to Trainer, which honors the caller's
            # CUDA_VISIBLE_DEVICES/CPU availability.

            # Set output dir in training args and create Trainer
            training_args["output_dir"] = ksplit_output_dir
            training_args_init = build_training_args(**training_args)

            trainer = Trainer(
                model=model,
                args=training_args_init,
                data_collator=RestageDataCollator(pad_token_id),
                train_dataset=trainset_labeled,
                eval_dataset=evalset_train_labeled,
            )

            # Train and save model for this split
            trainer.train()
            trainer.save_model(ksplit_model_dir)

            # Evaluate model on OOS evaluation data
            cells, genes = classifier_predict_multi(trainer.model, evalset_oos_labeled, geneformer_batch_size, mean_fpr, ksplit_output_dir)

            # Aggregate metrics
            confusion_G = confusion_G + genes[3]
            all_tpr_G.append(genes[2])
            all_roc_auc_G.append(auc(genes[0], genes[1]))
            all_tpr_wt_G.append(len(genes[1]))

            if tasks != "regression":
                confusion_C = confusion_C + cells[3]
                all_tpr_C.append(cells[2])
                all_roc_auc_C.append(auc(cells[0], cells[1]))
                all_tpr_wt_C.append(len(cells[1]))
            else:
                all_tpr_C.append(cells[0])
                all_tpr_wt_C.append(cells[1])

            iteration_num += 1

        # Compute cross-validated metrics and return
        if tasks != "regression":
            mean_tpr_C, roc_auc_C, roc_auc_sd_C = get_cross_valid_metrics(all_tpr_C, all_roc_auc_C, all_tpr_wt_C)
            mean_tpr_G, roc_auc_G, roc_auc_sd_G = get_cross_valid_metrics(all_tpr_G, all_roc_auc_G, all_tpr_wt_G)

            return (
                [all_roc_auc_C, roc_auc_C, roc_auc_sd_C, mean_fpr, mean_tpr_C, confusion_C, label_dicts],
                [all_roc_auc_G, roc_auc_G, roc_auc_sd_G, mean_fpr, mean_tpr_G, confusion_G, label_dicts],
            )
        else:
            mean_tpr_G, roc_auc_G, roc_auc_sd_G = get_cross_valid_metrics(all_tpr_G, all_roc_auc_G, all_tpr_wt_G)
            return [all_tpr_C, all_tpr_wt_C], [all_roc_auc_G, roc_auc_G, roc_auc_sd_G, mean_fpr, mean_tpr_G, confusion_G, label_dicts]

    # Plot ROC from aggregated fold results and save CSV with curve points
    def plot_ROC(bundled_data, title, savepath, types):
        plt.figure()
        lw = 2
        all_data = []
        for roc_auc, roc_auc_sd, mean_fpr, mean_tpr, sample, color in bundled_data:
            plt.plot(mean_fpr, mean_tpr, color=color, lw=lw, label=f"{sample} (AUC {roc_auc:0.2f} ± {roc_auc_sd:0.2f})")
            for j in range(len(mean_fpr)):
                all_data.append(
                    {
                        "curve_id": 0,
                        "sample": sample,
                        "color": color,
                        "roc_auc": roc_auc,
                        "roc_auc_sd": roc_auc_sd,
                        "fpr": mean_fpr[j],
                        "tpr": mean_tpr[j],
                        "point_index": j,
                    }
                )

        df = pd.DataFrame(all_data)
        os.makedirs(savepath, exist_ok=True)
        df.to_csv(f"{savepath}/{types}_data.csv", index=False)
        plt.plot([0, 1], [0, 1], color="black", lw=lw, linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(title)
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(savepath, f"auc_{types}.png"))
        plt.savefig(os.path.join(savepath, f"auc_{types}.pdf"))
        plt.close()

    # Model and training hyperparameters (defaults preserve the original run)
    max_input_size = MAX_MODEL_POSITIONS
    max_lr = learning_rate
    geneformer_batch_size = batch_size
    lr_schedule_fn = "linear"
    warmup_steps = 500
    optimizer = "adamw"

    training_args = {
        "learning_rate": max_lr,
        "do_train": True,
        "eval_strategy": "no",
        "save_strategy": "epoch",
        "logging_steps": 100,
        "group_by_length": True,
        "length_column_name": "length",
        "disable_tqdm": False,
        "lr_scheduler_type": lr_schedule_fn,
        "warmup_steps": warmup_steps,
        "weight_decay": 0.001,
        "per_device_train_batch_size": geneformer_batch_size,
        "per_device_eval_batch_size": geneformer_batch_size,
        "num_train_epochs": epochs,
        "seed": seed,
        "data_seed": seed,
    }

    # Construct output directory with datestamp and hyperparameters. alpha/beta
    # are part of the name and of run_config.json so runs cannot collide.
    current_date = datetime.datetime.now()
    datestamp = f"{str(current_date.year)[-2:]}{current_date.month:02d}{current_date.day:02d}"
    training_output_dir = (
        f"{result_dir}/multi_{tasks}_group_fullGene_{datestamp}_geneformer_GeneClassifier_"
        f"N1network_L{max_input_size}_B{geneformer_batch_size}_LR{max_lr}_LS{lr_schedule_fn}_"
        f"WU{warmup_steps}_E{epochs}_O{optimizer}_n{subsample_size}_F{freeze_layers}_"
        f"ResetEmbed{str(reset_embedding)}_a{alpha:g}_b{beta:g}/"
    )

    ksplit_model_test = os.path.join(training_output_dir, "ksplit0/models/pytorch_model.bin")
    if os.path.isfile(ksplit_model_test):
        raise Exception("Model already saved to this directory.")

    os.makedirs(training_output_dir, exist_ok=True)
    dataset_path = os.path.join(training_dir, f"{organ}.dataset")
    run_config = {
        "organ": organ,
        "tasks": tasks,
        "alpha_cell_loss": float(alpha),
        "beta_gene_loss": float(beta),
        "loss_formula": "alpha * loss_cell + beta * loss_gene",
        "cls_init_formula": CLS_INIT_FORMULA,
        "cls_gene_token_count": len(gene_token_ids),
        "cls_sasp_token_count": len(sasp_token_ids),
        "max_model_positions": MAX_MODEL_POSITIONS,
        "max_gene_tokens": MAX_GENE_TOKENS,
        "metadata_mode": metadata_mode,
        # Portable by default: no absolute caller paths are recorded.
        "pretrained_model": (
            pretrained_model
            if metadata_mode == "full"
            else portable_path(pretrained_model, os.getcwd())
        ),
        "reference_root": (
            reference_root
            if metadata_mode == "full"
            else portable_path(reference_root, os.getcwd())
        ),
        "dataset": (
            dataset_path
            if metadata_mode == "full"
            else portable_path(dataset_path, data_root)
        ),
        "freeze_layers": freeze_layers,
        "epochs": epochs,
        "learning_rate": max_lr,
        "batch_size": geneformer_batch_size,
        "subsample_size": subsample_size,
        "seed": seed,
        "deterministic": bool(deterministic),
    }
    config_path = os.path.join(training_output_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, sort_keys=True)
    print(
        f"[config] organ={organ} alpha={alpha:g} beta={beta:g} "
        f"epochs={epochs} output_dir={training_output_dir}"
    )

    # Run cross-validation
    cells, genes = cross_validate(
        subsampled_train_dataset,
        targets,
        labels,
        nsplits,
        subsample_size,
        training_args,
        freeze_layers,
        training_output_dir,
        num_proc=num_proc,
    )

    # Plot aggregated ROC curves and save results
    if tasks != "regression":
        bundled_data1 = [(cells[1], cells[2], cells[3], cells[4], "Geneformer", "red")]
        bundled_data2 = [(genes[1], genes[2], genes[3], genes[4], "Geneformer", "red")]
        plot_ROC(bundled_data1, "Dosage Sensitive vs Insensitive TFs", training_output_dir, "cell")
        plot_ROC(bundled_data2, "Dosage Sensitive vs Insensitive TFs", training_output_dir, "gene")
    else:
        bundled_data2 = [(genes[1], genes[2], genes[3], genes[4], "Geneformer", "red")]
        plot_ROC(bundled_data2, "Dosage Sensitive vs Insensitive TFs", training_output_dir, "gene")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train RESTage with a virtual CLS token and configurable "
        "alpha/beta loss weights.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--organ",
        required=True,
        help="Cohort/organ name under <data-root>/senescence",
    )
    parser.add_argument(
        "--cl-num",
        type=int,
        default=None,
        help="Number of SASP/cytokine seed genes (first pos_P rows); read from "
        "data_information.csv when omitted",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Cell-loss weight in loss = alpha * loss_cell + beta * loss_gene",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Gene-loss weight in loss = alpha * loss_cell + beta * loss_gene",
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
        "--result-root",
        default="check",
        help="Root directory for training outputs",
    )
    parser.add_argument(
        "--pretrained-model",
        default="demo_model",
        help="Directory containing the pretrained Geneformer backbone",
    )
    parser.add_argument(
        "--tasks",
        choices=("class", "regression"),
        default="class",
        help="Task type",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=5e-2)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--subsample-size", type=int, default=10_000)
    parser.add_argument("--freeze-layers", type=int, default=4)
    parser.add_argument("--num-proc", type=int, default=1)
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("RESTAGE_SEED", "42")),
        help="Seed for random/numpy/torch/transformers and the Trainer",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable torch.use_deterministic_algorithms and disable cuDNN "
        "autotuning (off by default)",
    )
    parser.add_argument(
        "--metadata-mode",
        choices=("portable", "full"),
        default="portable",
        help="How paths are stored in run_config.json: 'portable' stores "
        "relative paths/basenames, 'full' stores the exact caller paths",
    )
    args = parser.parse_args(argv)
    if args.alpha < 0 or args.beta < 0:
        parser.error("--alpha and --beta must be non-negative")
    return args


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
        alpha=args.alpha,
        beta=args.beta,
        data_root=args.data_root,
        result_root=args.result_root,
        pretrained_model=args.pretrained_model,
        reference_root=args.reference_root or None,
        tasks=args.tasks,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        subsample_size=args.subsample_size,
        freeze_layers=args.freeze_layers,
        num_proc=args.num_proc,
        seed=args.seed,
        deterministic=args.deterministic,
        metadata_mode=args.metadata_mode,
    )
