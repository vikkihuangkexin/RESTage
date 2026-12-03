#!/usr/bin/env python3
"""Tokenize expression data and merge positive/negative gene labels.

One of the 2048 model positions is reserved for the virtual CLS that the
model prepends, so the tokenized dataset is capped at ``MAX_GENE_TOKENS``
(2047) gene tokens and the ``length`` column is updated accordingly.
"""
import argparse
import os

import pandas as pd
from datasets import load_from_disk
from geneformer import TranscriptomeTokenizer

from sequence_utils import cap_dataset_example


def tokenize(organ, data_root="data_demo", input_dir=None, output_dir=None, nproc=16, file_format="loom"):
    """Run Geneformer tokenization and reserve the CLS position."""
    if input_dir is None:
        input_dir = os.path.join(data_root, "data_impute")
    if output_dir is None:
        output_dir = os.path.join(data_root, "senescence", organ, "Training")
    os.makedirs(output_dir, exist_ok=True)

    tk = TranscriptomeTokenizer(
        {
            "ID": "ID",
            "age": "age",
            "group": "group",
            "cluster_id_2": "sasp",
            "ident": "cell_type",
            "CellID": "barcode",
        },
        nproc=nproc,
    )
    tk.tokenize_data(input_dir, output_dir, organ, file_format=file_format)

    # Geneformer itself truncates at 2048 positions; reserve one for the CLS.
    dataset_path = os.path.join(output_dir, f"{organ}.dataset")
    dataset = load_from_disk(dataset_path)
    dataset = dataset.map(cap_dataset_example, num_proc=nproc)
    dataset.save_to_disk(dataset_path)
    print(f"Saved {dataset_path} with gene tokens capped at the CLS-reserved length")
    return output_dir


def merge_labels(output_dir):
    """Merge pos_P.csv and neg_P.csv into label_ensembl.csv."""
    file_pos = os.path.join(output_dir, "pos_P.csv")
    file_neg = os.path.join(output_dir, "neg_P.csv")
    file_output = os.path.join(output_dir, "label_ensembl.csv")

    df_pos = pd.read_csv(file_pos, usecols=["ENSEMBL"]).rename(
        columns={"ENSEMBL": "SASP_interaction"}
    )
    df_neg = pd.read_csv(file_neg, usecols=["ENSEMBL"]).rename(
        columns={"ENSEMBL": "non_interaction"}
    )
    df_pos = df_pos.reset_index(drop=True)
    df_neg = df_neg.reset_index(drop=True)
    pd.concat([df_pos, df_neg], axis=1).to_csv(file_output, index=False)
    return file_output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Tokenize loom/h5ad data with Geneformer and reserve one "
        "position for the RESTage virtual CLS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--organ", required=True, help="Cohort/organ name")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("RESTAGE_DATA_ROOT", "data_demo"),
        help="Data root (repository-relative or absolute; RESTAGE_DATA_ROOT "
        "is used when the flag is omitted)",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Directory containing .loom/.h5ad files (default: "
        "<data-root>/data_impute, where 01 writes seurat.impute.loom)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: "
        "<data-root>/senescence/<organ>/Training)",
    )
    parser.add_argument("--nproc", type=int, default=16)
    parser.add_argument(
        "--file-format", choices=("loom", "h5ad"), default="loom"
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    output = tokenize(
        organ=args.organ,
        data_root=args.data_root,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        nproc=args.nproc,
        file_format=args.file_format,
    )
    merge_labels(output)
