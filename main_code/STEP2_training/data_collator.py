"""Data collator that keeps RESTage gene and cell labels aligned.

The Hugging Face ``DataCollatorForGeneClassification`` from Geneformer treats
``labels`` as a flat per-token list. RESTage stores a nested
``(gene_labels, cell_labels)`` pair, so this collator pads ``input_ids``,
``attention_mask`` and both label rows to the same gene-token length.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from sequence_utils import IGNORE_INDEX, MAX_GENE_TOKENS


class RestageDataCollator:
    """Pad variable-length RESTage features into a batch.

    The model prepends the virtual CLS itself, so padded length is the maximum
    gene-token count in the batch (at most ``MAX_GENE_TOKENS``).
    """

    def __init__(self, pad_token_id: int, label_pad_token_id: int = IGNORE_INDEX):
        self.pad_token_id = int(pad_token_id)
        self.label_pad_token_id = int(label_pad_token_id)

    def __call__(self, features: Sequence[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        if not features:
            raise ValueError("features must not be empty")

        max_len = max(
            min(len(feature["input_ids"]), MAX_GENE_TOKENS) for feature in features
        )

        input_ids: List[List[int]] = []
        attention_masks: List[List[int]] = []
        labels: List[List[List[float]]] = []
        cell_values: List[float] = []

        for feature in features:
            ids = [int(token) for token in list(feature["input_ids"])[:max_len]]
            pad = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)

            mask = feature.get("attention_mask")
            if mask is None:
                mask = [1] * len(ids)
            mask = [int(value) for value in list(mask)[: len(ids)]]
            attention_masks.append(mask + [0] * pad)

            feature_labels = feature.get("labels")
            if feature_labels is not None and len(feature_labels) >= 2:
                gene_labels = [
                    int(value)
                    for value in list(feature_labels[0])[: len(ids)]
                ]
                gene_labels += [self.label_pad_token_id] * pad
                # Keep float regression targets; do not truncate them to int.
                cell_label = feature_labels[1][0]
                cell_values.append(float(cell_label))
                labels.append([gene_labels, [float(cell_label)] * max_len])

        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        }
        if labels:
            # Fractional cell targets (regression) require a float label
            # tensor; the model casts the gene row back to long class ids.
            has_fractional = any(value != int(value) for value in cell_values)
            dtype = torch.float32 if has_fractional else torch.long
            if not has_fractional:
                labels = [
                    [[int(value) for value in row] for row in sample]
                    for sample in labels
                ]
            batch["labels"] = torch.tensor(labels, dtype=dtype)
        return batch
