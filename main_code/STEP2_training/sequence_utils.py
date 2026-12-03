"""Sequence-length and label-alignment helpers for RESTage STEP 2.

The RESTage model prepends one virtual CLS embedding to the gene-token
sequence. Therefore a model input of ``MAX_MODEL_POSITIONS`` positions holds at
most ``MAX_GENE_TOKENS`` gene tokens:

    total positions = 1 (virtual CLS) + gene tokens <= 2048
    gene tokens     = total positions - 1        <= 2047

All truncation must happen *before* per-gene labels are created so that
``input_ids``, ``length``, gene labels and attention masks stay aligned.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

# Maximum number of positions accepted by the pretrained Geneformer backbone.
MAX_MODEL_POSITIONS = 2048
# One position is reserved for the virtual CLS embedding.
MAX_GENE_TOKENS = MAX_MODEL_POSITIONS - 1
# Value ignored by the PyTorch cross-entropy losses.
IGNORE_INDEX = -100


def cap_input_ids(
    input_ids: Sequence[int], max_gene_tokens: int = MAX_GENE_TOKENS
) -> List[int]:
    """Return at most ``max_gene_tokens`` gene token ids (prefix kept)."""
    if max_gene_tokens < 1:
        raise ValueError("max_gene_tokens must be positive")
    return [int(token_id) for token_id in list(input_ids)[:max_gene_tokens]]


def cap_dataset_example(
    example: Dict[str, object], max_gene_tokens: int = MAX_GENE_TOKENS
) -> Dict[str, object]:
    """Cap one tokenized dataset example and keep ``length`` consistent.

    Intended for ``datasets.Dataset.map``; the same dictionary is returned so
    the example can be used in-place.
    """
    input_ids = cap_input_ids(example["input_ids"], max_gene_tokens)
    example["input_ids"] = input_ids
    example["length"] = len(input_ids)
    return example


def build_gene_labels(
    input_ids: Sequence[int],
    label_dict: Dict[int, int],
    max_gene_tokens: int = MAX_GENE_TOKENS,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Align per-gene labels to the truncated gene-token sequence.

    Labels are created *after* truncation, so the returned array always has the
    same length as the sequence the model actually sees (the model drops the
    CLS position from its gene logits).
    """
    capped_ids = cap_input_ids(input_ids, max_gene_tokens)
    return np.asarray(
        [int(label_dict.get(token_id, ignore_index)) for token_id in capped_ids],
        dtype=np.int64,
    )


def build_cell_labels(length: int, cell_label) -> np.ndarray:
    """Repeat one cell-level label across ``length`` gene positions.

    The dtype follows the label type: integer labels stay ``int64`` (class
    ids) while float labels keep their fractional value (regression targets).
    The model reads the first entry only; repeating keeps the existing
    cross-step label schema unchanged.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if isinstance(cell_label, (bool, np.bool_)):
        raise ValueError("cell_label must be numeric, not boolean")
    if isinstance(cell_label, (int, np.integer)):
        return np.full(int(length), int(cell_label), dtype=np.int64)
    return np.full(int(length), float(cell_label), dtype=np.float64)
