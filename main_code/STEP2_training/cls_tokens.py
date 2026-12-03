"""Shared derivation of the token sets used to initialize the virtual CLS.

``01_export_seurat_arrow.R`` writes cytokine/SASP seed genes first in ``pos_P.csv`` and
records their count as ``cy_num``. The SASP/cytokine token ids therefore come
from the first ``cy_num`` ENSEMBL entries, in file order; that established
ordering must not be changed.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Set, Tuple

import pandas as pd


def build_cls_token_sets(
    pos_p_path,
    cy_num: int,
    token_dictionary: Dict[str, int],
) -> Tuple[List[int], List[int], Set[int]]:
    """Return ``(gene_token_ids, sasp_token_ids, special_token_ids)``.

    ``gene_token_ids`` is the documented gene population: every non-special
    gene in the pretrained Geneformer vocabulary. ``sasp_token_ids`` follows
    the ``pos_P.csv`` order. A clear error is raised if the SASP set is empty.
    """
    if cy_num < 1:
        raise ValueError("cy_num must be a positive integer")

    pos_p = pd.read_csv(pos_p_path)
    if "ENSEMBL" not in pos_p.columns:
        raise ValueError(f"{pos_p_path} must contain an ENSEMBL column")

    seed_ensembl: Sequence[str] = list(pos_p["ENSEMBL"].dropna())[:cy_num]
    if not seed_ensembl:
        raise ValueError(f"No SASP/cytokine entries found in {pos_p_path}")

    sasp_token_ids = [
        int(token_dictionary[gene])
        for gene in seed_ensembl
        if gene in token_dictionary
    ]
    missing = [gene for gene in seed_ensembl if gene not in token_dictionary]
    if missing:
        warnings.warn(
            "SASP/cytokine genes absent from the Geneformer token dictionary "
            f"(excluded from CLS initialization): {missing[:10]}"
            + (" ..." if len(missing) > 10 else ""),
            UserWarning,
            stacklevel=2,
        )
    if not sasp_token_ids:
        raise ValueError(
            "None of the first cy_num positive genes are present in the "
            "Geneformer token dictionary; cannot initialize the virtual CLS."
        )

    special_token_ids = {
        int(token_dictionary[token])
        for token in ("<pad>", "<mask>")
        if token in token_dictionary
    }
    gene_token_ids = sorted(
        {int(token_id) for token_id in token_dictionary.values()}
        - special_token_ids
    )
    return gene_token_ids, sasp_token_ids, special_token_ids
