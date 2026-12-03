"""RESTage model definitions.

Architecture
------------
Backbone
    Pretrained Geneformer BERT: 6 encoder layers, 4 attention heads, hidden
    size 256 (25426-token vocabulary). The tokenised sequence is capped at 2048
    positions, so at most 2047 gene tokens follow the virtual CLS.
Virtual CLS
    One learned vector prepended at position 0 through ``inputs_embeds``. It
    consumes no Geneformer token id and does not grow the pretrained vocabulary.
    ``CLS_initial = 0.5 * (mean(pretrained gene-token embeddings) +
    mean(pretrained SASP/cytokine-token embeddings))``; the gene mean excludes
    special tokens, and the SASP ids are the first ``cy_num`` ENSEMBL entries of
    ``pos_P.csv`` in the order written by ``01_export_seurat_arrow.R``.
    Older fine-tuned checkpoints carry no ``cls_token_embedding``; they load
    with a warning and re-derive the vector from the same formula.
Heads and loss
    ``classifier`` scores gene positions ``1:`` (per-gene labels), while
    ``classifier_cell`` scores the pooled position-0 representation. The loss is
    ``alpha * loss_cell + beta * loss_gene``; defaults ``alpha = beta = 1``
    reproduce the plain sum. Both weights are CLI options and are recorded in
    ``run_config.json`` and in the output directory name.
Return value
    ``{'loss', 'cls': SequenceClassifierOutput, 'token': TokenClassifierOutput}``.
    Attention tensors include a CLS row/column; ``strip_cls_from_attentions``
    removes it before gene-by-gene mapping.

Provenance
----------
The encoder and its BERT primitives come from the installed ``transformers``
package (Apache-2.0); this module contains only the RESTage-specific pieces
(virtual CLS, two task heads, alpha/beta loss) and the checkpoint helpers. No
BERT implementation code is copied here. See ``NOTICE`` at the repository root.

Checkpoint compatibility: the encoder is stored under the ``bert`` prefix and
the RESTage heads keep their original names, so state-dict keys written by the
previous version still load unchanged.
"""

import os
import warnings
from typing import Optional

import torch
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss
from transformers import (
    BertConfig,
    BertForSequenceClassification as PretrainedBertForSequenceClassification,
)
from transformers.modeling_outputs import (
    SequenceClassifierOutput,
    TokenClassifierOutput,
)
from transformers.modeling_utils import PreTrainedModel


class BertPreTrainedModel(PreTrainedModel):
    """Minimal base class for RESTage.

    Kept under this name for backwards compatibility of imports; it only
    declares the config class, the ``bert`` prefix and weight initialization.
    """

    config_class = BertConfig
    base_model_prefix = "bert"

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


# Name of the virtual CLS parameter in the model state dict.
CLS_TOKEN_EMBEDDING_KEY = "cls_token_embedding"

# Non-parameter buffers that older transformers versions serialized.
_IGNORED_BUFFER_KEYS = {
    "bert.embeddings.position_ids",
    "bert.embeddings.token_type_ids",
}

# Documented initialization for the virtual CLS vector:
#   CLS_initial = 0.5 * (mean(pretrained gene-token embeddings)
#                        + mean(pretrained SASP/cytokine-token embeddings))
CLS_INIT_FORMULA = (
    "0.5 * (mean(gene-token embeddings) + mean(SASP/cytokine-token embeddings))"
)


def compute_cls_initial_embedding(
    word_embeddings: torch.Tensor,
    gene_token_ids,
    sasp_token_ids,
    exclude_token_ids=None,
) -> torch.Tensor:
    """Compute the documented initial vector for the virtual CLS token.

    Parameters
    ----------
    word_embeddings:
        Pretrained token embedding matrix, shape ``(vocab_size, hidden_size)``.
    gene_token_ids:
        Token ids used for the gene mean. Duplicates are removed and ids listed
        in ``exclude_token_ids`` are ignored.
    sasp_token_ids:
        Token ids of the SASP/cytokine seed genes. Must be non-empty after
        filtering; they are derived upstream from the first ``cy_num`` entries
        of ``pos_P.csv`` (the established positive-gene order).
    exclude_token_ids:
        Special/control token ids (for example ``<pad>`` and ``<mask>``) that
        must not contribute to the gene mean.
    """
    if isinstance(word_embeddings, nn.Embedding):
        weight = word_embeddings.weight
    else:
        weight = word_embeddings
    if weight.dim() != 2:
        raise ValueError("word_embeddings must be a 2D tensor or nn.Embedding")

    excluded = {int(token_id) for token_id in (exclude_token_ids or [])}
    gene_ids = sorted({int(token_id) for token_id in gene_token_ids} - excluded)
    sasp_ids = sorted({int(token_id) for token_id in sasp_token_ids} - excluded)

    if not gene_ids:
        raise ValueError(
            "The gene-token set used for CLS initialization is empty after "
            "excluding special/control tokens."
        )
    if not sasp_ids:
        raise ValueError(
            "The SASP/cytokine token set used for CLS initialization is empty. "
            "Check that pos_P.csv exists, that cy_num is correct, and that the "
            "first cy_num ENSEMBL ids are present in the Geneformer token "
            "dictionary."
        )

    vocab_size = weight.size(0)
    out_of_range = [i for i in gene_ids + sasp_ids if i < 0 or i >= vocab_size]
    if out_of_range:
        raise ValueError(
            "Token ids out of range for the pretrained embedding matrix "
            f"(vocab_size={vocab_size}): {out_of_range[:10]}"
        )

    device = weight.device
    gene_index = torch.tensor(gene_ids, dtype=torch.long, device=device)
    sasp_index = torch.tensor(sasp_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        gene_mean = weight.index_select(0, gene_index).mean(dim=0)
        sasp_mean = weight.index_select(0, sasp_index).mean(dim=0)
    return 0.5 * (gene_mean + sasp_mean)


def strip_cls_from_attentions(attentions):
    """Remove the prepended CLS row/column from every attention matrix.

    ``attentions`` is the tuple returned by the backbone with shape
    ``(batch, heads, seq_len, seq_len)`` per layer, where ``seq_len`` includes
    the virtual CLS at position 0. Gene-by-gene maps must use positions
    ``1:`` so each remaining row/column still maps one-to-one to a gene token.
    """
    if attentions is None:
        return None
    return tuple(layer[..., 1:, 1:] for layer in attentions)


def _read_checkpoint_state_dict(checkpoint_path):
    """Load a checkpoint state dict from a file or from a model directory."""
    path = os.fspath(checkpoint_path)
    if os.path.isdir(path):
        bin_path = os.path.join(path, "pytorch_model.bin")
        safetensors_path = os.path.join(path, "model.safetensors")
        if os.path.isfile(bin_path):
            path = bin_path
        elif os.path.isfile(safetensors_path):
            from safetensors.torch import load_file

            return load_file(safetensors_path)
        else:
            raise FileNotFoundError(
                f"No pytorch_model.bin or model.safetensors found in {path}"
            )
    state_dict = torch.load(path, map_location="cpu")
    if "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]
    return state_dict


def load_restage_checkpoint(
    model,
    checkpoint_path,
    cls_init_gene_token_ids=None,
    cls_init_sasp_token_ids=None,
    cls_init_exclude_token_ids=None,
):
    """Load RESTage weights, allowing only the expected legacy CLS gap.

    Checkpoints produced before the virtual CLS exists do not contain the
    ``cls_token_embedding`` parameter. Such a checkpoint is accepted only when
    the gene/SASP token ids needed by the documented initialization formula are
    provided; the CLS vector is then initialized from the pretrained
    embeddings. Any other missing or unexpected parameter is reported as an
    error instead of being silently ignored.
    """
    state_dict = _read_checkpoint_state_dict(checkpoint_path)
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {
            key[len("module.") :]: value for key, value in state_dict.items()
        }

    model_state = model.state_dict()
    missing = [key for key in model_state if key not in state_dict]
    unexpected = [key for key in state_dict if key not in model_state]

    # Older transformers versions serialized these non-parameter buffers.
    ignored_buffers = [
        key for key in unexpected if key in _IGNORED_BUFFER_KEYS
    ]
    if ignored_buffers:
        warnings.warn(
            "Ignoring non-parameter buffer keys from an older checkpoint: "
            f"{ignored_buffers}",
            UserWarning,
            stacklevel=2,
        )
        unexpected = [key for key in unexpected if key not in ignored_buffers]

    legacy_cls_missing = CLS_TOKEN_EMBEDDING_KEY in missing
    other_missing = [key for key in missing if key != CLS_TOKEN_EMBEDDING_KEY]

    if unexpected:
        raise ValueError(
            "Checkpoint contains parameters that are not part of this RESTage "
            f"model: {unexpected[:20]}"
            + (" ..." if len(unexpected) > 20 else "")
        )
    if other_missing:
        raise ValueError(
            "Checkpoint is missing parameters of this RESTage model: "
            f"{other_missing[:20]}" + (" ..." if len(other_missing) > 20 else "")
        )
    if legacy_cls_missing:
        if cls_init_gene_token_ids is None or cls_init_sasp_token_ids is None:
            raise ValueError(
                "Checkpoint does not contain 'cls_token_embedding'. Provide "
                "cls_init_gene_token_ids and cls_init_sasp_token_ids so the CLS "
                "vector can be initialized from the pretrained embeddings, or "
                "retrain the model."
            )
        cls_vector = compute_cls_initial_embedding(
            model.bert.get_input_embeddings().weight,
            cls_init_gene_token_ids,
            cls_init_sasp_token_ids,
            cls_init_exclude_token_ids,
        )
        with torch.no_grad():
            model.cls_token_embedding.copy_(
                cls_vector.to(model.cls_token_embedding.device)
            )
        warnings.warn(
            "Legacy RESTage checkpoint has no 'cls_token_embedding'; the CLS "
            "vector was initialized with " + CLS_INIT_FORMULA + ". Retraining "
            "is required before CLS-based predictions can be interpreted.",
            UserWarning,
            stacklevel=2,
        )

    load_result = model.load_state_dict(state_dict, strict=False)
    unexpected_after = list(load_result.unexpected_keys)
    missing_after = [
        key for key in load_result.missing_keys if key != CLS_TOKEN_EMBEDDING_KEY
    ]
    if unexpected_after or missing_after:
        raise ValueError(
            "Unexpected state-dict mismatch after validation: "
            f"missing={missing_after[:20]}, unexpected={unexpected_after[:20]}"
        )
    return model


class RESTage(BertPreTrainedModel):
    """RESTage multitask model with a virtual CLS token.

    A learned CLS vector is prepended to the gene-token embeddings through
    ``inputs_embeds``; it does not occupy a Geneformer token id and does not
    grow the pretrained vocabulary. Therefore:

    * the backbone sees ``1 + n_gene_tokens`` positions (at most 2048);
    * the gene head classifies positions ``1:``, matching the unchanged
      per-gene labels;
    * the cell head reads the pooled position-0 representation (the CLS);
    * returned attention tensors contain a CLS row/column that must be removed
      with :func:`strip_cls_from_attentions` before gene-by-gene mapping.

    Losses are combined as ``loss = alpha * loss_cell + beta * loss_gene``.
    The defaults ``alpha = beta = 1`` reproduce the previous behavior.
    """

    def __init__(
        self,
        config,
        num_labels,
        modelpath,
        alpha: float = 1.0,
        beta: float = 1.0,
        cls_init_gene_token_ids=None,
        cls_init_sasp_token_ids=None,
        cls_init_exclude_token_ids=None,
    ):
        super().__init__(config)
        self.num_labels_gene = num_labels[0]
        self.num_labels_cell = num_labels[1]

        if alpha < 0 or beta < 0:
            raise ValueError(
                "alpha (cell loss weight) and beta (gene loss weight) must be "
                "non-negative"
            )
        self.loss_alpha = float(alpha)
        self.loss_beta = float(beta)

        self.bert = PretrainedBertForSequenceClassification.from_pretrained(
            modelpath,  # path to the pretrained backbone
            num_labels=2,
            output_attentions=False,
            output_hidden_states=False,
        ).bert
        classifier_dropout = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier_cell = nn.Linear(config.hidden_size, num_labels[1])
        self.classifier = nn.Linear(config.hidden_size, num_labels[0])

        # Virtual learned CLS embedding prepended at sequence position 0.
        self.cls_token_embedding = nn.Parameter(torch.zeros(config.hidden_size))
        if (cls_init_gene_token_ids is None) != (cls_init_sasp_token_ids is None):
            raise ValueError(
                "Provide both cls_init_gene_token_ids and "
                "cls_init_sasp_token_ids (or neither)."
            )
        if (
            cls_init_gene_token_ids is not None
            and cls_init_sasp_token_ids is not None
        ):
            self.initialize_cls_embedding(
                cls_init_gene_token_ids,
                cls_init_sasp_token_ids,
                cls_init_exclude_token_ids,
            )

        # Initialize only the new heads. Calling ``post_init`` here would
        # re-initialize the pretrained encoder that was just loaded, which
        # would also invalidate the CLS vector initialized from it.
        self._init_weights(self.classifier_cell)
        self._init_weights(self.classifier)

    def initialize_cls_embedding(
        self,
        gene_token_ids,
        sasp_token_ids,
        exclude_token_ids=None,
    ) -> torch.Tensor:
        """Initialize the CLS parameter from the pretrained embeddings."""
        vector = compute_cls_initial_embedding(
            self.bert.get_input_embeddings().weight,
            gene_token_ids,
            sasp_token_ids,
            exclude_token_ids,
        )
        with torch.no_grad():
            self.cls_token_embedding.copy_(
                vector.to(
                    device=self.cls_token_embedding.device,
                    dtype=self.cls_token_embedding.dtype,
                )
            )
        return vector.detach()

    def _prepend_cls(self, inputs_embeds, attention_mask=None):
        """Prepend the CLS vector and an unmasked CLS attention column."""
        batch_size = inputs_embeds.size(0)
        cls = self.cls_token_embedding.to(inputs_embeds.dtype).view(1, 1, -1)
        cls = cls.expand(batch_size, 1, -1)
        inputs_embeds = torch.cat((cls, inputs_embeds), dim=1)
        if attention_mask is not None:
            if attention_mask.dim() != 2:
                raise ValueError(
                    "attention_mask must be 2D (batch_size, gene_tokens) when "
                    "the virtual CLS is prepended by the model."
                )
            cls_mask = attention_mask.new_ones((batch_size, 1))
            attention_mask = torch.cat((cls_mask, attention_mask), dim=1)
        return inputs_embeds, attention_mask

    def forward(
            self,
            input_ids: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            token_type_ids: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            head_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ):
        r"""
        ``input_ids`` / ``inputs_embeds`` contain **gene tokens only**; the
        virtual CLS is prepended internally. ``labels`` keeps the existing
        ``(batch_size, 2, n_gene_tokens)`` layout: row 0 holds per-gene labels
        and row 1 holds the repeated cell label (integer class ids for
        classification, float targets for regression).
        """
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify either input_ids or inputs_embeds, not both.")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Specify either input_ids or inputs_embeds.")

        if labels is not None:
            if labels.dim() != 3 or labels.size(1) < 2:
                raise ValueError(
                    "labels must have shape (batch_size, 2, n_gene_tokens): "
                    "[per-gene labels, repeated cell labels]."
                )
            # Gene labels must be integer class ids even when the shared label
            # tensor is float (regression cell targets); casting keeps the
            # value exactly for the small class ids and -100.
            labels_gene = labels[:, 0, :].long()
            labels_cell = labels[:, 1][:, 0]
        else:
            labels_gene = None
            labels_cell = None

        if input_ids is not None:
            gene_length = input_ids.size(1)
        else:
            gene_length = inputs_embeds.size(1)

        max_positions = int(getattr(self.config, "max_position_embeddings", 2048))
        if gene_length + 1 > max_positions:
            raise ValueError(
                f"Input has {gene_length} gene tokens; prepending the virtual "
                f"CLS gives {gene_length + 1} positions, which exceeds "
                f"max_position_embeddings={max_positions}. Truncate gene "
                f"tokens to at most {max_positions - 1}."
            )

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if inputs_embeds is None:
            inputs_embeds = self.bert.get_input_embeddings()(input_ids)
        inputs_embeds, attention_mask = self._prepend_cls(
            inputs_embeds, attention_mask
        )

        if token_type_ids is not None:
            if token_type_ids.size(1) != gene_length:
                raise ValueError(
                    "token_type_ids must cover exactly the gene tokens; the "
                    "CLS segment is prepended by the model."
                )
            token_type_ids = torch.cat(
                (
                    token_type_ids.new_zeros((token_type_ids.size(0), 1)),
                    token_type_ids,
                ),
                dim=1,
            )
        if position_ids is not None:
            if position_ids.size(1) != gene_length:
                raise ValueError(
                    "position_ids must cover exactly the gene tokens; the CLS "
                    "position 0 is prepended by the model."
                )
            position_ids = torch.cat(
                (
                    position_ids.new_zeros((position_ids.size(0), 1)),
                    position_ids + 1,
                ),
                dim=1,
            )

        outputs = self.bert(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = outputs[0]
        # The gene tokens start at position 1, after the virtual CLS.
        gene_sequence_output = sequence_output[:, 1:, :]
        logits_gene = self.classifier(self.dropout(gene_sequence_output))

        # BertPooler reads position 0, which is now the virtual CLS.
        pooled_output = outputs[1]
        logits_cell = self.classifier_cell(self.dropout(pooled_output))

        loss_gene = None
        if labels_gene is not None:
            if labels_gene.size(1) != gene_length:
                raise ValueError(
                    "Per-gene labels must match the gene-token sequence after "
                    f"truncation: got {labels_gene.size(1)} labels for "
                    f"{gene_length} gene tokens."
                )
            loss_fct = CrossEntropyLoss()
            loss_gene = loss_fct(
                logits_gene.view(-1, self.num_labels_gene),
                labels_gene.contiguous().view(-1),
            )

        loss_cell = None
        if labels_cell is not None:
            if self.config.problem_type is None:
                if self.num_labels_cell == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels_cell > 1 and labels_cell.dtype in (
                    torch.long,
                    torch.int,
                    torch.int64,
                    torch.int32,
                ):
                    self.config.problem_type = "single_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels_cell != 1:
                    raise ValueError(
                        "RESTage regression expects one cell output; got "
                        f"num_labels_cell={self.num_labels_cell}."
                    )
                # ``float()`` keeps fractional regression targets intact when
                # the shared label tensor was built as an integer tensor.
                loss_cell = loss_fct(
                    logits_cell.squeeze(), (labels_cell.float() / 100).view(-1)
                )
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss_cell = loss_fct(
                    logits_cell.view(-1, self.num_labels_cell),
                    labels_cell.long().view(-1),
                )
            else:
                raise ValueError(
                    "Cell labels are incompatible with the configured task: "
                    f"num_labels_cell={self.num_labels_cell}, "
                    f"dtype={labels_cell.dtype}, problem_type="
                    f"{self.config.problem_type}. Use integer class ids for "
                    "classification or float targets for single-output "
                    "regression."
                )

        loss = None
        if loss_cell is not None or loss_gene is not None:
            loss = 0.0
            if loss_cell is not None:
                loss = loss + self.loss_alpha * loss_cell
            if loss_gene is not None:
                loss = loss + self.loss_beta * loss_gene

        if not return_dict:
            output = (logits_cell,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return {
            "loss": loss,
            "cls": SequenceClassifierOutput(
                loss=loss_cell,
                logits=logits_cell,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            ),
            "token": TokenClassifierOutput(
                loss=loss_gene,
                logits=logits_gene,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            ),
        }
