#!/usr/bin/env python3
"""Focused tests for the RESTage STEP 2 virtual-CLS and alpha/beta changes.

Run from the repository root with an interpreter that has torch/transformers::

    python -m unittest discover -s main_code/STEP2_training/tests -v
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import pandas as pd

STEP2_DIR = Path(__file__).resolve().parents[1]
if str(STEP2_DIR) not in sys.path:
    sys.path.insert(0, str(STEP2_DIR))

from cls_tokens import build_cls_token_sets  # noqa: E402
from metadata_utils import portable_path, portable_tokens  # noqa: E402
from sequence_utils import (  # noqa: E402
    MAX_GENE_TOKENS,
    MAX_MODEL_POSITIONS,
    build_cell_labels,
    build_gene_labels,
    cap_dataset_example,
    cap_input_ids,
)

try:
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    import model as restage_model

    HAS_TORCH = True
except Exception as exc:  # pragma: no cover - environment dependent
    HAS_TORCH = False
    TORCH_IMPORT_ERROR = exc


class SequenceUtilsTests(unittest.TestCase):
    def test_cap_reserves_one_position_for_cls(self):
        self.assertEqual(MAX_MODEL_POSITIONS, 2048)
        self.assertEqual(MAX_GENE_TOKENS, 2047)

        example = {"input_ids": list(range(2049)), "length": 2049}
        capped = cap_dataset_example(example)
        self.assertEqual(len(capped["input_ids"]), 2047)
        self.assertEqual(capped["length"], 2047)
        self.assertEqual(capped["input_ids"][-1], 2046)

    def test_build_gene_labels_truncates_before_labelling(self):
        label_dict = {2046: 1, 2047: 0}
        labels = build_gene_labels(list(range(2049)), label_dict)
        self.assertEqual(labels.shape, (2047,))
        # The gene at position 2047 is truncated and must not contribute.
        self.assertEqual(labels[2046], 1)
        self.assertEqual(labels[0], -100)

    def test_build_cell_labels_repeats_cell_label(self):
        labels = build_cell_labels(5, 1)
        self.assertEqual(labels.tolist(), [1, 1, 1, 1, 1])

    def test_build_cell_labels_preserves_fractional_targets(self):
        labels = build_cell_labels(3, 12.5)
        self.assertEqual(labels.dtype.kind, "f")
        self.assertEqual(labels.tolist(), [12.5, 12.5, 12.5])

    def test_cap_input_ids_rejects_bad_limit(self):
        with self.assertRaises(ValueError):
            cap_input_ids([1, 2], max_gene_tokens=0)


class MetadataUtilsTests(unittest.TestCase):
    def test_portable_path_uses_relative_or_basename(self):
        self.assertEqual(portable_path("/a/b/c.txt", "/a/b"), "c.txt")
        self.assertEqual(portable_path("/a/b/c.txt", "/x"), "c.txt")
        self.assertEqual(portable_path("relative/c.txt", "/x"), "relative/c.txt")

    def test_portable_tokens_redact_absolute_paths(self):
        self.assertEqual(
            portable_tokens(["/a/b", "rel", "--flag", "/a/b/c.txt"]),
            ["b", "rel", "--flag", "c.txt"],
        )

    def test_resolve_reference_asset_prefers_data_root(self):
        from metadata_utils import resolve_reference_asset

        with tempfile.TemporaryDirectory() as data_root, tempfile.TemporaryDirectory() as reference_root:
            with open(os.path.join(data_root, "asset.txt"), "w", encoding="utf-8") as handle:
                handle.write("data")
            with open(os.path.join(reference_root, "asset.txt"), "w", encoding="utf-8") as handle:
                handle.write("reference")
            resolved = resolve_reference_asset(data_root, reference_root, "asset.txt")
            self.assertEqual(resolved, os.path.join(data_root, "asset.txt"))

            os.remove(resolved)
            fallback = resolve_reference_asset(data_root, reference_root, "asset.txt")
            self.assertEqual(fallback, os.path.join(reference_root, "asset.txt"))

    def test_resolve_reference_asset_reports_missing(self):
        from metadata_utils import resolve_reference_asset

        with tempfile.TemporaryDirectory() as data_root, tempfile.TemporaryDirectory() as reference_root:
            with self.assertRaises(FileNotFoundError):
                resolve_reference_asset(data_root, reference_root, "absent.txt")


class ClsTokenSetTests(unittest.TestCase):
    def test_sasp_ids_follow_pos_p_prefix_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pos_P.csv")
            pd.DataFrame(
                {"SYMBOL": ["CY1", "CY2", "TARGET"], "ENSEMBL": ["e1", "e2", "e3"]}
            ).to_csv(path, index=False)
            token_dictionary = {
                "<pad>": 0,
                "<mask>": 1,
                "e1": 10,
                "e2": 11,
                "e3": 12,
            }
            genes, sasp, special = build_cls_token_sets(path, 2, token_dictionary)
        self.assertEqual(sasp, [10, 11])  # first cy_num entries, file order
        self.assertEqual(genes, [10, 11, 12])  # special ids excluded
        self.assertEqual(special, {0, 1})

    def test_empty_sasp_set_fails_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pos_P.csv")
            pd.DataFrame(
                {"SYMBOL": ["X"], "ENSEMBL": ["not-in-dictionary"]}
            ).to_csv(path, index=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with self.assertRaises(ValueError):
                    build_cls_token_sets(path, 1, {"<pad>": 0, "e1": 1})


@unittest.skipUnless(HAS_TORCH, f"torch/transformers unavailable: {globals().get('TORCH_IMPORT_ERROR')}")
class RestageModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.config = BertConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=2048,
            num_labels=2,
            pad_token_id=0,
        )
        backbone = BertForSequenceClassification(cls.config)
        state = backbone.state_dict()
        state["bert.embeddings.word_embeddings.weight"] = (
            torch.arange(64 * 32, dtype=torch.float32).reshape(64, 32) / 100.0
        )
        backbone.load_state_dict(state)
        cls.backbone_dir = os.path.join(cls.tmp, "backbone")
        backbone.save_pretrained(cls.backbone_dir)
        cls.backbone = backbone
        cls.gene_ids = [2, 3]
        cls.sasp_ids = [4]
        cls.exclude_ids = [0, 1]

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.tmp, ignore_errors=True)

    def make_model(self, **kwargs):
        params = {
            "cls_init_gene_token_ids": self.gene_ids,
            "cls_init_sasp_token_ids": self.sasp_ids,
            "cls_init_exclude_token_ids": self.exclude_ids,
        }
        params.update(kwargs)
        return restage_model.RESTage(
            self.config, [2, 2], modelpath=self.backbone_dir, **params
        )

    def test_data_collator_aligns_variable_length_sequences(self):
        from data_collator import RestageDataCollator

        collator = RestageDataCollator(pad_token_id=0)
        features = [
            {"input_ids": [2, 3, 4], "labels": ([1, -100, 0], [1, 1, 1])},
            {"input_ids": [5, 6], "labels": ([0, 1], [0, 0])},
        ]
        batch = collator(features)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 3))
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1], [1, 1, 0]])
        self.assertEqual(tuple(batch["labels"].shape), (2, 2, 3))
        self.assertEqual(batch["labels"][1, 0].tolist(), [0, 1, -100])
        self.assertEqual(batch["labels"][1, 1].tolist(), [0, 0, 0])

    def test_data_collator_preserves_fractional_cell_labels(self):
        from data_collator import RestageDataCollator

        collator = RestageDataCollator(pad_token_id=0)
        features = [
            {"input_ids": [2, 3], "labels": ([1, 0], [12.5, 12.5])},
            {"input_ids": [4], "labels": ([0], [7.25])},
        ]
        batch = collator(features)
        self.assertEqual(batch["labels"].dtype, torch.float32)
        self.assertEqual(batch["labels"][0, 1].tolist(), [12.5, 12.5])
        self.assertEqual(batch["labels"][1, 1].tolist(), [7.25, 7.25])
        # Gene row keeps class ids and padded ignore index.
        self.assertEqual(batch["labels"][1, 0].tolist(), [0.0, -100.0])

    def test_regression_loss_accepts_fractional_cell_targets(self):
        config = BertConfig(**self.config.to_dict())
        # The shared class config may have cached the classification task from
        # earlier tests; regression needs a clean problem type.
        config.problem_type = None
        model = restage_model.RESTage(
            config,
            [2, 1],
            modelpath=self.backbone_dir,
            alpha=1.0,
            beta=0.0,
            cls_init_gene_token_ids=self.gene_ids,
            cls_init_sasp_token_ids=self.sasp_ids,
            cls_init_exclude_token_ids=self.exclude_ids,
        )
        gene_ids = torch.randint(2, 64, (2, 4))
        labels = torch.tensor(
            [
                [[0, 1, -100, -100], [12.5, 12.5, 12.5, 12.5]],
                [[0, 1, -100, -100], [7.25, 7.25, 7.25, 7.25]],
            ],
            dtype=torch.float32,
        )
        outputs = model(input_ids=gene_ids, labels=labels)
        expected = torch.nn.functional.mse_loss(
            outputs["cls"].logits.squeeze(), torch.tensor([0.125, 0.0725])
        )
        self.assertTrue(torch.allclose(outputs["cls"].loss, expected, atol=1e-6))
        self.assertFalse(torch.isnan(outputs["loss"]))

    def test_cls_initialization_matches_documented_formula(self):
        model = self.make_model()
        weight = model.bert.get_input_embeddings().weight
        expected = 0.5 * (weight[self.gene_ids].mean(dim=0) + weight[4])
        self.assertTrue(torch.allclose(model.cls_token_embedding, expected))

    def test_cls_initialization_excludes_special_ids_and_duplicates(self):
        model = self.make_model(
            cls_init_gene_token_ids=[2, 3, 2, 0, 1],
            cls_init_sasp_token_ids=[4, 0],
        )
        weight = model.bert.get_input_embeddings().weight
        expected = 0.5 * (weight[[2, 3]].mean(dim=0) + weight[4])
        self.assertTrue(torch.allclose(model.cls_token_embedding, expected))

    def test_empty_sasp_ids_raise(self):
        with self.assertRaises(ValueError):
            self.make_model(cls_init_sasp_token_ids=[])
        weight = self.make_model().bert.get_input_embeddings().weight
        with self.assertRaises(ValueError):
            restage_model.compute_cls_initial_embedding(weight, [2], [], [0, 1])

    def test_partial_cls_init_arguments_raise(self):
        with self.assertRaises(ValueError):
            self.make_model(cls_init_sasp_token_ids=None)

    def test_pretrained_encoder_weights_are_preserved(self):
        model = self.make_model()
        weight = model.bert.get_input_embeddings().weight
        reference = self.backbone.bert.get_input_embeddings().weight
        self.assertTrue(torch.allclose(weight[5], reference[5]))
        self.assertFalse(torch.allclose(weight[5], torch.zeros_like(weight[5])))

    def test_cls_is_prepended_and_attention_mask_is_one(self):
        model = self.make_model()
        gene_ids = torch.randint(2, 64, (2, 5))
        mask = torch.ones_like(gene_ids)
        gene_embeds = model.bert.get_input_embeddings()(gene_ids)
        embeds, new_mask = model._prepend_cls(gene_embeds, mask)

        self.assertEqual(embeds.shape, (2, 6, self.config.hidden_size))
        self.assertEqual(new_mask.shape, (2, 6))
        self.assertTrue(new_mask[:, 0].eq(1).all())
        self.assertTrue(
            torch.allclose(embeds[:, 0, :], model.cls_token_embedding.expand(2, -1))
        )

    def test_forward_shapes_and_alpha_beta_weighting(self):
        model = self.make_model()
        model.loss_alpha = 2.0
        model.loss_beta = 3.0

        gene_ids = torch.randint(2, 64, (2, 5))
        attention_mask = torch.ones_like(gene_ids)
        labels = torch.stack(
            [torch.randint(0, 2, (2, 5)), torch.ones(2, 5, dtype=torch.long)],
            dim=1,
        )
        outputs = model(
            input_ids=gene_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_attentions=True,
        )

        self.assertEqual(outputs["token"].logits.shape, (2, 5, 2))
        self.assertEqual(outputs["cls"].logits.shape, (2, 2))
        expected_loss = (
            2.0 * outputs["cls"].loss + 3.0 * outputs["token"].loss
        )
        self.assertTrue(torch.allclose(outputs["loss"], expected_loss))

    def test_gene_length_limit_reserves_cls_position(self):
        model = self.make_model()
        with torch.no_grad():
            model(input_ids=torch.randint(2, 64, (1, MAX_GENE_TOKENS)))
        with self.assertRaises(ValueError):
            model(input_ids=torch.randint(2, 64, (1, MAX_GENE_TOKENS + 1)))

    def test_strip_cls_from_attentions(self):
        layer = torch.zeros(1, 1, 4, 4)
        layer[0, 0, 0, :] = 99.0  # CLS row
        layer[0, 0, :, 0] = 77.0  # CLS column
        layer[0, 0, 1, 2] = 5.0  # gene -> gene entry
        stripped = restage_model.strip_cls_from_attentions((layer,))[0]
        self.assertEqual(tuple(stripped.shape), (1, 1, 3, 3))
        self.assertEqual(float(stripped[0, 0, 0, 1]), 5.0)
        self.assertEqual(float(stripped.max()), 5.0)

    def test_attention_positions_map_to_input_gene_ids(self):
        model = self.make_model()
        gene_ids = torch.randint(2, 64, (1, 7))
        with torch.no_grad():
            outputs = model(input_ids=gene_ids, output_attentions=True)
        stripped = restage_model.strip_cls_from_attentions(
            outputs["cls"].attentions
        )
        # Shape checks stay on the tensor: the test does not need the numpy
        # bridge, so it also runs where torch and numpy have different ABIs.
        matrix = stripped[0][0].mean(dim=0)
        self.assertEqual(tuple(matrix.shape), (gene_ids.size(1), gene_ids.size(1)))

        token_to_symbol = {
            int(token): f"G{int(token)}" for token in gene_ids[0].tolist()
        }
        symbols = [token_to_symbol[int(token)] for token in gene_ids[0].tolist()]
        self.assertEqual(len(symbols), matrix.shape[0])

    def test_full_checkpoint_restores_cls_parameter(self):
        model = self.make_model()
        checkpoint = os.path.join(self.tmp, "full.pt")
        torch.save(model.state_dict(), checkpoint)

        reloaded = self.make_model()
        restage_model.load_restage_checkpoint(reloaded, checkpoint)
        self.assertTrue(
            torch.allclose(
                reloaded.cls_token_embedding, model.cls_token_embedding
            )
        )
        self.assertTrue(
            torch.allclose(
                reloaded.classifier.weight, model.classifier.weight
            )
        )

    def test_legacy_checkpoint_initializes_cls_with_warning(self):
        model = self.make_model()
        legacy = {
            key: value
            for key, value in model.state_dict().items()
            if key != restage_model.CLS_TOKEN_EMBEDDING_KEY
        }
        checkpoint = os.path.join(self.tmp, "legacy.pt")
        torch.save(legacy, checkpoint)

        reloaded = self.make_model(
            cls_init_gene_token_ids=None, cls_init_sasp_token_ids=None
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            restage_model.load_restage_checkpoint(
                reloaded,
                checkpoint,
                cls_init_gene_token_ids=self.gene_ids,
                cls_init_sasp_token_ids=self.sasp_ids,
                cls_init_exclude_token_ids=self.exclude_ids,
            )
        self.assertTrue(
            any("cls_token_embedding" in str(item.message) for item in caught)
        )
        weight = reloaded.bert.get_input_embeddings().weight
        expected = 0.5 * (weight[self.gene_ids].mean(dim=0) + weight[4])
        self.assertTrue(torch.allclose(reloaded.cls_token_embedding, expected))

    def test_legacy_checkpoint_without_ids_raises(self):
        model = self.make_model()
        legacy = {
            key: value
            for key, value in model.state_dict().items()
            if key != restage_model.CLS_TOKEN_EMBEDDING_KEY
        }
        checkpoint = os.path.join(self.tmp, "legacy_no_ids.pt")
        torch.save(legacy, checkpoint)
        with self.assertRaises(ValueError):
            restage_model.load_restage_checkpoint(self.make_model(), checkpoint)

    def test_checkpoint_mismatches_are_reported(self):
        model = self.make_model()

        unexpected = dict(model.state_dict())
        unexpected["bogus.weight"] = torch.zeros(1)
        unexpected_path = os.path.join(self.tmp, "unexpected.pt")
        torch.save(unexpected, unexpected_path)
        with self.assertRaises(ValueError):
            restage_model.load_restage_checkpoint(
                self.make_model(), unexpected_path
            )

        missing = dict(model.state_dict())
        missing.pop("classifier.weight")
        missing_path = os.path.join(self.tmp, "missing.pt")
        torch.save(missing, missing_path)
        with self.assertRaises(ValueError):
            restage_model.load_restage_checkpoint(
                self.make_model(),
                missing_path,
                cls_init_gene_token_ids=self.gene_ids,
                cls_init_sasp_token_ids=self.sasp_ids,
                cls_init_exclude_token_ids=self.exclude_ids,
            )

    def test_checkpoint_directory_is_supported(self):
        model = self.make_model()
        checkpoint_dir = os.path.join(self.tmp, "checkpoint_dir")
        os.makedirs(checkpoint_dir)
        torch.save(
            model.state_dict(), os.path.join(checkpoint_dir, "pytorch_model.bin")
        )
        reloaded = self.make_model()
        restage_model.load_restage_checkpoint(reloaded, checkpoint_dir)
        self.assertTrue(
            torch.allclose(
                reloaded.cls_token_embedding, model.cls_token_embedding
            )
        )


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.runner = str(STEP2_DIR / "run_alpha_beta.py")
        self.stub = str(STEP2_DIR / "tests" / "stub_trainer.py")

    def run_runner(self, *args):
        command = [sys.executable, self.runner]
        command.extend(args)
        return subprocess.run(command, capture_output=True, text=True)

    def test_dry_run_prints_grid_without_starting_training(self):
        output_root = os.path.join(self.tmp, "dry")
        result = self.run_runner(
            "--training-script",
            self.stub,
            "--organ",
            "demo",
            "--pairs",
            "1:1",
            "0.5:2",
            "--output-root",
            output_root,
            "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("alpha=1 beta=1", result.stdout)
        self.assertIn("alpha=0.5 beta=2", result.stdout)
        self.assertFalse(os.path.exists(os.path.join(output_root, "runs.json")))
        self.assertFalse(os.path.exists(os.path.join(output_root, "logs")))

    def test_arguments_are_forwarded_and_result_dirs_are_unique(self):
        output_root = os.path.join(self.tmp, "forward")
        records = os.path.join(self.tmp, "records.jsonl")
        config_path = os.path.join(self.tmp, "config.json")
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "organ": "demo",
                    "data_root": "DATA_ROOT",
                    "cl_num": 7,
                    "out": records,
                },
                handle,
            )

        result = self.run_runner(
            "--training-script",
            self.stub,
            "--dataset-config",
            config_path,
            "--organ",
            "demo",
            "--pairs",
            "1:2",
            "3:4",
            "--output-root",
            output_root,
            "--extra-arg",
            "--epochs 5",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        with open(records, "r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["alpha"], 1.0)
        self.assertEqual(rows[0]["beta"], 2.0)
        self.assertEqual(rows[1]["alpha"], 3.0)
        self.assertEqual(rows[1]["beta"], 4.0)
        self.assertEqual(rows[0]["data_root"], "DATA_ROOT")
        self.assertEqual(rows[0]["cl_num"], 7)
        self.assertEqual(rows[0]["epochs"], 5)
        self.assertNotEqual(rows[0]["result_root"], rows[1]["result_root"])

        with open(os.path.join(output_root, "runs.json"), "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["failures"], 0)
        self.assertEqual([run["status"] for run in manifest["runs"]], ["ok", "ok"])

    def test_failed_job_produces_nonzero_exit(self):
        output_root = os.path.join(self.tmp, "failure")
        config_path = os.path.join(self.tmp, "failing_config.json")
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump({"organ": "demo", "fail": True}, handle)

        result = self.run_runner(
            "--training-script",
            self.stub,
            "--dataset-config",
            config_path,
            "--pairs",
            "1:1",
            "--output-root",
            output_root,
        )
        self.assertEqual(result.returncode, 1)
        with open(os.path.join(output_root, "runs.json"), "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["failures"], 1)
        self.assertEqual(manifest["runs"][0]["status"], "failed")

    def test_portable_metadata_omits_absolute_caller_paths(self):
        output_root = os.path.join(self.tmp, "portable")
        config_path = os.path.join(self.tmp, "portable_config.json")
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump({"organ": "demo", "data_root": self.tmp}, handle)

        result = self.run_runner(
            "--training-script",
            self.stub,
            "--dataset-config",
            config_path,
            "--pairs",
            "1:1",
            "--output-root",
            output_root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        with open(os.path.join(output_root, "runs.json"), "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        serialized = json.dumps(manifest)
        self.assertNotIn(self.tmp, serialized)
        self.assertEqual(manifest["metadata_mode"], "portable")
        self.assertEqual(manifest["interpreter"], os.path.basename(sys.executable))
        self.assertFalse(os.path.isabs(manifest["training_script"]))
        self.assertEqual(manifest["runs"][0]["result_dir"], "alpha_1_beta_1")
        self.assertEqual(manifest["runs"][0]["log"], "logs/alpha_1_beta_1.log")
        self.assertFalse(
            any(os.path.isabs(token) for token in manifest["runs"][0]["command"])
        )
        self.assertNotIn("/home/", serialized)

    def test_portable_tokens_redacts_equals_path(self):
        self.assertEqual(
            portable_tokens(["--config=/home/private/run.json"]),
            ["--config=run.json"],
        )

    def test_full_metadata_mode_keeps_exact_paths(self):
        output_root = os.path.join(self.tmp, "full")
        result = self.run_runner(
            "--training-script",
            self.stub,
            "--organ",
            "demo",
            "--pairs",
            "1:1",
            "--output-root",
            output_root,
            "--metadata-mode",
            "full",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(os.path.join(output_root, "runs.json"), "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["interpreter"], sys.executable)
        self.assertEqual(manifest["runs"][0]["result_dir"], os.path.join(output_root, "alpha_1_beta_1"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
