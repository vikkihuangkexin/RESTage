"""Shared configuration and subprocess helpers for the RESTage entry points.

Each stage is a numbered sequence of scripts that mix R and Python runtimes.
``config.yaml`` describes the cohort, the paths, and the analysis parameters;
this module turns that file into ``RESTAGE_*`` environment variables and runs
the stage scripts in order with the configured interpreters.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"

# Stage definitions: (step number, script path relative to REPO_ROOT, runtime)
STAGES: Dict[str, List[Tuple[str, str, str]]] = {
    "step1": [
        ("00", "main_code/STEP1_preprocess/00_impute_counts.R", "rscript"),
        ("01", "main_code/STEP1_preprocess/01_identify_sasp_cells.R", "rscript"),
        ("02", "main_code/STEP1_preprocess/02_score_ligand_receptor.py", "python"),
        ("03", "main_code/STEP1_preprocess/03_merge_interaction_scores.R", "rscript"),
        ("04", "main_code/STEP1_preprocess/04_score_cytokine_activity.py", "python"),
    ],
    "step2": [
        ("01", "main_code/STEP2_training/01_export_seurat_arrow.R", "rscript"),
        ("02", "main_code/STEP2_training/02_tokenize_cells.py", "python"),
        ("03", "main_code/STEP2_training/03_train_multitask.py", "python"),
        ("04", "main_code/STEP2_training/04_export_attention.py", "python"),
    ],
    "step3": [
        ("01", "main_code/STEP3_attention_filtering/01_statistical_interactions.py", "python"),
        ("02", "main_code/STEP3_attention_filtering/02_build_shap_matrix.py", "python"),
        ("03", "main_code/STEP3_attention_filtering/03_fit_linear_shap.py", "python"),
        ("04", "main_code/STEP3_attention_filtering/04_build_resilience_gene_sets.py", "python"),
    ],
}

STAGE_TITLES = {
    "step1": "STEP 1 · preprocessing and signal scoring",
    "step2": "STEP 2 · training and attention export",
    "step3": "STEP 3 · attention filtering and SHAP",
}


# --------------------------------------------------------------------- config
def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    """Read ``config.yaml``; a missing file yields the documented defaults."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Configuration file not found: {path}")
    import yaml  # imported lazily so --help works without PyYAML installed

    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must contain a mapping at the top level")
    return data


def cfg_get(config: dict, dotted: str, default=None):
    """Read ``a.b.c`` from a nested configuration mapping."""
    node = config
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def apply_overrides(config: dict, overrides: Dict[str, object]) -> dict:
    """Write dotted ``overrides`` back into the nested configuration."""
    for dotted, value in overrides.items():
        if value is None:
            continue
        node = config
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise SystemExit(f"Cannot override {dotted}: {'.'.join(keys[:-1])} is not a mapping")
        node[keys[-1]] = value
    return config


# ------------------------------------------------------------------ environment
def build_env(config: dict) -> dict:
    """Translate the configuration into ``RESTAGE_*`` variables plus runtimes."""
    env = os.environ.copy()

    def put(name: str, value) -> None:
        if value is None:
            return
        text = str(value)
        if text == "":
            return
        env[name] = text

    data_root = cfg_get(config, "paths.data_root", "data_demo")
    reference_root = cfg_get(config, "paths.reference_root")
    output_root = cfg_get(config, "paths.output_root")

    put("RESTAGE_ORGAN", cfg_get(config, "organ"))
    put("RESTAGE_DATA_ROOT", data_root)
    put("RESTAGE_REFERENCE_ROOT", reference_root)
    put("RESTAGE_RESULT_ROOT", cfg_get(config, "paths.result_root", "check"))
    put("RESTAGE_OUTPUT_ROOT", output_root or data_root)
    put("RESTAGE_ATTENTION_ROOT", cfg_get(config, "paths.attention_root", "outputs"))

    put("RESTAGE_INTER_CUTOFF", cfg_get(config, "interaction.cutoff", 0.15))
    put("RESTAGE_INTER_THRESHOLD", cfg_get(config, "interaction.label", "15"))
    put("RESTAGE_CELL", cfg_get(config, "interaction.cell_type", "T"))

    put("RESTAGE_QC_MIN_GENES", cfg_get(config, "preprocess.qc.min_genes", 200))
    put("RESTAGE_QC_MIN_COUNTS", cfg_get(config, "preprocess.qc.min_counts", 1000))
    put("RESTAGE_QC_MAX_COUNTS", cfg_get(config, "preprocess.qc.max_counts", 20000))
    put("RESTAGE_QC_MAX_MT", cfg_get(config, "preprocess.qc.max_percent_mt", 10))
    put("RESTAGE_SAVER_NCORES", cfg_get(config, "preprocess.saver_ncores", 4))
    put("RESTAGE_SASP_QUANTILE", cfg_get(config, "preprocess.sasp_quantile", 0.90))
    put("RESTAGE_AGE_CUTOFF", cfg_get(config, "preprocess.age_cutoff", 60))
    put("RESTAGE_AUCELL_CORES", cfg_get(config, "preprocess.aucell_cores", 8))

    put("RESTAGE_SEED", cfg_get(config, "training.seed", 42))
    put("RESTAGE_MODEL", cfg_get(config, "shap.model", "LR"))
    return env


def resolve(runtime: str, config: dict, env: dict, dry_run: bool = False) -> str:
    """Resolve the interpreter for a runtime key.

    A missing interpreter is fatal for a real run. During ``--dry-run`` the
    configured name is echoed instead, so the command lines can be inspected on a
    host that only has one of the two runtimes installed.
    """
    if runtime == "python":
        configured = cfg_get(config, "runtime.python", "")
        env_override = env.get("RESTAGE_PYTHON")
        fallback = sys.executable
        default_name = "python3"
    else:
        configured = cfg_get(config, "runtime.rscript", "")
        env_override = env.get("RESTAGE_RSCRIPT")
        fallback = "Rscript"
        default_name = "Rscript"

    for candidate in (env_override, str(configured)):
        if candidate:
            found = shutil.which(candidate)
            if found:
                return found
    found = shutil.which(fallback)
    if found:
        return found

    if dry_run:
        echo = str(env_override or configured or default_name)
        print(f"  # {runtime} interpreter not found; showing '{echo}'", file=sys.stderr)
        return echo

    key = "python" if runtime == "python" else "rscript"
    raise SystemExit(
        f"Cannot find the {runtime} interpreter. Set runtime.{key} in "
        f"config.yaml or add it to PATH."
    )


# --------------------------------------------------------------------- runtime
def step_command(
    stage: str,
    step: str,
    config: dict,
    env: dict,
    interpreters: Dict[str, str] | None = None,
    dry_run: bool = False,
) -> List[str]:
    """Build the command line for one stage step."""
    script = dict((s, p) for s, p, _ in STAGES[stage])
    runtimes = dict((s, r) for s, _, r in STAGES[stage])
    path = REPO_ROOT / script[step]
    if not path.is_file():
        raise SystemExit(f"Stage script not found: {path}")
    if interpreters and runtimes[step] in interpreters:
        interpreter = interpreters[runtimes[step]]
    else:
        interpreter = resolve(runtimes[step], config, env, dry_run=dry_run)
    command = [interpreter, str(path)]

    # STEP 2 scripts take explicit flags; the other stages read the environment.
    if stage == "step2" and step in {"02", "03", "04"}:
        organ = str(cfg_get(config, "organ"))
        data_root = str(cfg_get(config, "paths.data_root", "data_demo"))
        reference_root = str(cfg_get(config, "paths.reference_root", ""))
        command += ["--organ", organ, "--data-root", data_root]
        if step in {"03", "04"} and reference_root:
            command += ["--reference-root", reference_root]
        if step == "04":
            command += [
                "--model-dir", str(cfg_get(config, "training.pretrained_model", "demo_model")),
                "--output-dir", str(cfg_get(config, "paths.attention_root", "outputs")),
                "--layer-index", str(cfg_get(config, "attention.layer_idx", 5)),
                "--seed", str(cfg_get(config, "training.seed", 42)),
            ]
        if step == "03":
            command += [
                "--pretrained-model",
                str(cfg_get(config, "training.pretrained_model", "demo_model")),
                "--result-root", str(cfg_get(config, "paths.result_root", "check")),
                "--tasks", str(cfg_get(config, "training.tasks", "class")),
                "--alpha", str(cfg_get(config, "training.alpha", 1.0)),
                "--beta", str(cfg_get(config, "training.beta", 1.0)),
                "--epochs", str(cfg_get(config, "training.epochs", 10)),
                "--learning-rate", str(cfg_get(config, "training.learning_rate", 0.05)),
                "--batch-size", str(cfg_get(config, "training.batch_size", 20)),
                "--subsample-size", str(cfg_get(config, "training.subsample_size", 10000)),
                "--freeze-layers", str(cfg_get(config, "training.freeze_layers", 4)),
                "--seed", str(cfg_get(config, "training.seed", 42)),
            ]
            if cfg_get(config, "training.deterministic", False):
                command.append("--deterministic")
    return command


def run_stage(
    stage: str,
    config: dict,
    only: Sequence[str] = (),
    dry_run: bool = False,
    stop_on_error: bool = True,
) -> int:
    """Run one stage and return the number of failed steps."""
    env = build_env(config)
    steps = STAGES[stage]
    if only:
        known = {step for step, _, _ in steps}
        unknown = sorted(set(only) - known)
        if unknown:
            raise SystemExit(f"Unknown step(s) for {stage}: {', '.join(unknown)}")
        steps = [item for item in steps if item[0] in set(only)]

    print(f"{STAGE_TITLES[stage]}: {len(steps)} script(s)")
    print(f"  organ          : {cfg_get(config, 'organ')}")
    print(f"  data root      : {cfg_get(config, 'paths.data_root', 'data_demo')}")
    print(f"  reference root : {cfg_get(config, 'paths.reference_root', '')}")
    print(f"  output root    : {cfg_get(config, 'paths.output_root', '') or cfg_get(config, 'paths.data_root')}")

    # Resolve each runtime once, so a missing interpreter is reported once.
    interpreters = {
        runtime: resolve(runtime, config, env, dry_run=dry_run)
        for runtime in sorted({runtime for _, _, runtime in steps})
    }

    failures = 0
    for step, script, runtime in steps:
        command = step_command(
            stage, step, config, env, interpreters=interpreters, dry_run=dry_run
        )
        printable = " ".join(command)
        print(f"\n[{stage} {step}] {script}")
        print(f"  $ {printable}")
        if dry_run:
            continue
        result = subprocess.run(command, cwd=REPO_ROOT, env=env)
        if result.returncode != 0:
            failures += 1
            print(f"  step {step} exited with code {result.returncode}", file=sys.stderr)
            if stop_on_error:
                return failures
    return failures


# ------------------------------------------------------------------------ CLI
def build_parser(stage: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to config.yaml")
    parser.add_argument("--organ", help="Override the cohort name")
    parser.add_argument("--data-root", help="Override paths.data_root")
    parser.add_argument("--reference-root", help="Override paths.reference_root")
    parser.add_argument("--result-root", help="Override paths.result_root")
    parser.add_argument("--output-root", help="Override paths.output_root")
    parser.add_argument("--cell", help="Override interaction.cell_type")
    parser.add_argument("--inter-cutoff", type=float, help="Override interaction.cutoff")
    parser.add_argument("--inter-label", help="Override interaction.label")
    parser.add_argument("--seed", type=int, help="Override training.seed")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="STEP",
        help=f"Run only these steps of {stage} (for example --only 02 03)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue with later steps after a failure",
    )
    return parser


def cli_overrides(args: argparse.Namespace) -> Dict[str, object]:
    """Map parsed flags onto the dotted configuration keys they override."""
    return {
        "organ": args.organ,
        "paths.data_root": args.data_root,
        "paths.reference_root": args.reference_root,
        "paths.result_root": args.result_root,
        "paths.output_root": args.output_root,
        "interaction.cell_type": args.cell,
        "interaction.cutoff": args.inter_cutoff,
        "interaction.label": args.inter_label,
        "training.seed": args.seed,
    }


def main(stage: str, description: str, argv: Iterable[str] | None = None) -> int:
    """Shared entry point used by ``run_step{1,2,3}.py``."""
    args = build_parser(stage, description).parse_args(argv)
    config = load_config(args.config)
    apply_overrides(config, cli_overrides(args))

    failures = run_stage(
        stage,
        config,
        only=args.only or (),
        dry_run=args.dry_run,
        stop_on_error=not args.keep_going,
    )
    if failures:
        print(f"\n{failures} step(s) failed", file=sys.stderr)
        return 1
    print("\nAll steps finished")
    return 0
