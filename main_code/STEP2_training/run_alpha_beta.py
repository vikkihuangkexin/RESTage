#!/usr/bin/env python3
"""Run RESTage training for a grid of alpha/beta loss weights.

The runner is deliberately generic: it takes an interpreter, a training
script, a cohort/organ name (or a JSON dataset config), alpha/beta pairs, and
an output/log directory. Every run receives its own ``--result-root`` so runs
with different loss weights cannot collide. Execution is sequential.

Examples
--------
Dry run (prints commands, starts nothing)::

    python run_alpha_beta.py --training-script 03_train_multitask.py \
        --organ "<organ>" --pairs 1:1 0.5:1 0.5:2 --output-root runs/<organ> --dry-run

Real run with extra training arguments::

    python run_alpha_beta.py --training-script 03_train_multitask.py \
        --organ "<organ>" --pairs 1:1 2:1 --output-root runs/<organ> \
        --extra-arg "--epochs 3" --extra-arg "--batch-size 8"
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from typing import Dict, List, Sequence, Tuple

from metadata_utils import portable_path, portable_tokens


def parse_pairs(values: Sequence[str]) -> List[Tuple[float, float]]:
    """Parse ``alpha:beta`` tokens (comma-separated groups also accepted)."""
    pairs: List[Tuple[float, float]] = []
    for value in values:
        for token in value.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                raise ValueError(
                    f"Invalid pair '{token}'; expected ALPHA:BETA (for example 1:1)"
                )
            alpha_text, beta_text = token.split(":", 1)
            alpha, beta = float(alpha_text), float(beta_text)
            if alpha < 0 or beta < 0:
                raise ValueError(f"Loss weights must be non-negative: {token}")
            pairs.append((alpha, beta))
    if not pairs:
        raise ValueError("At least one alpha:beta pair is required")
    return pairs


def load_dataset_config(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return config


def config_to_cli_args(config: Dict[str, object]) -> List[str]:
    """Convert a JSON config into generic ``--key value`` CLI arguments."""
    args: List[str] = []
    for key, value in config.items():
        if key in ("alpha", "beta", "organ", "result_root"):
            continue
        if value is None:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif isinstance(value, (list, tuple)):
            for item in value:
                args.extend([flag, str(item)])
        else:
            args.extend([flag, str(value)])
    return args


def build_run_dir(output_root: str, alpha: float, beta: float) -> str:
    return os.path.join(output_root, f"alpha_{alpha:g}_beta_{beta:g}")


def _metadata_path(path, base, mode: str) -> str:
    """Render one path for run metadata (portable by default)."""
    if mode == "full" or path is None:
        return path
    return portable_path(path, base)


def _run_record(run, output_root: str, mode: str, interpreter: str, script: str):
    """Build the manifest entry for one run without leaking local paths."""
    keys = ("alpha", "beta", "status", "returncode")
    if mode == "full":
        record = {key: run[key] for key in keys if key in run}
        record.update(
            {
                "result_dir": run["result_dir"],
                "log": run["log"],
                "command": list(run["command"]),
            }
        )
        return record

    result_dir = portable_path(run["result_dir"], output_root)
    log = portable_path(run["log"], output_root)
    command = list(run["command"])
    command[0] = interpreter
    command[1] = script
    if "--result-root" in command:
        command[command.index("--result-root") + 1] = result_dir
    record = {key: run[key] for key in keys if key in run}
    record.update(
        {
            "result_dir": result_dir,
            "log": log,
            "command": portable_tokens(command),
        }
    )
    return record


def build_command(
    interpreter: str,
    training_script: str,
    organ: str,
    alpha: float,
    beta: float,
    run_dir: str,
    config_args: Sequence[str],
    extra_args: Sequence[str],
) -> List[str]:
    command = [
        interpreter,
        training_script,
        "--organ",
        organ,
        "--alpha",
        f"{alpha:g}",
        "--beta",
        f"{beta:g}",
        "--result-root",
        run_dir,
    ]
    command.extend(config_args)
    command.extend(extra_args)
    return command


def run_command(command: Sequence[str], log_path: str, env: Dict[str, str]) -> int:
    """Run one job, stream its output to the log and to stdout."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_handle:
        log_handle.write("# command: " + " ".join(shlex.quote(part) for part in command) + "\n")
        log_handle.flush()
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log_handle.write(line)
            log_handle.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        return process.wait()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Sequentially train RESTage for a grid of alpha/beta loss "
        "weights.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--training-script",
        required=True,
        help="Training entry point (for example 03_train_multitask.py)",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for the training jobs",
    )
    parser.add_argument(
        "--organ",
        default=None,
        help="Cohort/organ name forwarded as --organ",
    )
    parser.add_argument(
        "--dataset-config",
        default=None,
        help="Optional JSON file with an 'organ' key and additional training "
        "arguments (alpha/beta are taken from --pairs)",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=["1:1"],
        metavar="ALPHA:BETA",
        help="Loss-weight pairs to run sequentially",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Root directory for per-pair result directories and runs.json",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Log directory (default: <output-root>/logs)",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional training argument(s); repeatable, shell-style quoting",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        default=None,
        help="Optional value for CUDA_VISIBLE_DEVICES in the child jobs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the pair grid and commands without starting training",
    )
    parser.add_argument(
        "--metadata-mode",
        choices=("portable", "full"),
        default="portable",
        help="How paths are stored in runs.json: 'portable' stores relative "
        "paths/basenames, 'full' stores the exact caller paths",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failed job (exit code is nonzero either way)",
    )
    args = parser.parse_args(argv)

    if args.dataset_config:
        config = load_dataset_config(args.dataset_config)
        if not args.organ:
            args.organ = config.get("organ")
    if not args.organ:
        parser.error("--organ is required (or provide 'organ' in --dataset-config)")

    try:
        args.pairs_parsed = parse_pairs(args.pairs)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    config_args: List[str] = []
    if args.dataset_config:
        config_args = config_to_cli_args(load_dataset_config(args.dataset_config))

    extra_args: List[str] = []
    for raw in args.extra_arg:
        extra_args.extend(shlex.split(raw))

    log_dir = args.log_dir or os.path.join(args.output_root, "logs")
    env = dict(os.environ)
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)

    runs = []
    for alpha, beta in args.pairs_parsed:
        run_dir = build_run_dir(args.output_root, alpha, beta)
        command = build_command(
            args.python,
            args.training_script,
            args.organ,
            alpha,
            beta,
            run_dir,
            config_args,
            extra_args,
        )
        log_path = os.path.join(log_dir, f"alpha_{alpha:g}_beta_{beta:g}.log")
        runs.append(
            {
                "alpha": alpha,
                "beta": beta,
                "result_dir": run_dir,
                "log": log_path,
                "command": command,
            }
        )

    if args.dry_run:
        print(f"[dry-run] organ={args.organ} pairs={len(runs)}")
        print("[dry-run] requested pair grid:")
        for run in runs:
            print(f"  alpha={run['alpha']:g} beta={run['beta']:g}")
        print("[dry-run] commands:")
        for run in runs:
            print("  " + " ".join(shlex.quote(part) for part in run["command"]))
        return 0

    os.makedirs(args.output_root, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    failures = 0
    for index, run in enumerate(runs):
        print(
            f"[run] alpha={run['alpha']:g} beta={run['beta']:g} "
            f"log={run['log']}"
        )
        returncode = run_command(run["command"], run["log"], env)
        run["returncode"] = returncode
        run["status"] = "ok" if returncode == 0 else "failed"
        print(
            f"[run] alpha={run['alpha']:g} beta={run['beta']:g} -> "
            f"{run['status']} (exit {returncode})"
        )
        if returncode != 0:
            failures += 1
            if args.stop_on_error:
                for pending in runs[index + 1 :]:
                    pending["status"] = "skipped"
                break

    interpreter_record = _metadata_path(args.python, None, args.metadata_mode)
    script_record = _metadata_path(
        args.training_script, os.getcwd(), args.metadata_mode
    )
    manifest = {
        "training_script": script_record,
        "interpreter": interpreter_record,
        "organ": args.organ,
        "dataset_config": (
            _metadata_path(args.dataset_config, os.getcwd(), args.metadata_mode)
            if args.dataset_config
            else None
        ),
        "extra_args": (
            extra_args
            if args.metadata_mode == "full"
            else portable_tokens(extra_args)
        ),
        "metadata_mode": args.metadata_mode,
        "runs": [
            _run_record(
                run,
                args.output_root,
                args.metadata_mode,
                interpreter_record,
                script_record,
            )
            for run in runs
        ],
        "failures": failures,
    }
    manifest_path = os.path.join(args.output_root, "runs.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(f"[done] manifest={manifest_path} failures={failures}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
