#!/usr/bin/env python3
"""Stub training entry point used by run_alpha_beta tests.

Records the arguments it receives and optionally fails, without importing
torch/geneformer.
"""

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--organ")
parser.add_argument("--alpha", type=float)
parser.add_argument("--beta", type=float)
parser.add_argument("--result-root")
parser.add_argument("--out")
parser.add_argument("--data-root")
parser.add_argument("--cl-num", type=int)
parser.add_argument("--epochs", type=int)
parser.add_argument("--fail", action="store_true")
args = parser.parse_args()

record = {
    "organ": args.organ,
    "alpha": args.alpha,
    "beta": args.beta,
    "result_root": args.result_root,
    "data_root": args.data_root,
    "cl_num": args.cl_num,
    "epochs": args.epochs,
}
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")

sys.exit(1 if args.fail else 0)
