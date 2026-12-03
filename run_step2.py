#!/usr/bin/env python3
"""STEP 2 entry point: training and attention export.

Runs ``01`` → ``02`` → ``03`` → ``04``. Training hyperparameters (``alpha``,
``beta``, epochs, learning rate, batch size, seed, determinism) and the
pretrained backbone come from ``config.yaml``.

Examples
--------
    python run_step2.py --dry-run
    python run_step2.py --organ liver --data-root /data/liver --seed 42
    python run_step2.py --only 01 02
"""

from restage_runner import main

if __name__ == "__main__":
    raise SystemExit(
        main(
            "step2",
            "Run RESTage STEP 2 (label export, tokenisation, training, attention).",
        )
    )
