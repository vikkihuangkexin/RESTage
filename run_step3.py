#!/usr/bin/env python3
"""STEP 3 entry point: attention filtering and SHAP validation.

Runs ``01`` → ``02`` → ``03`` → ``04``: candidate interactions from the
attention maps, SHAP design matrices, SHAP regressions, and the organ-level
resilience gene sets.

Examples
--------
    python run_step3.py --dry-run
    python run_step3.py --organ liver --cell T
    python run_step3.py --only 01 02
"""

from restage_runner import main

if __name__ == "__main__":
    raise SystemExit(
        main(
            "step3",
            "Run RESTage STEP 3 (interaction filtering, SHAP, resilience sets).",
        )
    )
