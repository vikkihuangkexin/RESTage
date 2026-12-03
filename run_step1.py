#!/usr/bin/env python3
"""STEP 1 entry point: preprocessing and signal scoring.

Runs ``00`` → ``01`` → ``02`` → ``03`` → ``04`` with the cohort, paths and
thresholds in ``config.yaml``. Each script keeps its own CLI/env contract; this
wrapper only resolves the configuration once and passes it down as
``RESTAGE_*`` variables.

Examples
--------
    python run_step1.py --dry-run
    python run_step1.py --organ liver --data-root /data/liver --seed 42
    python run_step1.py --only 02 03
"""

from restage_runner import main

if __name__ == "__main__":
    raise SystemExit(
        main(
            "step1",
            "Run RESTage STEP 1 (QC/imputation, SASP labels, communication, activity).",
        )
    )
