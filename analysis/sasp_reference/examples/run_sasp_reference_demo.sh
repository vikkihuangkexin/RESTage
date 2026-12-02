#!/usr/bin/env bash
# Offline smoke test for the SASP reference retrieval module.
# It uses shipped caches only, never contacts NCBI, and never deletes a
# directory that the caller supplied.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PYTHON="${PYTHON:-python3}"

# Default to a fresh temporary directory. A caller-provided OUT must either not
# exist or be empty; it is never removed.
CLEANUP=""
if [[ -n "${OUT:-}" ]]; then
    if [[ -e "$OUT" && -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
        echo "refusing to write into a non-empty OUT: $OUT" >&2
        exit 2
    fi
    mkdir -p "$OUT"
else
    OUT="$(mktemp -d "${TMPDIR:-/tmp}/sasp_reference_demo.XXXXXX")"
    CLEANUP="$OUT"
fi
trap 'if [[ -n "$CLEANUP" ]]; then rm -rf "$CLEANUP"; fi' EXIT

echo "demo output directory: $OUT"

echo "== 1. E-utilities backend, served from the shipped cache"
"$PYTHON" "$ROOT/fetch_geo_series.py" \
    --genes "$HERE/example_gene_queries.tsv" \
    --gene-column query_term \
    --limit-genes 1 \
    --max-per-gene 2 \
    --outdir "$OUT/eutils" \
    --cache-dir "$HERE/fixtures/eutils_cache" \
    --offline --strict-offline \
    --email demo@example.org

echo "== 2. HTML backend, saved series pages"
"$PYTHON" "$ROOT/fetch_geo_series.py" \
    --backend html \
    --genes "$HERE/fixtures/html_synthetic/genes.txt" \
    --page-dir "$HERE/fixtures/html_synthetic" \
    --outdir "$OUT/html" \
    --cache-dir "$OUT/html/cache" \
    --offline

echo "== 3. Release-date window over the same cached responses"
"$PYTHON" "$ROOT/fetch_geo_series.py" \
    --genes "$HERE/example_gene_queries.tsv" \
    --gene-column query_term \
    --limit-genes 1 \
    --max-per-gene 2 \
    --outdir "$OUT/dated" \
    --cache-dir "$HERE/fixtures/eutils_cache" \
    --offline --strict-offline \
    --date-from 2026-06-01 --date-to 2026-12-31 \
    --email demo@example.org

echo "== 4. Normalise a legacy table and a crawler table together"
"$PYTHON" "$ROOT/normalize_sasp_table.py" \
    --input "$OUT/eutils/geo_series_evidence.csv" \
    --input "$HERE/fixtures/legacy_geo_sasp_example.csv" \
    --aliases "$HERE/example_gene_aliases.tsv" \
    --outdir "$OUT/normalized" \
    --emit-restage-gene-list "$OUT/normalized/cytokine_list.txt" \
    --source-note "demo: shipped E-utilities cache plus a six-row legacy excerpt"

echo "== 5. Supplementary file planning, dry run with a hard limit of 5"
"$PYTHON" "$ROOT/download_geo_supplementary.py" \
    --evidence "$OUT/normalized/sasp_gene_geo_evidence.csv" \
    --outdir "$OUT/downloads" \
    --cache-dir "$HERE/fixtures/download_cache" \
    --offline --dry-run --limit 5 \
    --pattern '\.(txt|csv|gz|tar)$'

echo "== Summary"
"$PYTHON" - "$OUT" <<'PY'
import csv
import json
import os
import sys

root = sys.argv[1]
for relative in (
    "eutils/geo_series_evidence.csv",
    "eutils/geo_series_unique.csv",
    "eutils/fetch_log.csv",
    "html/geo_series_evidence.csv",
    "dated/geo_series_evidence.csv",
    "normalized/sasp_gene_list.csv",
    "normalized/sasp_gene_geo_evidence.csv",
    "normalized/sasp_unresolved_terms.csv",
    "downloads/download_manifest.csv",
):
    path = os.path.join(root, relative)
    with open(path, encoding="utf-8") as handle:
        rows = sum(1 for _ in csv.reader(handle)) - 1
    print("%-46s %4d rows" % (relative, rows))

with open(os.path.join(root, "normalized", "sasp_reference_metadata.json"),
          encoding="utf-8") as handle:
    metadata = json.load(handle)
print("genes:", metadata["counts"]["genes"],
      "unresolved terms:", metadata["counts"]["unresolved_terms"])

with open(os.path.join(root, "dated", "run_metadata.json"), encoding="utf-8") as handle:
    dated = json.load(handle)
print("date window:", dated["query"]["date_from"], "to",
      dated["query"]["date_to"],
      "| excluded outside window:", dated["counts"]["outside_date_window"])

with open(os.path.join(root, "downloads", "download_metadata.json"),
          encoding="utf-8") as handle:
    download = json.load(handle)
print("download limit:", download["limit"],
      "planned:", download["counts"]["planned"],
      "limit reached:", download["limit_reached"])

absolute = []
for base, _, files in os.walk(root):
    for name in files:
        if not name.endswith(".json"):
            continue
        path = os.path.join(base, name)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        if '"/' in text:
            absolute.append(os.path.relpath(path, root))
print("metadata files with absolute paths:", absolute or "none")
PY

echo "Demo finished."
