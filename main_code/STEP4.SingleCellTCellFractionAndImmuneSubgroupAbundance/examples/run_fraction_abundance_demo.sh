#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$(mktemp -d "${TMPDIR:-/tmp}/fraction_abundance_demo.XXXXXX")"
cleanup() { rm -rf -- "$OUT"; }
trap cleanup EXIT
${PYTHON:-python3} single_cell_fraction_abundance.py \
  --cells examples/example_annotated_cells.csv \
  --marker MARKER \
  --reference-cell-types "CD8+ T cell" \
  --t-fraction \
  --t-denominator immune \
  --denominator immune \
  --min-reference-cells 1 \
  --min-t-cells 1 \
  --outdir "$OUT"
${PYTHON:-python3} plot_single_cell_fraction_abundance.py \
  --table "$OUT/fraction_abundance.csv" \
  --cell-type "Classical monocyte" \
  --title "MARKER-positive reference vs Classical monocyte" \
  --output "$OUT/demo_pointline.png"
${PYTHON:-python3} - "$OUT" << "PY"
import sys
import pandas as pd
out = sys.argv[1]
df = pd.read_csv(out + "/fraction_abundance.csv")
t = pd.read_csv(out + "/t_fraction.csv")
assert "marker_positive_fraction" in df.columns
assert "t_fraction" in t.columns
print("demo rows", len(df), "t rows", len(t))
PY
echo "demo completed in temporary directory"
