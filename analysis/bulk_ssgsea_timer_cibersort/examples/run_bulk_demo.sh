#!/usr/bin/env bash
# Smoke test for the portable ssGSEA / import / correlation / plot scripts.
# Requires R with GSVA and ggplot2. Does not call TIMER or CIBERSORT.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RSCRIPT="${RSCRIPT:-Rscript}"
if [[ -n "${DEMO_OUT:-}" ]]; then
  OUT="${DEMO_OUT}"
else
  OUT="$(mktemp -d "${TMPDIR:-/tmp}/ssgsea_demo_out.XXXXXX")"
fi
DEMO="$(mktemp -d "${TMPDIR:-/tmp}/ssgsea_demo_in.XXXXXX")"
trap 'rm -rf "${DEMO}"' EXIT
mkdir -p "${OUT}"

"${RSCRIPT}" "${ROOT}/examples/make_bulk_demo_inputs.R" "${DEMO}"
"${RSCRIPT}" "${ROOT}/01_build_compliance_resilience_gene_sets.R" \
  --high "${DEMO}/high_response.csv" \
  --low "${DEMO}/low_response.csv" \
  --out "${OUT}/genesets.csv" \
  --corr-min 0.3
"${RSCRIPT}" "${ROOT}/02_calculate_ssgsea_scores.R" \
  --expr "${DEMO}/expression.tsv" \
  --genesets "${OUT}/genesets.csv" \
  --out "${OUT}/ssgsea_scores.csv"
"${RSCRIPT}" "${ROOT}/03_import_timer_cibersort_results.R" \
  --in "${DEMO}/cibersort_long.csv" \
  --format long \
  --method CIBERSORT \
  --out "${OUT}/fractions_long.csv"
"${RSCRIPT}" "${ROOT}/04_correlate_scores_with_fractions.R" \
  --scores "${OUT}/ssgsea_scores.csv" \
  --fractions "${OUT}/fractions_long.csv" \
  --out "${OUT}/spearman.csv" \
  --score-cols Compliance
"${RSCRIPT}" "${ROOT}/05_plot_fraction_correlations.R" \
  --in "${OUT}/spearman.csv" \
  --out-dir "${OUT}/figures" \
  --score Compliance \
  --title Demo

# Both requested sets must be present. This is the regression check for the
# high-response and low-response filters.
awk -F',' 'NR > 1 { gsub(/"/, "", $1); seen[$1] = 1 } END {
  if (!("Compliance" in seen) || !("Resilience" in seen)) {
    print "Gene-set regression failed: expected Compliance and Resilience" > "/dev/stderr"
    exit 1
  }
}' "${OUT}/genesets.csv"

echo "Demo complete: ${OUT}"
