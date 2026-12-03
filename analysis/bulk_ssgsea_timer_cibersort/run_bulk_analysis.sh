#!/usr/bin/env bash
# Run bulk ssGSEA, deconvolution, association, and plotting as an independent analysis.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RSCRIPT="${RSCRIPT:-Rscript}"
OUT=""
HIGH=""
LOW=""
EXPR=""
FRACTIONS=""
FRACTION_FORMAT="wide"
FRACTION_METHOD=""
RUN_TOOL=""
INDICATION=""
METADATA=""
SAMPLE_COL="sample_id"
INDICATION_COL="indication"
CIBERSORT_SOURCE=""
SIGNATURE=""
PLOT_SCORE="Compliance"
LINEARIZE=0
ABSOLUTE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --high) HIGH="$2"; shift 2 ;;
    --low) LOW="$2"; shift 2 ;;
    --expr) EXPR="$2"; shift 2 ;;
    --fractions) FRACTIONS="$2"; shift 2 ;;
    --fraction-format) FRACTION_FORMAT="$2"; shift 2 ;;
    --fraction-method) FRACTION_METHOD="$2"; shift 2 ;;
    --run-tool) RUN_TOOL="$2"; shift 2 ;;
    --indication) INDICATION="$2"; shift 2 ;;
    --metadata) METADATA="$2"; shift 2 ;;
    --sample-col) SAMPLE_COL="$2"; shift 2 ;;
    --indication-col) INDICATION_COL="$2"; shift 2 ;;
    --cibersort-source) CIBERSORT_SOURCE="$2"; shift 2 ;;
    --signature) SIGNATURE="$2"; shift 2 ;;
    --plot-score) PLOT_SCORE="$2"; shift 2 ;;
    --linearize) LINEARIZE=1; shift ;;
    --absolute) ABSOLUTE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$OUT" && -n "$HIGH" && -n "$LOW" && -n "$EXPR" ]] || {
  echo "Required: --out --high --low --expr" >&2
  exit 2
}
if [[ -n "$FRACTIONS" && -n "$RUN_TOOL" ]] || [[ -z "$FRACTIONS" && -z "$RUN_TOOL" ]]; then
  echo "Provide exactly one of --fractions or --run-tool" >&2
  exit 2
fi
if [[ -n "$FRACTIONS" && -z "$FRACTION_METHOD" ]]; then
  echo "Set --fraction-method when importing an existing result (for example TIMER, CIBERSORT, or CIBERSORT_ABS)" >&2
  exit 2
fi
if [[ "$ABSOLUTE" == 1 && "$RUN_TOOL" != "cibersort" ]]; then
  echo "--absolute is only valid with --run-tool cibersort" >&2
  exit 2
fi

mkdir -p "$OUT"
"$RSCRIPT" "$ROOT/01_build_compliance_resilience_gene_sets.R" \
  --high "$HIGH" --low "$LOW" --out "$OUT/genesets.csv"
"$RSCRIPT" "$ROOT/02_calculate_ssgsea_scores.R" \
  --expr "$EXPR" --genesets "$OUT/genesets.csv" --out "$OUT/ssgsea_scores.csv"

if [[ -n "$FRACTIONS" ]]; then
  "$RSCRIPT" "$ROOT/03_import_timer_cibersort_results.R" \
    --in "$FRACTIONS" --format "$FRACTION_FORMAT" --method "$FRACTION_METHOD" \
    --out "$OUT/fractions.csv"
else
  run=(--tool "$RUN_TOOL" --expr "$EXPR" --out "$OUT/fractions.csv")
  [[ -n "$INDICATION" ]] && run+=(--indication "$INDICATION")
  [[ -n "$METADATA" ]] && run+=(--metadata "$METADATA" --sample-col "$SAMPLE_COL" --indication-col "$INDICATION_COL")
  [[ -n "$CIBERSORT_SOURCE" ]] && run+=(--cibersort-source "$CIBERSORT_SOURCE")
  [[ -n "$SIGNATURE" ]] && run+=(--signature "$SIGNATURE")
  [[ "$LINEARIZE" == 1 ]] && run+=(--linearize)
  [[ "$ABSOLUTE" == 1 ]] && run+=(--absolute)
  "$RSCRIPT" "$ROOT/03b_run_timer_or_cibersort.R" "${run[@]}"
fi

"$RSCRIPT" "$ROOT/04_correlate_scores_with_fractions.R" \
  --scores "$OUT/ssgsea_scores.csv" --fractions "$OUT/fractions.csv" \
  --out "$OUT/spearman.csv"
"$RSCRIPT" "$ROOT/05_plot_fraction_correlations.R" \
  --in "$OUT/spearman.csv" --out-dir "$OUT/figures" --score "$PLOT_SCORE"
echo "Bulk analysis complete: $OUT"
