#!/usr/bin/env bash
# End-to-end bulk run.
#
# Preferred start is a STEP3 result:
#   shap/result/<model>/<lineage>/shap_interaction_FULL.csv
#   shap/input/<lineage>/<cytokine>_input.csv
# If those files are not available, pass an existing ranking with --rank.
#
# Expression is genes x samples. TIMER/CIBERSORT can be imported from an existing
# table or run locally. This script does not select a cohort.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RSCRIPT="${RSCRIPT:-Rscript}"
PYTHON="${PYTHON:-python3}"
OUT=""
SHAP=""
INPUT_DIR=""
RANK=""
HIGH_GENES=""
LOW_GENES=""
EXPR=""
FRACTIONS=""
RUN_TOOL=""
INDICATION=""
CIBERSORT_SOURCE=""
SIGNATURE=""
LINEARIZE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --shap) SHAP="$2"; shift 2 ;;
    --input-dir) INPUT_DIR="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    --high-genes) HIGH_GENES="$2"; shift 2 ;;
    --low-genes) LOW_GENES="$2"; shift 2 ;;
    --expr) EXPR="$2"; shift 2 ;;
    --fractions) FRACTIONS="$2"; shift 2 ;;
    --run-tool) RUN_TOOL="$2"; shift 2 ;;
    --indication) INDICATION="$2"; shift 2 ;;
    --cibersort-source) CIBERSORT_SOURCE="$2"; shift 2 ;;
    --signature) SIGNATURE="$2"; shift 2 ;;
    --linearize) LINEARIZE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$OUT" && -n "$HIGH_GENES" && -n "$LOW_GENES" && -n "$EXPR" ]] || {
  echo "Required: --out --high-genes --low-genes --expr" >&2
  exit 2
}
mkdir -p "$OUT"

prep=(--high-genes "$HIGH_GENES" --low-genes "$LOW_GENES"
      --high-out "$OUT/high_set.csv" --low-out "$OUT/low_set.csv")
if [[ -n "$RANK" ]]; then
  prep+=(--rank "$RANK")
else
  [[ -n "$SHAP" && -n "$INPUT_DIR" ]] || {
    echo "Provide --rank or both --shap and --input-dir" >&2
    exit 2
  }
  prep+=(--shap "$SHAP" --input-dir "$INPUT_DIR")
fi
"$PYTHON" "$ROOT/00_prepare_sets_from_step3.py" "${prep[@]}"

"$RSCRIPT" "$ROOT/01_build_compliance_resilience_gene_sets.R" \
  --high "$OUT/high_set.csv" --low "$OUT/low_set.csv" --out "$OUT/genesets.csv"
"$RSCRIPT" "$ROOT/02_calculate_ssgsea_scores.R" \
  --expr "$EXPR" --genesets "$OUT/genesets.csv" --out "$OUT/ssgsea_scores.csv"

if [[ -n "$FRACTIONS" ]]; then
  fmt="wide"
  [[ "$FRACTIONS" == *.txt ]] && fmt="cibersort-results"
  "$RSCRIPT" "$ROOT/03_import_timer_cibersort_results.R" \
    --in "$FRACTIONS" --format "$fmt" --method IMPORTED --out "$OUT/fractions.csv"
elif [[ -n "$RUN_TOOL" ]]; then
  run=(--tool "$RUN_TOOL" --expr "$EXPR" --out "$OUT/fractions.csv")
  [[ -n "$INDICATION" ]] && run+=(--indication "$INDICATION")
  [[ -n "$CIBERSORT_SOURCE" ]] && run+=(--cibersort-source "$CIBERSORT_SOURCE")
  [[ -n "$SIGNATURE" ]] && run+=(--signature "$SIGNATURE")
  [[ "$LINEARIZE" == 1 ]] && run+=(--linearize)
  "$RSCRIPT" "$ROOT/03b_run_timer_or_cibersort.R" "${run[@]}"
else
  echo "Provide --fractions or --run-tool" >&2
  exit 2
fi

"$RSCRIPT" "$ROOT/04_correlate_scores_with_fractions.R" \
  --scores "$OUT/ssgsea_scores.csv" --fractions "$OUT/fractions.csv" \
  --out "$OUT/spearman.csv" --score-cols Compliance
"$RSCRIPT" "$ROOT/05_plot_fraction_correlations.R" \
  --in "$OUT/spearman.csv" --out-dir "$OUT/figures" --score Compliance
echo "Bulk run complete: $OUT"
