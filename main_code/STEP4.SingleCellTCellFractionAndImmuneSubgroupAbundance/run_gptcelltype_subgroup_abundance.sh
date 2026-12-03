#!/usr/bin/env bash
# Export GPTCelltype labels with Seurat sample metadata, then calculate abundance.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RSCRIPT="${RSCRIPT:-Rscript}"
PYTHON="${PYTHON:-python3}"
ANNOTATIONS=""
SEURAT_RDS=""
OUTDIR=""
SAMPLE_COL=""
PATIENT_COL="patient"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --annotations) ANNOTATIONS="$2"; shift 2 ;;
    --seurat-rds) SEURAT_RDS="$2"; shift 2 ;;
    --outdir) OUTDIR="$2"; shift 2 ;;
    --sample-col) SAMPLE_COL="$2"; shift 2 ;;
    --patient-col) PATIENT_COL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$ANNOTATIONS" && -n "$SEURAT_RDS" && -n "$OUTDIR" ]] || {
  echo "Required: --annotations --seurat-rds --outdir" >&2
  exit 2
}

mkdir -p "$OUTDIR"
bridge=(--annotations "$ANNOTATIONS" --seurat-rds "$SEURAT_RDS"
        --out "$OUTDIR/gptcelltype_step4_cells.csv" --patient-col "$PATIENT_COL")
[[ -n "$SAMPLE_COL" ]] && bridge+=(--sample-col "$SAMPLE_COL")
"$RSCRIPT" "$ROOT/prepare_gptcelltype_subgroup_input.R" "${bridge[@]}"
"$PYTHON" "$ROOT/single_cell_fraction_abundance.py" \
  --cells "$OUTDIR/gptcelltype_step4_cells.csv" \
  --subgroup-abundance --denominator immune --outdir "$OUTDIR"
