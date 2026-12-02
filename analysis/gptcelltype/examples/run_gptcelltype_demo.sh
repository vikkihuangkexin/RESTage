#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R_SCRIPT="${R_SCRIPT:-Rscript}"
CLEANUP=""
if [[ -n "${OUT:-}" ]]; then
  if [[ -e "$OUT" && -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
    echo "refusing to write into a non-empty OUT: $OUT" >&2
    exit 2
  fi
  mkdir -p "$OUT"
else
  OUT="$(mktemp -d "${TMPDIR:-/tmp}/gptcelltype_demo.XXXXXX")"
  CLEANUP="$OUT"
fi
trap 'if [[ -n "$CLEANUP" ]]; then rm -rf "$CLEANUP"; fi' EXIT

"$R_SCRIPT" "$ROOT/annotate_immune_subgroups.R" \
  --config "$ROOT/examples/annotation_example.json" \
  --fallback marker_rule --outdir "$OUT"
test -s "$OUT/cluster_labels.tsv"
echo "Example labels: $OUT/cluster_labels.tsv"
