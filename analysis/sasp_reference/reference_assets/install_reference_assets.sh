#!/usr/bin/env bash
# Install the bundled reference asset into a RESTage checkout.
#
# The signature matrix is checked in next to this script because the checkout
# this was prepared from is not writable by the preparing account. Run this from
# anywhere with write access to the target tree.
#
#   ./install_reference_assets.sh --repo <RESTage checkout>
#   ./install_reference_assets.sh --repo <checkout> --data-root <dir>
#
# Default target: <repo>/data_references/sasp_matrix.txt
# Optional target: <data-root>/senescence/sasp_matrix.txt, which is where
# STEP 1 04_score_cytokine_activity.py actually reads it from when RESTAGE_DATA_ROOT is set.
#
# Existing files are never overwritten unless --force is given.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSET="sasp_matrix.txt"
REPO=""
DATA_ROOT=""
FORCE=0

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) REPO="${2:-}"; shift 2 ;;
        --data-root) DATA_ROOT="${2:-}"; shift 2 ;;
        --asset) ASSET="${2:-}"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

SOURCE="$HERE/$ASSET"
case "$ASSET" in
    sasp_matrix.txt) EXPECTED_MD5="acfaafd49ba5319fe363e35f1416ebd7" ;;
    sasp_matrix_from_q005.txt) EXPECTED_MD5="9235994b834d9fd1a05fd2467108e3a0" ;;
    *) EXPECTED_MD5="" ;;
esac

if [[ -z "$REPO" ]]; then
    echo "--repo is required" >&2
    exit 2
fi
if [[ ! -d "$REPO/data_references" ]]; then
    echo "not a RESTage checkout (no data_references/): $REPO" >&2
    exit 2
fi
if [[ ! -f "$SOURCE" ]]; then
    echo "bundled asset is missing: $SOURCE" >&2
    exit 2
fi

actual_md5="$(md5sum "$SOURCE" | cut -d' ' -f1)"
if [[ -n "$EXPECTED_MD5" && "$actual_md5" != "$EXPECTED_MD5" ]]; then
    echo "checksum mismatch: expected $EXPECTED_MD5, got $actual_md5" >&2
    exit 2
fi

install_one() {
    local target="$1"
    if [[ -e "$target" && "$FORCE" -ne 1 ]]; then
        echo "exists, left alone: $target"
        return 0
    fi
    mkdir -p "$(dirname "$target")"
    cp "$SOURCE" "$target"
    echo "installed: $target"
}

install_one "$REPO/data_references/sasp_matrix.txt"

if [[ -n "$DATA_ROOT" ]]; then
    install_one "$DATA_ROOT/senescence/sasp_matrix.txt"
fi

echo
echo "Verify with:"
echo "  python3 verify_reference_inputs.py --reference-root \"$REPO/data_references\" \\"
echo "      --matrix \"$REPO/data_references/sasp_matrix.txt\""
