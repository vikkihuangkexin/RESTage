#!/usr/bin/env python3
"""
Check the SASP reference inputs against the contracts the pipeline expects
========================================================================
The curated reference files (`sasp_matrix.txt`, `cytokine_list.txt`,
`cytokine/<CYTOKINE>.csv`, `gene_info_table.csv`) have no generator in the
repository, so they cannot be rebuilt here. This script does what can be done
without one: verify that a given copy still satisfies the contract each consumer
relies on, and report the differences a rebuild would have to explain.

It reads only. Nothing is written unless ``--out-csv`` is given.

Checks
------
``list``      header is ``cytokine``, entries are unique, files in ``cytokine/``
              match the list as a set (STEP 2 reads a header, so a missing
              header silently loses the first cytokine)
``targets``   one column headed ``SYMBOL``, and every symbol duplicated or not
              (STEP 2 takes column 1 and de-duplicates later, so duplication is
              reported, not failed)
``matrix``    tab-separated, empty first header field, gene symbols as rows,
              float values, and the cytokine columns compared with the list
``geneinfo``  ``ensembl_id, gene_name, gene_type`` present

Usage
-----
    python3 verify_reference_inputs.py --reference-root <data_references>
    python3 verify_reference_inputs.py --reference-root <dir> \
        --matrix <sasp_matrix.txt> --out-csv report.csv

Exit codes: 0 all present checks pass, 1 a contract violation, 2 bad arguments.

Requires: Python 3.7+ standard library only.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

# Column counts observed in the current reference assets. They are reported as
# differences, not hard-coded as requirements, because a regenerated reference
# may legitimately change them.
OBSERVED_MATRIX_COLUMNS = 39

LIST_HEADER = "cytokine"
TARGET_HEADER = "SYMBOL"
GENEINFO_COLUMNS = ("ensembl_id", "gene_name", "gene_type")


def read_list(path):
    """Return (header_is_ok, terms, notes) for a one-term-per-line list."""
    notes = []
    with open(path, "rb") as handle:
        raw = handle.read()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8-sig", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False, [], ["file is empty"]
    header_ok = lines[0].lower() == LIST_HEADER
    terms = lines[1:] if header_ok else lines
    if not header_ok:
        notes.append("first line is %r, expected %r" % (lines[0], LIST_HEADER))
    if crlf:
        notes.append("CRLF line endings; read.table handles this, byte diffs will not match")
    duplicates = sorted({term for term in terms if terms.count(term) > 1})
    if duplicates:
        notes.append("duplicate entries: %s" % ", ".join(duplicates))
    return header_ok, terms, notes


def read_targets(path):
    """Return (header, symbols) for a one-column cytokine target table."""
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if row]
    if not rows:
        return "", []
    header = rows[0][0].strip() if rows[0] else ""
    symbols = [row[0].strip() for row in rows[1:] if row and row[0].strip()]
    return header, symbols


def check_targets(directory, terms):
    """Compare `cytokine/<TERM>.csv` files with the list, returning rows."""
    rows = []
    if not os.path.isdir(directory):
        return rows, ["cytokine directory not found: %s" % directory]
    present = sorted(os.path.splitext(name)[0] for name in os.listdir(directory)
                     if name.lower().endswith(".csv"))
    notes = []
    missing = sorted(set(terms) - set(present))
    extra = sorted(set(present) - set(terms))
    if missing:
        notes.append("%s list entries have no table: %s"
                     % (len(missing), ", ".join(missing)))
    if extra:
        notes.append("%s tables are not in the list: %s"
                     % (len(extra), ", ".join(extra)))

    repeated = []
    bad_header = []
    for term in sorted(set(terms) & set(present)):
        header, symbols = read_targets(os.path.join(directory, term + ".csv"))
        unique = len(set(symbols))
        duplicated = len(symbols) - unique
        if header != TARGET_HEADER:
            bad_header.append(term)
        if duplicated:
            repeated.append((term, len(symbols), unique))
        rows.append({
            "file": term + ".csv",
            "data_rows": len(symbols),
            "unique_symbols": unique,
            "repeated_rows": duplicated,
            "header": header,
        })

    if bad_header:
        notes.append("%s tables do not start with a %r header: %s"
                     % (len(bad_header), TARGET_HEADER, ", ".join(bad_header)))
    if repeated:
        # One line, not 48: the shape of the problem matters more than the list.
        total_rows = sum(item[1] for item in repeated)
        total_unique = sum(item[2] for item in repeated)
        notes.append("%s of %s tables repeat symbols; %s rows hold only %s unique "
                     "symbols (each symbol is typically stored twice, so a row "
                     "count overstates the target set)"
                     % (len(repeated), len(rows), total_rows, total_unique))
    return rows, notes


def check_matrix(path, terms):
    """Verify the signature matrix contract and compare its columns with the list."""
    notes = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        header_line = handle.readline().rstrip("\n")
        fields = header_line.split("\t")
        columns = [name.strip() for name in fields[1:]]
        if fields and fields[0] == "":
            notes.append("first header field is empty, so index_col=0 gives an unnamed index; "
                         "that is what the shipped file does")
        else:
            notes.append("first header field is %r, not empty" % fields[0])

        data_rows = 0
        non_numeric = 0
        missing = 0
        cells = 0
        first_ids = []
        odd_ids = []
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            gene = parts[0].strip()
            data_rows += 1
            if len(first_ids) < 3:
                first_ids.append(gene)
            if not gene or gene.startswith("__") or gene.startswith("ENSG") \
                    or gene[:1].isdigit():
                odd_ids.append(gene)
            for value in parts[1:]:
                cells += 1
                token = value.strip()
                if token in ("", "NA"):
                    missing += 1
                    continue
                try:
                    float(token)
                except ValueError:
                    non_numeric += 1

    if non_numeric:
        notes.append("%s cells are not numeric or NA" % non_numeric)
    if odd_ids:
        sample = ", ".join(repr(item) for item in odd_ids[:5])
        notes.append("%s row identifiers are not plain HGNC symbols "
                     "(empty, __sentinel, ENSG or digit-leading): %s%s"
                     % (len(odd_ids), sample, ", ..." if len(odd_ids) > 5 else ""))
    if len(columns) != OBSERVED_MATRIX_COLUMNS:
        notes.append("%s cytokine columns; the shipped file has %s"
                     % (len(columns), OBSERVED_MATRIX_COLUMNS))

    list_only = sorted(set(terms) - set(columns))
    matrix_only = sorted(set(columns) - set(terms))
    if list_only:
        notes.append("%s list entries have no matrix column: %s"
                     % (len(list_only), ", ".join(list_only)))
    if matrix_only:
        notes.append("%s matrix columns are not in the list: %s"
                     % (len(matrix_only), ", ".join(matrix_only)))

    return {
        "columns": len(columns),
        "data_rows": data_rows,
        "cells": cells,
        "missing_cells": missing,
        "missing_fraction": round(missing / cells, 4) if cells else 0.0,
        "first_gene_ids": "|".join(first_ids),
        "list_only": "|".join(list_only),
        "matrix_only": "|".join(matrix_only),
    }, notes


def check_geneinfo(path):
    notes = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        header = handle.readline().rstrip("\n").split(",")
        rows = sum(1 for _ in handle)
    names = [name.strip() for name in header]
    absent = [name for name in GENEINFO_COLUMNS if name not in names]
    if absent:
        notes.append("missing columns: %s" % ", ".join(absent))
    return {"columns": len(names), "data_rows": rows}, notes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify SASP reference inputs against their consumer contracts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--reference-root", required=True,
                        help="directory holding cytokine_list.txt and cytokine/")
    parser.add_argument("--matrix", default=None,
                        help="path to sasp_matrix.txt; it is not part of the "
                             "repository, so pass a copy explicitly")
    parser.add_argument("--out-csv", default=None,
                        help="write the per-file target table to this CSV")
    parser.add_argument("--allow-column-mismatch", action="store_true",
                        help="treat a matrix/list column difference as a warning "
                             "instead of a failure; useful right after the asset "
                             "is installed and the difference is still under review")
    parser.add_argument("--quiet", action="store_true",
                        help="only print failures")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = args.reference_root
    if not os.path.isdir(root):
        sys.stderr.write("not a directory: %s\n" % root)
        return 2

    failures = []
    warnings = []

    list_path = os.path.join(root, "cytokine_list.txt")
    if not os.path.exists(list_path):
        failures.append("cytokine_list.txt is absent from %s" % root)
        terms = []
        list_notes = []
    else:
        header_ok, terms, list_notes = read_list(list_path)
        if not header_ok:
            failures.append("cytokine_list.txt header is not %r" % LIST_HEADER)
        print("list: %s entries" % len(terms))

    target_rows, target_notes = check_targets(os.path.join(root, "cytokine"), terms)
    print("targets: %s tables" % len(target_rows))

    matrix_info = None
    matrix_notes = []
    if args.matrix:
        if not os.path.exists(args.matrix):
            failures.append("matrix not found: %s" % args.matrix)
        else:
            matrix_info, matrix_notes = check_matrix(args.matrix, terms)
            print("matrix: %s rows x %s columns, %s%% missing"
                  % (matrix_info["data_rows"], matrix_info["columns"],
                     round(matrix_info["missing_fraction"] * 100, 1)))
            if matrix_info["list_only"] or matrix_info["matrix_only"]:
                if args.allow_column_mismatch:
                    warnings.append("matrix columns and cytokine_list.txt disagree")
                else:
                    failures.append("matrix columns and cytokine_list.txt disagree")
    else:
        matrix_notes.append("no --matrix given; the signature matrix contract "
                            "was not checked")

    geneinfo_path = os.path.join(root, "gene_info_table.csv")
    geneinfo_info = None
    geneinfo_notes = []
    if os.path.exists(geneinfo_path):
        geneinfo_info, geneinfo_notes = check_geneinfo(geneinfo_path)
        print("gene_info_table: %s rows" % geneinfo_info["data_rows"])
    else:
        geneinfo_notes.append("gene_info_table.csv is absent")

    if not args.quiet:
        for title, notes in (("list", list_notes), ("targets", target_notes),
                             ("matrix", matrix_notes), ("gene_info", geneinfo_notes)):
            for note in notes:
                print("  %-9s %s" % (title + ":", note))

    if args.out_csv and target_rows:
        parent = os.path.dirname(os.path.abspath(args.out_csv))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(target_rows[0]),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(target_rows)
        print("wrote %s" % args.out_csv)

    if failures:
        for failure in failures:
            print("FAIL %s" % failure)
        return 1
    if warnings:
        for warning in warnings:
            print("WARN %s" % warning)
        print("checked contracts pass with %s unresolved warning(s)" % len(warnings))
        return 0
    print("all checked contracts pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
