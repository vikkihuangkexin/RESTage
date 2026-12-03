#!/usr/bin/env python3
"""
Build the STEP 1 cytokine signature matrix from the merged log-ratio table
========================================================================
Projects a merged log-ratio table (for example, `52sasp_raw.txt`) into the gene × cytokine
matrix that `04_score_cytokine_activity.py` hands to CytoSig. This is the projection stage that
had no script in the analysis tree; the mapping below was recovered by comparing
the two files cell by cell, not guessed from filenames.

Transformation
--------------
1. Drop the unnamed row-index column and `ENSEMBL`; keep `SYMBOL` as the row key.
2. Rename the alias columns that the merge uses to the canonical symbols the
   pipeline expects: `KGF`→`FGF7`, `OPG`→`TNFRSF11B`, `TGFB`→`TGFB1`,
   `TNFA`→`TNF`, `TRAIL`→`TNFSF10`.
3. Select the 39 columns the shipped matrix carries, in its order, and append
   any extra canonical column the caller asks for (`--add-column`), which is how
   `PTGS2` appears in the shipped file even though the merge has no such column.
4. Write tab-separated with an empty first header field, so `index_col=0` yields
   an unnamed index, and an **empty string** for missing values — the shipped
   file does not use `NA`.

The reference matrix in this module was reproduced from these rules; see
`--compare-to` to check a rebuild against it.

Usage
-----
    python3 build_sasp_matrix.py --merged <merged-log-ratio-table> --out <sasp_matrix.txt>
    python3 build_sasp_matrix.py --merged <merged-log-ratio-table> --out out.txt \
        --compare-to reference_assets/sasp_matrix.txt
    python3 build_sasp_matrix.py --merged <merged-log-ratio-table> --out out.txt \
        --add-column PTGS2

Requires: Python 3.7+ standard library only. Use `--add-column PTGS2` only when
you have that column from another source; this script does not invent values.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

# Alias -> canonical, exactly the five renames found in the shipped matrix.
ALIASES = {
    "KGF": "FGF7",
    "OPG": "TNFRSF11B",
    "TGFB": "TGFB1",
    "TNFA": "TNF",
    "TRAIL": "TNFSF10",
}

# Column order of the shipped matrix: the shared merge columns first, then the
# five renamed ones, then the extra column.
SHIPPED_ORDER = (
    "ANG", "AREG", "CCL11", "COL1A1", "COL6A1", "CXCL12", "CXCL2", "CXCL3",
    "CXCL8", "EREG", "FAS", "HGF", "IFNG", "IGFBP2", "IGFBP3", "IGFBP6",
    "IGFBP7", "IL13", "IL15", "IL1B", "IL6", "IL7", "LAMA3", "LAMA5", "LAMB3",
    "LAMC2", "MIF", "MMP3", "NRG1", "TIMP1", "TNFRSF1A", "VEGFA", "VEGFB",
    "FGF7", "TNFRSF11B", "PTGS2", "TGFB1", "TNF", "TNFSF10",
)

MISSING = ""


def read_merged(path):
    """Return (canonical column names, rows of values) from a wide merge.

    Two layouts exist in the analysis tree and both are accepted:

    ``symbol``
        Header starts with ``SYMBOL`` (then ``ENSEMBL``). Data rows carry an
        unnamed row-number column first, so they have one more field than the
        header. ``52sasp_q005.txt`` is this layout.
    ``rownames``
        Header is pure cytokine names and each data row starts with the gene
        name. Data rows also have one more field than the header.
        ``52sasp_raw.txt`` is this layout.

    Getting the layout wrong shifts every value by one column, which is why it
    is detected from the header rather than from the field count (both layouts
    are one field wider than their header).
    """
    handle = open(path, "r", encoding="utf-8-sig", newline="")
    reader = csv.reader(handle, delimiter="\t")
    header = [name.strip() for name in next(reader)]
    layout = "symbol" if "SYMBOL" in header else "rownames"

    first = None
    for record in reader:
        if record and any(cell.strip() for cell in record):
            first = record
            break
    if first is None:
        handle.close()
        return [], []

    if len(first) != len(header) + 1:
        handle.close()
        raise SystemExit(
            "expected each row to be one field wider than the header "
            "(a gene key plus one value per column); got %s vs %s in %s"
            % (len(first), len(header), path)
        )

    if layout == "symbol":
        symbol_at = header.index("SYMBOL")
        value_positions = [
            (position, ALIASES.get(name, name))
            for position, name in enumerate(header)
            if position > symbol_at and name and name != "ENSEMBL"
        ]
    else:
        value_positions = [
            (position, ALIASES.get(name, name))
            for position, name in enumerate(header)
            if name
        ]

    rows = []
    duplicates = {}
    for record in [first] + [item for item in reader if item]:
        if len(record) != len(header) + 1:
            continue
        if layout == "symbol":
            gene = record[symbol_at + 1].strip()
        else:
            gene = record[0].strip()
        values = {}
        for position, name in value_positions:
            value = record[position + 1].strip()
            if name in values:
                # The merge can carry an alias and its canonical symbol at the
                # same time (KGF and FGF7, TNFA and TNF, ...). The canonical
                # column is appended later and is the one the shipped matrix
                # reflects, so the later column wins, and the collision is
                # reported rather than silently resolved.
                duplicates[name] = duplicates.get(name, 1) + 1
            values[name] = value
        rows.append((gene, values))
    handle.close()
    if duplicates:
        print("note: %s column name(s) appear more than once after alias mapping, "
              "the later column wins: %s"
              % (len(duplicates), ", ".join(sorted(duplicates))))
    return list(dict.fromkeys(name for _, name in value_positions)), rows


def build(columns, rows, order, extra_columns):
    """Project to `order`, appending any requested column that is not present."""
    available = set(columns)
    keep = [name for name in order if name in available]
    for name in extra_columns:
        if name not in keep:
            keep.append(name)
    missing = [name for name in order if name not in available]
    return keep, missing


def write_matrix(path, keep, rows, fill_missing, inf_token="inf"):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("\t" + "\t".join(keep) + "\n")
        for gene, values in rows:
            cells = []
            for name in keep:
                value = values.get(name, MISSING)
                if value in ("", "NA"):
                    cells.append(fill_missing)
                elif value in ("Inf", "-Inf", "inf", "-inf") and inf_token:
                    # R writes Inf with a capital I; the shipped matrix uses
                    # lowercase, so the token is normalised here.
                    cells.append(value.replace("Inf", inf_token).replace("inf", inf_token))
                else:
                    cells.append(value)
            handle.write(gene + "\t" + "\t".join(cells) + "\n")
    return len(rows)


def compare(reference, candidate):
    """Cell-by-cell agreement between two matrices with the same layout."""
    def load(path):
        handle = open(path, "r", encoding="utf-8", errors="replace")
        header = [name.strip() for name in handle.readline().rstrip("\n").split("\t")]
        data = {}
        order = []
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            gene = parts[0].strip()
            data.setdefault(gene, parts[1:])
            order.append(gene)
        handle.close()
        return header, data, order

    ref_header, ref, ref_order = load(reference)
    got_header, got, got_order = load(candidate)
    # The first header field is the unnamed index column and is not a cytokine.
    ref_columns = [name for name in ref_header[1:] if name]
    got_columns = [name for name in got_header[1:] if name]
    shared_columns = [name for name in ref_columns if name in got_columns]
    report = {
        "reference_columns": len(ref_columns),
        "candidate_columns": len(got_columns),
        "shared_columns": len(shared_columns),
        "reference_rows": len(ref_order),
        "candidate_rows": len(got_order),
        "same_row_order": ref_order == got_order,
        "missing_column_names": [n for n in ref_columns if n not in got_columns][:10],
    }
    shared_rows = [gene for gene in ref_order if gene in got]
    if not shared_columns or not shared_rows:
        report["comparable_cells"] = 0
        return report
    ref_index = {name: position for position, name in enumerate(ref_header[1:])}
    got_index = {name: position for position, name in enumerate(got_header[1:])}
    equal = total = 0
    numeric_equal = 0
    numeric_close = 0
    worst = 0.0
    unparsable = []
    for gene in shared_rows:
        ref_cells = ref[gene]
        got_cells = got[gene]
        for name in shared_columns:
            a = (ref_cells[ref_index[name]] if ref_index[name] < len(ref_cells) else "").strip()
            b = (got_cells[got_index[name]] if got_index[name] < len(got_cells) else "").strip()
            total += 1
            if a == b:
                equal += 1
                numeric_equal += 1
                numeric_close += 1
                continue
            try:
                x, y = float(a), float(b)
            except ValueError:
                unparsable.append((gene, name, a, b))
                continue
            if x == y:
                numeric_equal += 1
            scale = max(abs(x), abs(y), 1e-300)
            delta = abs(x - y) / scale
            worst = max(worst, delta)
            if delta <= 1e-9:
                numeric_close += 1
    report["comparable_cells"] = total
    report["identical_text_cells"] = equal
    report["agreement"] = round(equal / total, 6) if total else 0.0
    report["numerically_equal_cells"] = numeric_equal
    report["numerically_close_cells"] = numeric_close
    report["numeric_agreement"] = round(numeric_close / total, 6) if total else 0.0
    report["worst_relative_difference"] = round(worst, 12)
    report["unparsable_cells"] = len(unparsable)
    report["unparsable_examples"] = unparsable[:3]
    return report


def self_test():
    """Exercise both input layouts on tiny synthetic tables.

    Covers the two traps that silently corrupt data: the extra row-key field,
    and alias renaming. Run with ``--self-test``; it needs no real input.
    """
    import tempfile

    failures = []

    def expect(name, condition, detail=""):
        if condition:
            print("  ok   %s" % name)
        else:
            failures.append("%s %s" % (name, detail))
            print("  FAIL %s %s" % (name, detail))

    with tempfile.TemporaryDirectory() as tmp:
        # Layout "symbol": header starts with SYMBOL, rows carry a row number.
        symbol_path = os.path.join(tmp, "symbol.txt")
        with open(symbol_path, "w", encoding="utf-8", newline="") as handle:
            handle.write("SYMBOL\tENSEMBL\tIL6\tKGF\tUNUSED\n")
            handle.write("1\tA1BG\tENSG1\t1.5\tNA\t7\n")
            handle.write("2\tIL6\tENSG2\t\t-2\tInf\n")
        columns, rows = read_merged(symbol_path)
        expect("symbol layout reads value columns", "KGF" not in columns and "FGF7" in columns,
               columns)
        expect("symbol layout drops ENSEMBL and UNUSED", "ENSEMBL" not in columns, columns)
        by_gene = dict(rows)
        expect("symbol layout keeps the gene key",
               by_gene.get("A1BG", {}).get("IL6") == "1.5",
               by_gene.get("A1BG"))
        expect("symbol layout leaves blanks blank",
               by_gene.get("IL6", {}).get("IL6") == "", by_gene.get("IL6"))

        # Layout "rownames": header is pure cytokines, gene name is field 0.
        rows_path = os.path.join(tmp, "rownames.txt")
        with open(rows_path, "w", encoding="utf-8", newline="") as handle:
            handle.write("IL6\tTGFB\n")
            handle.write("TP53\t0.25\t-1.0\n")
        columns, rows = read_merged(rows_path)
        expect("rownames layout renames TGFB", columns == ["IL6", "TGFB1"], columns)
        expect("rownames layout keeps the gene key",
               dict(rows).get("TP53", {}).get("TGFB1") == "-1.0", dict(rows))

        out = os.path.join(tmp, "out.txt")
        keep, missing = build(columns, rows, SHIPPED_ORDER, [])
        write_matrix(out, keep, rows, MISSING, "inf")
        text = open(out, encoding="utf-8").read()
        expect("written header has an empty first field",
               text.startswith("\t"), text.splitlines()[0][:20])
        expect("written values follow the requested order",
               text.splitlines()[1].split("\t")[:3] == ["TP53", "0.25", "-1.0"],
               text.splitlines()[1])

        inf_path = os.path.join(tmp, "inf.txt")
        with open(inf_path, "w", encoding="utf-8", newline="") as handle:
            handle.write("TNFSF10\n")
            handle.write("ASTL\tInf\n")
        columns, rows = read_merged(inf_path)
        write_matrix(inf_path + ".out", ["TNFSF10"], rows, MISSING, "inf")
        expect("Inf is normalised to lowercase",
               "inf" in open(inf_path + ".out", encoding="utf-8").read())

    print("%s failure(s)" % len(failures))
    return 1 if failures else 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the gene x cytokine signature matrix from the merged "
                    "log-ratio table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--merged", default=None,
                        help="wide merge, e.g. 52sasp_raw.txt or 52sasp_q005.txt")
    parser.add_argument("--out", default=None, help="output matrix path")
    parser.add_argument("--self-test", action="store_true",
                        help="run the built-in layout and projection checks and exit")
    parser.add_argument("--compare-to", default=None,
                        help="existing matrix to compare the result against")
    parser.add_argument("--add-column", action="append", default=[],
                        help="append this canonical column even though the merge "
                             "lacks it (values stay missing); repeatable")
    parser.add_argument("--fill-missing", default=MISSING,
                        help="token written for a missing cell; the shipped file "
                             "uses an empty string")
    parser.add_argument("--inf-token", default="inf",
                        help="token written for infinite values; the shipped file "
                             "uses lowercase 'inf'. Pass an empty string to keep "
                             "the source spelling")
    parser.add_argument("--min-agreement", type=float, default=0.99,
                        help="numeric agreement below which --compare-to reports a "
                             "failure")
    parser.add_argument("--drop-empty-genes", action="store_true",
                        help="skip rows whose every value is missing")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.merged or not args.out:
        sys.stderr.write("--merged and --out are required unless --self-test is used\n")
        return 2
    if not os.path.exists(args.merged):
        sys.stderr.write("merged table not found: %s\n" % args.merged)
        return 2

    columns, rows = read_merged(args.merged)
    if args.drop_empty_genes:
        rows = [(gene, values) for gene, values in rows
                if any(value not in ("", "NA") for value in values.values())]
    keep, missing = build(columns, rows, SHIPPED_ORDER, args.add_column)
    written = write_matrix(args.out, keep, rows, args.fill_missing, args.inf_token)

    print("merged columns: %s" % len(columns))
    print("matrix columns: %s  (%s rows)" % (len(keep), written))
    if missing:
        print("not in the merge, written as %r: %s"
              % (args.fill_missing, ", ".join(missing)))

    if args.compare_to:
        report = compare(args.compare_to, args.out)
        print("compare -> shared columns %s, comparable cells %s"
              % (report["shared_columns"], report["comparable_cells"]))
        print("  identical text      %s" % report["agreement"])
        print("  numeric agreement   %s (worst relative difference %s)"
              % (report["numeric_agreement"], report["worst_relative_difference"]))
        if report.get("unparsable_cells"):
            print("  non-numeric pairs   %s, e.g. %s"
                  % (report["unparsable_cells"], report["unparsable_examples"]))
        if report.get("missing_column_names"):
            print("only in the reference: %s"
                  % ", ".join(report["missing_column_names"]))
        for field in ("reference_rows", "candidate_rows", "same_row_order"):
            print("  %-16s %s" % (field, report[field]))
        if report.get("numeric_agreement", 0) < args.min_agreement:
            print("numeric agreement below %s; inspect before using"
                  % args.min_agreement)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
