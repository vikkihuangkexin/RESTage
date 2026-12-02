#!/usr/bin/env python3
"""Normalise a SASP GEO table into stable gene and evidence tables.

Three input shapes are accepted:

``legacy-xlsx``
    The Excel workbook produced by the earlier crawler, sheet ``GSE``.
``legacy-csv``
    A CSV export of the same sheet. Fully empty rows are dropped.
``crawler``
    ``geo_series_evidence.csv`` written by ``fetch_geo_series.py``.

Outputs are a gene-level table, a gene-by-series evidence table, a table of
query terms that could not be mapped to a gene symbol, and a metadata file that
records the source of every row.

Example
-------
    python3 normalize_sasp_table.py \
        --input sasp_results.csv \
        --aliases examples/example_gene_aliases.tsv \
        --outdir normalized
"""

from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import geo_common as common

SYNONYMS = {
    "gene_term": ("choose", "query_term", "gene", "cytokine", "gene_symbol"),
    "gse": ("gse", "accession", "series"),
    "platform": ("platforms", "platform", "gpl"),
    "organism": ("organism", "taxon"),
    "n_samples": ("samples", "n_samples"),
    "experiment_type": ("experiment_type", "gdstype", "experiment type"),
    "release_date": ("status", "release_date", "pdat"),
    "suppfile": ("files", "supplementary_formats", "suppfile"),
    "http": ("http", "https_url"),
    "ftp": ("ftp", "ftp_url"),
    "title": ("title",),
    "summary": ("summary",),
    "overall_design": ("overall_design", "overall design"),
}

GENE_LIST_COLUMNS = (
    "gene_symbol",
    "symbol_status",
    "query_terms",
    "n_series",
    "n_platforms",
    "n_samples_total",
    "first_release",
    "last_release",
    "organisms",
    "example_series",
)

EVIDENCE_COLUMNS = (
    "gene_symbol",
    "symbol_status",
    "query_term",
    "gse",
    "platform",
    "organism",
    "n_samples",
    "experiment_type",
    "release_date",
    "supplementary_formats",
    "title",
    "n_source_rows",
    "field_conflict",
)

UNRESOLVED_COLUMNS = ("query_term", "proposed_symbol", "symbol_status", "n_rows", "detail")


def resolve_columns(columns):
    """Map canonical field names to the actual column names of the input."""
    lowered = {}
    for name in columns:
        lowered.setdefault(name.strip().lower(), name)
    resolved = {}
    for canonical, candidates in SYNONYMS.items():
        for candidate in candidates:
            if candidate in lowered:
                resolved[canonical] = lowered[candidate]
                break
    return resolved


def read_xlsx(path, sheet):
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise SystemExit(
            "openpyxl is required to read %s; install openpyxl or export the "
            "sheet to CSV first" % path
        )
    workbook = load_workbook(filename=path, read_only=True, data_only=True)
    if sheet not in workbook.sheetnames:
        raise SystemExit(
            "sheet %r not found in %s; available: %s"
            % (sheet, path, ", ".join(workbook.sheetnames))
        )
    worksheet = workbook[sheet]
    rows = []
    header = None
    for values in worksheet.iter_rows(values_only=True):
        if header is None:
            header = ["" if cell is None else str(cell).strip() for cell in values]
            continue
        row = {}
        for name, value in zip(header, values):
            if not name:
                continue
            row[name] = "" if value is None else str(value).strip()
        rows.append(row)
    workbook.close()
    return header or [], rows


def read_input(path, input_format, sheet):
    extension = os.path.splitext(path)[1].lower()
    if input_format == "auto":
        if extension in (".xlsx", ".xlsm"):
            input_format = "legacy-xlsx"
        else:
            input_format = "auto-csv"
    if input_format == "legacy-xlsx":
        return read_xlsx(path, sheet)
    columns, rows = common.read_table(path)
    return columns, rows


def to_int_text(value):
    token = str(value or "").strip()
    if not token:
        return ""
    if re.match(r"^\d+(\.0+)?$", token):
        return str(int(float(token)))
    return token


def build_evidence(rows, aliases):
    resolved_rows = []
    dropped = 0
    for row in rows:
        columns = resolve_columns(row.keys())
        term = common.strip_html(row.get(columns.get("gene_term", ""), "")).strip()
        gse = common.first_non_empty(row.get(columns.get("gse", "")))
        gse = re.sub(r"\s+", "", gse).upper()
        if not gse:
            dropped += 1
            continue
        if not gse.startswith("GSE"):
            match = re.search(r"GSE\d+", gse)
            if not match:
                dropped += 1
                continue
            gse = match.group(0)

        alias_entry = aliases.get(term.upper())
        if alias_entry:
            alias_symbol, alias_status = alias_entry[0], alias_entry[1]
            if alias_status == "non_symbol" and not alias_symbol:
                symbol, status = term, "non_symbol"
            elif alias_symbol:
                symbol, status = alias_symbol, (alias_status or "alias")
            elif re.match(r"^[A-Za-z][A-Za-z0-9-]{1,14}$", term):
                symbol, status = term.upper(), "unmapped"
            else:
                symbol, status = term, "non_symbol"
        elif term and re.match(r"^[A-Za-z][A-Za-z0-9-]{1,14}$", term):
            symbol, status = term.upper(), "unmapped"
        else:
            symbol, status = term, "non_symbol"

        platform = common.format_platforms(
            common.first_non_empty(row.get(columns.get("platform", "")))
        )

        resolved_rows.append({
            "gene_symbol": symbol,
            "symbol_status": status,
            "query_term": term,
            "gse": gse,
            "platform": platform,
            "organism": common.strip_html(row.get(columns.get("organism", ""))),
            "n_samples": to_int_text(row.get(columns.get("n_samples", ""))),
            "experiment_type": common.strip_html(row.get(columns.get("experiment_type", ""))),
            "release_date": common.compact_date(row.get(columns.get("release_date", ""))),
            "supplementary_formats": common.strip_html(row.get(columns.get("suppfile", ""))),
            "title": common.strip_html(row.get(columns.get("title", ""))),
            "n_source_rows": 1,
            "field_conflict": 0,
            "_ftp": common.first_non_empty(row.get(columns.get("ftp", ""))),
            "_http": common.first_non_empty(row.get(columns.get("http", ""))),
        })
    return resolved_rows, dropped


def merge_duplicates(rows):
    """Collapse identical (gene_symbol, gse) pairs and flag value conflicts."""
    merged = {}
    order = []
    for row in rows:
        key = (row["gene_symbol"], row["gse"])
        if key not in merged:
            merged[key] = dict(row)
            order.append(key)
            continue
        target = merged[key]
        target["n_source_rows"] += 1
        for field in ("platform", "organism", "n_samples", "experiment_type",
                      "release_date", "supplementary_formats", "title"):
            incoming = row.get(field, "")
            current = target.get(field, "")
            if not current:
                target[field] = incoming
            elif incoming and incoming != current:
                target["field_conflict"] = 1
        if not target.get("_http") and row.get("_http"):
            target["_http"] = row["_http"]
        if not target.get("_ftp") and row.get("_ftp"):
            target["_ftp"] = row["_ftp"]
    return [merged[key] for key in order]


def aggregate_genes(rows):
    status_rank = {"canonical": 3, "alias": 2, "non_symbol": 1, "unmapped": 0}
    gene_map = {}
    for row in rows:
        symbol = row["gene_symbol"]
        entry = gene_map.setdefault(symbol, {
            "gene_symbol": symbol,
            "symbol_status": row["symbol_status"],
            "terms": [],
            "series": set(),
            "platforms": set(),
            "organisms": set(),
            "n_samples_total": 0,
            "dates": [],
            "example_series": row["gse"],
        })
        if row["query_term"] not in entry["terms"]:
            entry["terms"].append(row["query_term"])
        entry["series"].add(row["gse"])
        if row["platform"]:
            entry["platforms"].add(row["platform"])
        if row["organism"]:
            entry["organisms"].add(row["organism"])
        entry["n_samples_total"] += common.sum_numeric([row["n_samples"]])
        if row["release_date"]:
            entry["dates"].append(row["release_date"])
        if status_rank.get(row["symbol_status"], 0) > status_rank.get(entry["symbol_status"], 0):
            entry["symbol_status"] = row["symbol_status"]

    gene_rows = []
    for symbol in sorted(gene_map):
        entry = gene_map[symbol]
        gene_rows.append({
            "gene_symbol": symbol,
            "symbol_status": entry["symbol_status"],
            "query_terms": "|".join(entry["terms"]),
            "n_series": len(entry["series"]),
            "n_platforms": len(entry["platforms"]),
            "n_samples_total": entry["n_samples_total"],
            "first_release": min(entry["dates"]) if entry["dates"] else "",
            "last_release": max(entry["dates"]) if entry["dates"] else "",
            "organisms": "|".join(sorted(entry["organisms"])),
            "example_series": entry["example_series"],
        })
    return gene_rows


def build_unresolved(rows):
    grouped = {}
    for row in rows:
        if row["symbol_status"] not in ("non_symbol", "unresolved"):
            continue
        key = row["query_term"]
        entry = grouped.setdefault(key, {
            "query_term": key,
            "proposed_symbol": row["gene_symbol"],
            "symbol_status": row["symbol_status"],
            "n_rows": 0,
            "detail": "not a gene symbol: kept for provenance and excluded "
                      "from --emit-only-symbols output",
        })
        entry["n_rows"] += 1
    return [grouped[key] for key in sorted(grouped)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Normalise a SASP GEO table into gene and evidence tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, action="append",
                        help="input file, may be given more than once")
    parser.add_argument("--input-format", default="auto",
                        choices=("auto", "legacy-xlsx", "legacy-csv", "crawler"))
    parser.add_argument("--sheet", default="GSE", help="sheet name for xlsx input")
    parser.add_argument("--aliases", default=None,
                        help="TSV with query_term and gene_symbol columns")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--emit-restage-gene-list", default=None,
                        help="also write a one-symbol-per-line list")
    parser.add_argument("--emit-only-symbols", action="store_true",
                        help="skip non_symbol status values in the emitted list")
    parser.add_argument("--source-note", default="",
                        help="free-text provenance note stored in the metadata")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    aliases = common.load_aliases(args.aliases)

    all_rows = []
    source_counts = []
    total_dropped = 0
    for path in args.input:
        columns, rows = read_input(path, args.input_format, args.sheet)
        evidence_rows, dropped = build_evidence(rows, aliases)
        all_rows.extend(evidence_rows)
        total_dropped += dropped
        source_counts.append({"path": common.relative_path(path, args.outdir),
                              "rows_in": len(rows),
                              "rows_kept": len(evidence_rows),
                              "rows_dropped": dropped})
        common.log("%s: %s input rows, %s kept, %s dropped"
                   % (path, len(rows), len(evidence_rows), dropped))

    if not all_rows:
        common.log("no usable rows; check the input columns")
        return 2

    merged = merge_duplicates(all_rows)
    gene_rows = aggregate_genes(merged)
    unresolved = build_unresolved(merged)

    os.makedirs(args.outdir, exist_ok=True)
    gene_path = os.path.join(args.outdir, "sasp_gene_list.csv")
    evidence_path = os.path.join(args.outdir, "sasp_gene_geo_evidence.csv")
    unresolved_path = os.path.join(args.outdir, "sasp_unresolved_terms.csv")
    metadata_path = os.path.join(args.outdir, "sasp_reference_metadata.json")

    common.write_csv(gene_path, gene_rows, GENE_LIST_COLUMNS)
    common.write_csv(evidence_path, merged, EVIDENCE_COLUMNS)
    common.write_csv(unresolved_path, unresolved, UNRESOLVED_COLUMNS)

    emitted = 0
    if args.emit_restage_gene_list:
        symbols = sorted({row["gene_symbol"] for row in gene_rows
                          if row["gene_symbol"]
                          and not (args.emit_only_symbols and row["symbol_status"] == "non_symbol")})
        parent = os.path.dirname(os.path.abspath(args.emit_restage_gene_list))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.emit_restage_gene_list, "w", encoding="utf-8", newline="") as handle:
            handle.write("cytokine\n")
            for symbol in symbols:
                handle.write("%s\n" % symbol)
        emitted = len(symbols)

    status_counts = {}
    for row in gene_rows:
        status_counts[row["symbol_status"]] = status_counts.get(row["symbol_status"], 0) + 1

    metadata = {
        "tool": common.TOOL_NAME,
        "tool_version": common.TOOL_VERSION,
        "created_at": common.now_utc(),
        "inputs": source_counts,
        "aliases": common.relative_path(args.aliases, args.outdir)
        if args.aliases else "",
        "source_note": args.source_note,
        "counts": {
            "genes": len(gene_rows),
            "evidence_rows": len(merged),
            "duplicate_rows_merged": len(all_rows) - len(merged),
            "rows_dropped_without_accession": total_dropped,
            "unresolved_terms": len(unresolved),
            "symbol_status": status_counts,
        },
        "rules": {
            "key": "(gene_symbol, gse); conflicting values keep the first "
                   "non-empty value and set field_conflict = 1",
            "release_date": "normalised to YYYYMMDD",
            "experiment_type": "HTML breaks become '; '",
            "n_samples_total": "sum over unique series, not a count of samples "
                               "used in this study",
        },
        "emitted_gene_list": common.relative_path(args.emit_restage_gene_list, args.outdir)
        if args.emit_restage_gene_list else "",
        "emitted_gene_count": emitted,
    }
    common.write_json(metadata_path, metadata)

    common.log("wrote %s (%s genes)" % (gene_path, len(gene_rows)))
    common.log("wrote %s (%s rows)" % (evidence_path, len(merged)))
    if unresolved:
        common.log("%s unresolved query term(s); see %s"
                   % (len(unresolved), unresolved_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
