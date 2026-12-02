#!/usr/bin/env python3
"""Retrieve GEO series metadata for a list of query terms.

Two backends are available:

``eutils`` (default)
    NCBI E-utilities, ``esearch`` plus ``esummary`` on ``db=gds``. This is the
    documented public API, so no undocumented page scraping is involved.

``html``
    Offline parsing of series pages saved by the user from a browser. No live
    request is made. Use it when a host cannot reach NCBI, or to reproduce an
    earlier HTML-scraped table.

Every response is cached so a run can be repeated offline. The output schema is
identical for both backends; fields that a backend cannot supply stay empty and
are declared in ``run_metadata.json``.

Example
-------
    python3 fetch_geo_series.py \
        --genes examples/example_gene_queries.tsv \
        --outdir results \
        --email user@example.org
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import geo_common as common
import geo_html

DEFAULT_KEYWORDS = "treatment,response"
DEFAULT_ORGANISM = "Homo sapiens"
DEFAULT_ENTRY_TYPES = (
    "Expression profiling by array,"
    "Expression profiling by high throughput sequencing"
)

EVIDENCE_COLUMNS = (
    "query_term",
    "gene_symbol",
    "symbol_status",
    "gse",
    "platform",
    "organism",
    "organism_match",
    "n_samples",
    "experiment_type",
    "release_date",
    "supplementary_formats",
    "ftp_url",
    "https_url",
    "title",
    "summary",
    "overall_design",
    "sample_ids",
    "source_backend",
    "source_url",
    "retrieved_at",
)

UNIQUE_COLUMNS = (
    "gse",
    "platform",
    "organism",
    "organism_match",
    "n_samples",
    "experiment_type",
    "release_date",
    "supplementary_formats",
    "https_url",
    "title",
    "n_query_terms",
    "query_terms",
)

LOG_COLUMNS = (
    "query_term",
    "gene_symbol",
    "status",
    "n_hits",
    "n_series",
    "n_outside_dates",
    "fetch_source",
    "detail",
    "timestamp",
)


def date_within(value, low, high):
    """Return True when a YYYYMMDD release date satisfies the supplied bounds.

    A record without a parsed release date is kept only when no bound was given,
    because its inclusion could not be verified against the request.
    """
    if not low and not high:
        return True
    if not value:
        return False
    if low and value < low:
        return False
    if high and value > high:
        return False
    return True


def apply_date_bounds(rows, low, high):
    """Split rows into those inside and outside the requested date window."""
    if not low and not high:
        return rows, 0
    kept = [row for row in rows if date_within(row.get("release_date", ""), low, high)]
    return kept, len(rows) - len(kept)


def build_query(term, keywords, organism, entry_types):
    """Build the documented GEO query used by the reference workflow."""
    clauses = ["%s[Title]" % term]
    cleaned_keywords = [item.strip() for item in keywords if item.strip()]
    if cleaned_keywords:
        joined = " OR ".join('"%s"[All Fields]' % item for item in cleaned_keywords)
        clauses.append("(%s)" % joined)
    query = "(%s)" % " AND ".join(clauses)
    if organism:
        query = "(%s AND \"%s\"[porgn])" % (query, organism)
    filters = ["gse[Filter]"]
    cleaned_types = [item.strip() for item in entry_types if item.strip()]
    if cleaned_types:
        joined = " OR ".join('"%s"[Filter]' % item for item in cleaned_types)
        filters.append("(%s)" % joined)
    query = "%s AND (%s)" % (query, " AND ".join(filters))
    return query


def resolve_symbol(term, aliases):
    entry = aliases.get(term.upper())
    if entry:
        symbol, status = entry[0], entry[1]
        if status == "non_symbol" and not symbol:
            return term, "non_symbol"
        if symbol:
            return symbol, status or "alias"
    if re.match(r"^[A-Za-z][A-Za-z0-9-]{1,14}$", term):
        return term.upper(), "unmapped"
    return term, "non_symbol"


def esearch(term, args, limiter):
    query = build_query(term, args.keywords, args.organism, args.entry_types)
    url = common.EUTILS_BASE + "/esearch.fcgi"
    params = {
        "db": "gds",
        "term": query,
        "retmode": "json",
        "retmax": str(args.max_per_gene),
    }
    if args.email:
        params["email"] = args.email
    if args.tool:
        params["tool"] = args.tool
    if args.api_key:
        params["api_key"] = args.api_key
    cache_name = "%s_%s.json" % (common.safe_name(term), common.short_hash(query))
    cache_path = os.path.join(args.cache_dir, "eutils", "search", cache_name)
    text, source = common.fetch_text(
        url, params, timeout=args.timeout, retries=args.retries,
        limiter=limiter, cache_path=cache_path, offline=args.offline,
    )
    payload = json.loads(text)
    result = payload.get("esearchresult", {})
    return result.get("idlist", []), int(result.get("count", 0) or 0), source, query


def esummary(uids, args, limiter):
    url = common.EUTILS_BASE + "/esummary.fcgi"
    params = {"db": "gds", "id": ",".join(uids), "retmode": "json"}
    if args.email:
        params["email"] = args.email
    if args.tool:
        params["tool"] = args.tool
    if args.api_key:
        params["api_key"] = args.api_key
    cache_name = "%s.json" % common.short_hash(",".join(uids), 16)
    cache_path = os.path.join(args.cache_dir, "eutils", "summary", cache_name)
    text, source = common.fetch_text(
        url, params, timeout=args.timeout, retries=args.retries,
        limiter=limiter, cache_path=cache_path, offline=args.offline,
    )
    payload = json.loads(text)
    result = payload.get("result", {})
    records = []
    for uid in result.get("uids", []):
        record = result.get(uid) or {}
        if record:
            records.append(record)
    return records, source


def format_platforms(value):
    """Backwards-compatible alias for the shared implementation."""
    return common.format_platforms(value)


def organism_status(taxon, requested):
    """Describe how a record's organism field relates to the requested one."""
    if not requested:
        return ""
    items = [item.strip().lower() for item in re.split(r"[;]", taxon or "") if item.strip()]
    if not items:
        return "unknown"
    wanted = requested.strip().lower()
    if items == [wanted]:
        return "exact"
    if wanted in items:
        return "includes"
    return "other"


def record_to_row(record, term, args, backend="eutils"):
    accession = (record.get("accession") or "").strip()
    if not accession.startswith("GSE"):
        return None
    platform = format_platforms(record.get("gpl"))
    taxon = common.strip_html(record.get("taxon"))
    ftp_link = record.get("ftplink") or ""
    https_link = ftp_link.replace(common.GEO_FTP_HOST, common.GEO_HTTPS_HOST) if ftp_link else ""
    sample_ids = [item.get("accession", "") for item in (record.get("samples") or [])]
    symbol, status = resolve_symbol(term, args.alias_map)
    return {
        "query_term": term,
        "gene_symbol": symbol,
        "symbol_status": status,
        "gse": accession,
        "platform": platform,
        "organism": taxon,
        "organism_match": organism_status(taxon, args.organism),
        "n_samples": common.first_non_empty(record.get("n_samples")),
        "experiment_type": common.strip_html(record.get("gdstype")),
        "release_date": common.compact_date(record.get("pdat")),
        "supplementary_formats": common.strip_html(record.get("suppfile")),
        "ftp_url": ftp_link,
        "https_url": https_link,
        "title": common.strip_html(record.get("title")),
        "summary": common.strip_html(record.get("summary")),
        "overall_design": "",
        "sample_ids": "|".join([item for item in sample_ids if item]),
        "source_backend": backend,
        "source_url": common.GEO_ACC_URL + accession,
        "retrieved_at": common.now_utc(),
    }


def html_record_to_row(record, accession, term, args):
    symbol, status = resolve_symbol(term, args.alias_map)
    return {
        "query_term": term,
        "gene_symbol": symbol,
        "symbol_status": status,
        "gse": accession,
        "platform": record.get("platform", ""),
        "organism": record.get("organism", ""),
        "organism_match": organism_status(record.get("organism", ""), args.organism),
        "n_samples": record.get("n_samples", ""),
        "experiment_type": record.get("experiment_type", ""),
        "release_date": record.get("release_date", ""),
        "supplementary_formats": "",
        "ftp_url": record.get("ftp", ""),
        "https_url": (record.get("ftp", "") or "").replace(
            common.GEO_FTP_HOST, common.GEO_HTTPS_HOST
        ),
        "title": record.get("title", ""),
        "summary": record.get("summary", ""),
        "overall_design": record.get("overall_design", ""),
        "sample_ids": "|".join(record.get("sample_ids", [])),
        "source_backend": "html",
        "source_url": common.GEO_ACC_URL + accession,
        "retrieved_at": common.now_utc(),
    }


def run_eutils(term, args, limiter, log_rows):
    symbol, _ = resolve_symbol(term, args.alias_map)
    try:
        uids, total, source, query = esearch(term, args, limiter)
    except common.OfflineCacheMiss:
        log_rows.append({
            "query_term": term, "gene_symbol": symbol, "status": "cache_miss",
            "n_hits": 0, "n_series": 0, "fetch_source": "",
            "detail": "no cached esearch response", "timestamp": common.now_utc(),
        })
        return [], []
    except Exception as error:  # noqa: BLE001 - reported in the log table
        log_rows.append({
            "query_term": term, "gene_symbol": symbol, "status": "error",
            "n_hits": 0, "n_series": 0, "n_outside_dates": 0,
            "fetch_source": "", "detail": common.redact_text(error),
            "timestamp": common.now_utc(),
        })
        return [], []

    if not uids:
        log_rows.append({
            "query_term": term, "gene_symbol": symbol, "status": "no_hits",
            "n_hits": total, "n_series": 0, "n_outside_dates": 0,
            "fetch_source": source, "detail": "",
            "timestamp": common.now_utc(),
        })
        return [], []

    records = []
    summary_source = source
    for start in range(0, len(uids), 200):
        try:
            batch, batch_source = esummary(uids[start:start + 200], args, limiter)
        except common.OfflineCacheMiss:
            log_rows.append({
                "query_term": term, "gene_symbol": symbol, "status": "cache_miss",
                "n_hits": total, "n_series": len(records), "n_outside_dates": 0,
                "fetch_source": "", "detail": "no cached esummary response",
                "timestamp": common.now_utc(),
            })
            break
        except Exception as error:  # noqa: BLE001
            log_rows.append({
                "query_term": term, "gene_symbol": symbol, "status": "error",
                "n_hits": total, "n_series": len(records), "n_outside_dates": 0,
                "fetch_source": "", "detail": common.redact_text(error),
                "timestamp": common.now_utc(),
            })
            break
        records.extend(batch)
        if batch_source == "cache":
            summary_source = "cache"

    rows = []
    for record in records:
        row = record_to_row(record, term, args, backend="eutils")
        if row:
            rows.append(row)

    rows, outside = apply_date_bounds(rows, args.date_from, args.date_to)

    detail = ""
    if total > len(uids):
        detail = "esearch count %s, retrieved %s (raise --max-per-gene)" % (total, len(uids))
    if outside:
        detail = (detail + "; " if detail else "") + \
            "%s outside the release-date window" % outside
    log_rows.append({
        "query_term": term, "gene_symbol": symbol,
        "status": "ok" if rows else "no_series",
        "n_hits": total, "n_series": len(rows), "n_outside_dates": outside,
        "fetch_source": summary_source if records else source, "detail": detail,
        "timestamp": common.now_utc(),
    })
    return rows, [query]


def run_html(term, args, log_rows):
    symbol, _ = resolve_symbol(term, args.alias_map)
    page_dir = args.page_dir
    if not page_dir:
        log_rows.append({
            "query_term": term, "gene_symbol": symbol, "status": "error",
            "n_hits": 0, "n_series": 0, "fetch_source": "",
            "detail": "--page-dir is required for the html backend",
            "timestamp": common.now_utc(),
        })
        return []

    search_page = os.path.join(page_dir, "search", "%s.html" % common.safe_name(term))
    if not os.path.exists(search_page):
        search_page = os.path.join(page_dir, "%s.html" % common.safe_name(term))
    if not os.path.exists(search_page):
        log_rows.append({
            "query_term": term, "gene_symbol": symbol, "status": "no_page",
            "n_hits": 0, "n_series": 0, "fetch_source": "",
            "detail": "expected %s" % search_page, "timestamp": common.now_utc(),
        })
        return []

    with open(search_page, "r", encoding="utf-8", errors="replace") as handle:
        accessions = geo_html.parse_search_page(handle.read())
    accessions = accessions[:args.max_per_gene]

    rows = []
    missing_pages = 0
    for accession in accessions:
        series_page = os.path.join(page_dir, "series", "%s.html" % accession)
        if not os.path.exists(series_page):
            series_page = os.path.join(page_dir, "%s.html" % accession)
        if not os.path.exists(series_page):
            missing_pages += 1
            continue
        with open(series_page, "r", encoding="utf-8", errors="replace") as handle:
            record = geo_html.parse_series_page(handle.read())
        rows.append(html_record_to_row(record, accession, term, args))

    rows, outside = apply_date_bounds(rows, args.date_from, args.date_to)

    detail = ""
    if missing_pages:
        detail = "%s saved series page(s) absent" % missing_pages
    if outside:
        detail = (detail + "; " if detail else "") + \
            "%s outside the release-date window" % outside
    log_rows.append({
        "query_term": term, "gene_symbol": symbol,
        "status": "ok" if rows else "no_series",
        "n_hits": len(accessions), "n_series": len(rows), "n_outside_dates": outside,
        "fetch_source": "page_files", "detail": detail,
        "timestamp": common.now_utc(),
    })
    return rows


def dedupe_unique(rows):
    """Collapse the long table to one row per GSE, keeping query terms."""
    seen = {}
    order = []
    for row in rows:
        key = row["gse"]
        if key not in seen:
            seen[key] = dict(row)
            seen[key]["_terms"] = [row["query_term"]]
            order.append(key)
        else:
            if row["query_term"] not in seen[key]["_terms"]:
                seen[key]["_terms"].append(row["query_term"])
            for field in ("title", "summary", "overall_design", "organism",
                          "organism_match", "experiment_type", "https_url",
                          "supplementary_formats"):
                if not seen[key].get(field) and row.get(field):
                    seen[key][field] = row[field]

    unique_rows = []
    for key in order:
        item = seen[key]
        terms = item.pop("_terms")
        item["n_query_terms"] = len(terms)
        item["query_terms"] = "|".join(terms)
        unique_rows.append(item)
    return unique_rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Retrieve GEO series metadata for SASP query terms.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--genes", required=True,
                        help="query terms, one per line or in a table column")
    parser.add_argument("--gene-column", default=None,
                        help="column name when --genes is a table")
    parser.add_argument("--outdir", required=True, help="output directory")
    parser.add_argument("--backend", choices=("eutils", "html"), default="eutils")
    parser.add_argument("--page-dir", default=None,
                        help="html backend: directory of pages saved by a browser")
    parser.add_argument("--cache-dir", default=None,
                        help="response cache, default <outdir>/cache")
    parser.add_argument("--offline", action="store_true",
                        help="serve responses from the cache only")
    parser.add_argument("--strict-offline", action="store_true",
                        help="exit with code 3 if any cache entry is missing")
    parser.add_argument("--max-per-gene", type=int, default=50,
                        help="maximum number of series retrieved per term")
    parser.add_argument("--delay", type=float, default=None,
                        help="minimum seconds between requests")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--keywords", default=DEFAULT_KEYWORDS,
                        help="comma separated free-text terms joined with OR")
    parser.add_argument("--organism", default=DEFAULT_ORGANISM,
                        help="GEO organism filter, empty string disables it")
    parser.add_argument("--entry-types", default=DEFAULT_ENTRY_TYPES,
                        help="comma separated GEO entry-type filters")
    parser.add_argument("--gene-aliases", default=None,
                        help="TSV with query_term and gene_symbol columns")
    parser.add_argument("--date-from", default=None,
                        help="keep series released on or after this date "
                             "(YYYY-MM-DD or YYYYMMDD)")
    parser.add_argument("--date-to", default=None,
                        help="keep series released on or before this date")
    parser.add_argument("--email", default=os.environ.get("NCBI_EMAIL", ""),
                        help="contact email sent to NCBI")
    parser.add_argument("--tool", default=common.TOOL_NAME)
    parser.add_argument("--api-key-env", default="NCBI_API_KEY",
                        help="environment variable holding an NCBI API key")
    parser.add_argument("--limit-genes", type=int, default=0,
                        help="only process the first N terms")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.keywords = [item for item in (args.keywords or "").split(",") if item.strip()]
    args.entry_types = [item for item in (args.entry_types or "").split(",") if item.strip()]
    args.cache_dir = args.cache_dir or os.path.join(args.outdir, "cache")
    args.api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    args.alias_map = common.load_aliases(args.gene_aliases)
    args.offline = args.offline or args.strict_offline

    try:
        args.date_from = common.parse_date_strict(args.date_from, "--date-from")
        args.date_to = common.parse_date_strict(args.date_to, "--date-to")
    except ValueError as error:
        common.log(str(error))
        return 2
    if args.date_from and args.date_to and args.date_from > args.date_to:
        common.log("--date-from is later than --date-to")
        return 2

    terms = common.read_terms(args.genes, args.gene_column)
    if args.limit_genes:
        terms = terms[:args.limit_genes]
    if not terms:
        common.log("no query terms found in %s" % args.genes)
        return 2

    if args.delay is None:
        args.delay = 0.11 if args.api_key else 0.34
    limiter = common.RateLimiter(args.delay)

    os.makedirs(args.outdir, exist_ok=True)
    rows = []
    log_rows = []
    queries = []

    for index, term in enumerate(terms, start=1):
        common.log("%s/%s %s" % (index, len(terms), term))
        if args.backend == "html":
            rows.extend(run_html(term, args, log_rows))
        else:
            term_rows, term_queries = run_eutils(term, args, limiter, log_rows)
            rows.extend(term_rows)
            queries.extend(term_queries)

    evidence_path = os.path.join(args.outdir, "geo_series_evidence.csv")
    unique_path = os.path.join(args.outdir, "geo_series_unique.csv")
    log_path = os.path.join(args.outdir, "fetch_log.csv")

    common.write_csv(evidence_path, rows, EVIDENCE_COLUMNS)
    unique_rows = dedupe_unique(rows)
    common.write_csv(unique_path, unique_rows, UNIQUE_COLUMNS)
    common.write_csv(log_path, log_rows, LOG_COLUMNS)

    statuses = {}
    for row in log_rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1

    metadata = {
        "tool": common.TOOL_NAME,
        "tool_version": common.TOOL_VERSION,
        "created_at": common.now_utc(),
        "backend": args.backend,
        "offline": bool(args.offline),
        "inputs": {
            "genes": common.relative_path(args.genes, args.outdir),
            "aliases": common.relative_path(args.gene_aliases, args.outdir)
            if args.gene_aliases else "",
        },
        "query": {
            "template": "{term}[Title] AND (keyword OR ...) AND organism[porgn] "
                        "AND (gse[Filter] AND (entry types))",
            "keywords": args.keywords,
            "organism": args.organism,
            "entry_types": args.entry_types,
            "max_per_gene": args.max_per_gene,
            "date_from": args.date_from,
            "date_to": args.date_to,
            "sent_queries": sorted(set(queries)),
        },
        "endpoints": {
            "esearch": common.EUTILS_BASE + "/esearch.fcgi?db=gds",
            "esummary": common.EUTILS_BASE + "/esummary.fcgi?db=gds",
            "series_page": common.GEO_ACC_URL + "GSE......",
        },
        "counts": {
            "terms": len(terms),
            "evidence_rows": len(rows),
            "unique_series": len(unique_rows),
            "outside_date_window": sum(row.get("n_outside_dates", 0)
                                      for row in log_rows),
            "status": statuses,
        },
        "cache_dir": common.relative_path(args.cache_dir, args.outdir),
        "api_key_used": bool(args.api_key),
        "fields_not_supplied_by_backend": (
            ["overall_design", "supplementary formats", "ftp_url"]
            if args.backend == "html" else ["overall_design"]
        ),
        "notes": [
            "ftp_url is taken from the NCBI record; https_url is the same path "
            "on the HTTPS mirror.",
            "overall_design is not exposed by E-utilities and is left empty.",
            "release_date is recorded for every series; --date-from/--date-to "
            "filter on it, and a series without a parsed date is excluded when "
            "either bound is set.",
        ],
    }
    common.write_json(os.path.join(args.outdir, "run_metadata.json"), metadata)

    common.log("wrote %s (%s rows)" % (evidence_path, len(rows)))
    common.log("wrote %s (%s rows)" % (unique_path, len(unique_rows)))
    if args.strict_offline and statuses.get("cache_miss"):
        common.log("strict offline: %s cache miss(es)" % statuses["cache_miss"])
        return common.CACHE_MISS_EXIT_CODE
    return 0


if __name__ == "__main__":
    sys.exit(main())
