#!/usr/bin/env python3
"""Download GEO supplementary files for series listed in an evidence table.

The directory layout on the NCBI mirror is derived from the accession, so no
URL has to be stored: ``GSE135221`` maps to
``.../geo/series/GSE135nnn/GSE135221/suppl/``. Only public metadata and public
supplementary files are accessed.

``--dry-run`` writes a manifest with the URLs that would be fetched and makes no
file download, which makes the step safe to rehearse and review.

Example
-------
    python3 download_geo_supplementary.py \
        --evidence results/geo_series_evidence.csv \
        --outdir downloads --pattern '.(txt|tar)$' --dry-run
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import geo_common as common

MANIFEST_COLUMNS = (
    "gene_symbol",
    "query_term",
    "gse",
    "file_name",
    "bytes",
    "status",
    "url",
    "local_path",
    "detail",
    "timestamp",
)

HREF_PATTERN = re.compile(r'href="([^"]+)"', re.IGNORECASE)


def series_dir_url(gse):
    """Return the supplementary directory URL for a GSE accession."""
    match = re.match(r"^GSE(\d+)$", gse.strip().upper())
    if not match:
        raise ValueError("not a GSE accession: %r" % gse)
    digits = match.group(1)
    padded = digits[:-3] + "nnn" if len(digits) > 3 else "nnn"
    return "%s/geo/series/GSE%s/%s/suppl/" % (
        common.GEO_HTTPS_HOST, padded, "GSE" + digits
    )


def safe_relative_name(href):
    """Decode an href and return a plain basename, or None when unsafe.

    A link is rejected when decoding introduces a path separator or a parent
    reference, so a crafted directory listing cannot place a file outside the
    output root.
    """
    decoded = urllib.parse.unquote(str(href or "")).strip()
    if not decoded:
        return None
    if decoded.startswith(("../", "/", "?", "#", "http:", "https:", "ftp:")):
        return None
    normalised = decoded.replace("\\", "/")
    if "/" in normalised or normalised in (".", ".."):
        return None
    if os.path.basename(normalised) != normalised:
        return None
    return normalised


def within_root(path, root):
    """Return True when ``path`` resolves inside ``root``."""
    resolved = os.path.realpath(path)
    anchor = os.path.realpath(root)
    return resolved == anchor or resolved.startswith(anchor + os.sep)


def list_files(directory_url, args, limiter):
    cache_path = os.path.join(args.cache_dir, "listing",
                              common.cache_file_name(directory_url, ".html"))
    text, source = common.fetch_text(
        directory_url, timeout=args.timeout, retries=args.retries,
        limiter=limiter, cache_path=cache_path, offline=args.offline,
    )
    ordered = []
    rejected = []
    seen = set()
    for href in HREF_PATTERN.findall(text):
        name = safe_relative_name(href)
        if name is None:
            decoded = urllib.parse.unquote(href).strip()
            navigational = (not decoded or decoded in (".", "..") or
                            decoded.startswith(("?", "#", "http:", "https:",
                                                "ftp:")))
            if not navigational:
                rejected.append(decoded)
            continue
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered, rejected, source


def download(url, target, args, limiter):
    if args.skip_existing and os.path.exists(target) and os.path.getsize(target) > 0:
        return os.path.getsize(target), "skipped"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if limiter is not None:
        limiter.wait()
    request = urllib.request.Request(url, headers={"User-Agent": common.USER_AGENT})
    total = 0
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            with open(target, "wb") as handle:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    total += len(chunk)
                    if args.max_bytes and total > args.max_bytes:
                        raise RuntimeError(
                            "file exceeds --max-bytes (%s)" % args.max_bytes
                        )
                    handle.write(chunk)
    except Exception:
        if os.path.exists(target):
            try:
                os.remove(target)
            except OSError:
                pass
        raise
    return total, "downloaded"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Download GEO supplementary files for an evidence table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--evidence", required=True,
                        help="geo_series_evidence.csv or sasp_gene_geo_evidence.csv")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--cache-dir", default=None,
                        help="directory listing cache, default <outdir>/cache")
    parser.add_argument("--genes", default=None,
                        help="comma separated gene symbols to keep")
    parser.add_argument("--pattern", default=None,
                        help="regular expression matched against file names")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after N planned or downloaded files, "
                             "0 means no limit")
    parser.add_argument("--max-bytes", type=int, default=0,
                        help="per-file size limit, 0 means no limit")
    parser.add_argument("--dry-run", action="store_true",
                        help="write the manifest without downloading")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--offline", action="store_true",
                        help="use cached directory listings only")
    parser.add_argument("--delay", type=float, default=0.34)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=60)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.cache_dir = args.cache_dir or os.path.join(args.outdir, "cache")
    limiter = common.RateLimiter(args.delay)
    pattern = re.compile(args.pattern) if args.pattern else None
    genes = [item.strip() for item in (args.genes or "").split(",") if item.strip()]

    columns, rows = common.read_table(args.evidence)
    lowered = {name.lower(): name for name in columns}
    gse_key = lowered.get("gse")
    gene_key = lowered.get("gene_symbol")
    term_key = lowered.get("query_term", gene_key)
    if gse_key is None:
        raise SystemExit("evidence table needs a gse column: %s" % args.evidence)

    seen = set()
    manifest = []
    downloaded = 0
    processed = 0
    rejected_names = 0
    limit_reached = False

    def limit_hit():
        return bool(args.limit) and processed >= args.limit

    for row in rows:
        if limit_hit():
            limit_reached = True
            break
        gse = (row.get(gse_key) or "").strip().upper()
        if not gse or gse in seen:
            continue
        seen.add(gse)
        gene = (row.get(gene_key) or "").strip() if gene_key else ""
        term = (row.get(term_key) or "").strip() if term_key else ""
        if genes and gene not in genes:
            continue

        try:
            directory_url = series_dir_url(gse)
        except ValueError as error:
            manifest.append({
                "gene_symbol": gene, "query_term": term, "gse": gse,
                "file_name": "", "bytes": "", "status": "invalid_accession",
                "url": "", "local_path": "", "detail": str(error),
                "timestamp": common.now_utc(),
            })
            continue

        try:
            names, rejected, source = list_files(directory_url, args, limiter)
        except common.OfflineCacheMiss:
            manifest.append({
                "gene_symbol": gene, "query_term": term, "gse": gse,
                "file_name": "", "bytes": "", "status": "cache_miss",
                "url": directory_url, "local_path": "",
                "detail": "no cached listing", "timestamp": common.now_utc(),
            })
            continue
        except (RuntimeError, urllib.error.HTTPError) as error:
            manifest.append({
                "gene_symbol": gene, "query_term": term, "gse": gse,
                "file_name": "", "bytes": "", "status": "listing_failed",
                "url": directory_url, "local_path": "", "detail": str(error),
                "timestamp": common.now_utc(),
            })
            continue

        for unsafe in rejected:
            rejected_names += 1
            manifest.append({
                "gene_symbol": gene, "query_term": term, "gse": gse,
                "file_name": unsafe, "bytes": "", "status": "unsafe_name",
                "url": "", "local_path": "", "detail": "link not reduced to a "
                "plain file name inside the output root",
                "timestamp": common.now_utc(),
            })

        for name in names:
            if limit_hit():
                limit_reached = True
                break
            if pattern and not pattern.search(name):
                continue
            url = directory_url + urllib.parse.quote(name)
            target = os.path.join(args.outdir, common.safe_name(gene or "unassigned"),
                                  gse, name)
            if not within_root(target, args.outdir):
                rejected_names += 1
                manifest.append({
                    "gene_symbol": gene, "query_term": term, "gse": gse,
                    "file_name": name, "bytes": "", "status": "unsafe_target",
                    "url": url, "local_path": "", "detail": "resolved path "
                    "escapes the output root", "timestamp": common.now_utc(),
                })
                continue
            if args.dry_run:
                processed += 1
                manifest.append({
                    "gene_symbol": gene, "query_term": term, "gse": gse,
                    "file_name": name, "bytes": "", "status": "planned",
                    "url": url,
                    "local_path": common.relative_path(target, args.outdir),
                    "detail": "dry-run", "timestamp": common.now_utc(),
                })
                continue
            try:
                size, status = download(url, target, args, limiter)
            except Exception as error:  # noqa: BLE001 - recorded per file
                processed += 1
                manifest.append({
                    "gene_symbol": gene, "query_term": term, "gse": gse,
                    "file_name": name, "bytes": "", "status": "failed",
                    "url": url,
                    "local_path": common.relative_path(target, args.outdir),
                    "detail": common.redact_text(error),
                    "timestamp": common.now_utc(),
                })
                continue
            processed += 1
            if status == "downloaded":
                downloaded += 1
            manifest.append({
                "gene_symbol": gene, "query_term": term, "gse": gse,
                "file_name": name, "bytes": size, "status": status,
                "url": url,
                "local_path": common.relative_path(target, args.outdir),
                "detail": source, "timestamp": common.now_utc(),
            })

    manifest_path = os.path.join(args.outdir, "download_manifest.csv")
    common.write_csv(manifest_path, manifest, MANIFEST_COLUMNS)
    metadata = {
        "tool": common.TOOL_NAME,
        "tool_version": common.TOOL_VERSION,
        "created_at": common.now_utc(),
        "evidence": common.relative_path(args.evidence, args.outdir),
        "dry_run": bool(args.dry_run),
        "pattern": args.pattern or "",
        "limit": args.limit,
        "limit_reached": limit_reached,
        "genes": genes,
        "counts": {
            "series": len(seen),
            "manifest_rows": len(manifest),
            "planned": sum(1 for item in manifest if item["status"] == "planned"),
            "downloaded": downloaded,
            "processed": processed,
            "rejected_names": rejected_names,
        },
        "url_rule": "GSE<d> -> /geo/series/GSE<prefix>nnn/GSE<d>/suppl/ on the "
                    "HTTPS mirror of the NCBI FTP site",
    }
    common.write_json(os.path.join(args.outdir, "download_metadata.json"), metadata)
    common.log("wrote %s (%s rows, %s downloaded, %s processed)"
               % (manifest_path, len(manifest), downloaded, processed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
