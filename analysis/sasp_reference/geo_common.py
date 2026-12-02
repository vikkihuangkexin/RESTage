"""Shared helpers for the SASP GEO reference retrieval scripts.

Standard library only. Every network call can be served from an on-disk cache,
which is what the ``--offline`` mode uses.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

TOOL_NAME = "restage-sasp-geo"
TOOL_VERSION = "1.0.0"
USER_AGENT = "%s/%s (reproducible GEO reference retrieval)" % (TOOL_NAME, TOOL_VERSION)

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
GEO_ACC_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
GEO_FTP_HOST = "ftp://ftp.ncbi.nlm.nih.gov"
GEO_HTTPS_HOST = "https://ftp.ncbi.nlm.nih.gov"

CACHE_MISS_EXIT_CODE = 3


class OfflineCacheMiss(RuntimeError):
    """Raised when offline mode is strict and a cache entry is absent."""


def log(message):
    line = "[%s] %s\n" % (TOOL_NAME, message)
    stream = sys.stderr
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        stream.write(line)
    except UnicodeEncodeError:
        stream.write(line.encode(encoding, "replace").decode(encoding, "replace"))
    stream.flush()


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_name(value):
    """Return a filesystem-safe token with no path separators."""
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    return token[:60] or "item"


def cache_file_name(value, suffix=""):
    """Return a cache file name that cannot collide after truncation.

    ``safe_name`` truncates, so two long URLs that share a prefix would map to
    the same cache entry. A short hash of the exact value keeps them distinct.
    """
    raw = str(value or "")
    return "%s_%s%s" % (safe_name(raw), short_hash(raw, 8), suffix)


def format_platforms(value):
    """Normalise a GEO platform field that may hold several GPL ids.

    The normalised form is ``GPL1;GPL2``, and both the retrieval and the
    normalisation paths call this function so the shared column cannot be
    spelled two different ways for the same series.
    """
    parts = [item.strip() for item in re.split(r"[;,\s]+", str(value or "")) if item.strip()]
    cleaned = []
    for item in parts:
        upper = item.upper()
        token = upper if upper.startswith("GPL") else "GPL%s" % item
        if token not in cleaned:
            cleaned.append(token)
    return ";".join(cleaned)


def readable_path(path):
    """Render a path as UTF-8 text even if the directory name is not UTF-8."""
    if not path:
        return ""
    text = str(path)
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return os.fsencode(text).decode("utf-8", "replace")


def relative_path(path, base):
    """Return ``path`` relative to ``base`` with forward slashes.

    A path outside ``base`` falls back to its basename, so generated metadata
    never records an absolute location of the host that produced it.
    """
    if not path:
        return ""
    target = os.path.abspath(path)
    root = os.path.abspath(base)
    try:
        relative = os.path.relpath(target, root)
    except ValueError:
        return readable_path(os.path.basename(target))
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return readable_path(os.path.basename(target))
    return readable_path(relative).replace(os.sep, "/")


SENSITIVE_PARAMS = ("api_key", "apikey", "api-key", "key", "token", "email")


def redact_url(url):
    """Mask credential-like query parameters so a URL can be logged safely."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    if not parts.query:
        return url
    pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    changed = False
    masked = []
    for name, value in pairs:
        if name.lower() in SENSITIVE_PARAMS:
            masked.append((name, "***"))
            changed = True
        else:
            masked.append((name, value))
    if not changed:
        return url
    query = urllib.parse.urlencode(masked, quote_via=urllib.parse.quote, safe="*")
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, parts.path, query, parts.fragment)
    )


def redact_text(message):
    """Mask credential-like parameters inside free text such as an exception."""
    text = str(message)
    for name in SENSITIVE_PARAMS:
        text = re.sub(r"(%s=)[^&\s\"']+" % re.escape(name), r"\1***", text,
                      flags=re.IGNORECASE)
    return text


def short_hash(value, length=10):
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:length]


class RateLimiter(object):
    """Enforce a minimum interval between two requests."""

    def __init__(self, min_interval):
        self.min_interval = max(float(min_interval), 0.0)
        self._last = 0.0

    def wait(self):
        if self.min_interval <= 0:
            return
        delta = time.time() - self._last
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self._last = time.time()


def fetch_text(url, params=None, timeout=30, retries=3, limiter=None,
               cache_path=None, offline=False, headers=None):
    """Fetch a URL as text, optionally through a cache.

    Returns ``(text, source)`` where source is ``"network"`` or ``"cache"``.
    Raises ``OfflineCacheMiss`` only when ``offline`` is True and the cache
    entry does not exist.
    """
    if params:
        url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)

    if cache_path is not None and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read(), "cache"

    if offline:
        raise OfflineCacheMiss("cache entry missing for %s" % redact_url(url))

    request_headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        request_headers.update(headers)

    last_error = None
    for attempt in range(1, max(int(retries), 1) + 1):
        if limiter is not None:
            limiter.wait()
        try:
            request = urllib.request.Request(url, headers=request_headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read().decode("utf-8", errors="replace")
            if cache_path is not None:
                parent = os.path.dirname(cache_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as handle:
                    handle.write(payload)
            return payload, "network"
        except urllib.error.HTTPError as error:
            last_error = "HTTP %s for %s" % (error.code, redact_url(url))
            if error.code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 30))
                continue
            break
        except (urllib.error.URLError, OSError) as error:
            last_error = "%s for %s" % (redact_text(error), redact_url(url))
            time.sleep(min(2 ** attempt, 30))
            continue

    raise RuntimeError(
        "request failed after %s attempt(s): %s" % (retries, redact_text(last_error))
    )


def write_csv(path, rows, columns):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
    return len(rows)

def write_json(path, payload):
    """Write JSON that stays valid even when a path holds undecodable bytes."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True, sort_keys=True)
        handle.write("\n")


def read_table(path):
    """Read a CSV or TSV file into ``(columns, rows)`` without pandas."""
    delimiter = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        if delimiter == "," and sample.count("\t") > sample.count(","):
            delimiter = "\t"
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = [name.strip() for name in (reader.fieldnames or [])]
        rows = []
        for raw in reader:
            row = {}
            for key, value in raw.items():
                if key is None:
                    continue
                row[key.strip()] = (value or "").strip()
            rows.append(row)
    return columns, rows


def read_terms(path, column=None):
    """Read query terms from a one-per-line file or the first/selected column."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        head = handle.read(4096)
        handle.seek(0)
        lines = [line.strip() for line in handle if line.strip()]

    looks_tabular = (
        ("," in head.split("\n")[0] or "\t" in head.split("\n")[0])
        and len(lines) > 1
    )
    if not looks_tabular:
        return [line for line in lines if not line.startswith("#")]

    columns, rows = read_table(path)
    key = column or (columns[0] if columns else None)
    if key is None:
        return []
    terms = []
    for row in rows:
        term = (row.get(key) or "").strip()
        if term and not term.startswith("#"):
            terms.append(term)
    return terms


def strip_html(value):
    """Convert a small HTML fragment into compact plain text."""
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"(?i)<br\s*/?>", "; ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<")
    text = text.replace("&gt;", ">").replace("&quot;", '"').replace("&#39;", "'")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ;")


def _valid_calendar_date(year, month, day):
    try:
        datetime(int(year), int(month), int(day))
    except ValueError:
        return False
    return True


def parse_date_strict(value, label="date"):
    """Parse an exact ``YYYY-MM-DD`` or ``YYYYMMDD`` value.

    Only those two spellings are accepted. Anything else, including a
    well-shaped but impossible calendar date, raises ``ValueError`` so a caller
    cannot silently lose a filter bound.
    """
    token = str(value or "").strip()
    if not token:
        return ""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", token)
    if not match:
        match = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", token)
    if not match:
        raise ValueError(
            "%s must be YYYY-MM-DD or YYYYMMDD, got %r" % (label, token)
        )
    year, month, day = match.group(1), match.group(2), match.group(3)
    if not _valid_calendar_date(year, month, day):
        raise ValueError("%s is not a valid calendar date: %r" % (label, token))
    return "%s%s%s" % (year, month, day)


def compact_date(value):
    """Normalise a source release date to ``YYYYMMDD``, or return empty.

    Source records use several spellings (``2020/09/15``, ``20200915``,
    ``2020-09-15``). The value is accepted only when it reduces to a real
    calendar date; anything else becomes empty instead of a fake timestamp.
    """
    token = str(value or "").strip()
    if not token:
        return ""
    match = re.fullmatch(r"(\d{4})\D?(\d{1,2})\D?(\d{1,2})", token)
    if not match:
        return ""
    year, month, day = match.group(1), match.group(2).zfill(2), match.group(3).zfill(2)
    if not _valid_calendar_date(year, month, day):
        return ""
    return "%s%s%s" % (year, month, day)


def first_non_empty(*values):
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def sum_numeric(values):
    total = 0
    for value in values:
        try:
            total += int(float(str(value)))
        except (TypeError, ValueError):
            continue
    return total


def load_aliases(path):
    """Load ``query_term -> (gene_symbol, symbol_status, note)`` from a TSV/CSV."""
    if not path:
        return {}
    columns, rows = read_table(path)
    lowered = {name.lower(): name for name in columns}
    term_key = lowered.get("query_term") or lowered.get("term") or (columns[0] if columns else None)
    symbol_key = lowered.get("gene_symbol") or lowered.get("symbol")
    if term_key is None or symbol_key is None:
        raise ValueError(
            "alias table needs a query_term and a gene_symbol column: %s" % path
        )
    status_key = lowered.get("symbol_status")
    note_key = lowered.get("note")
    aliases = {}
    for row in rows:
        term = (row.get(term_key) or "").strip()
        if not term or term.startswith("#"):
            continue
        aliases[term.upper()] = (
            (row.get(symbol_key) or "").strip(),
            (row.get(status_key) or "").strip() if status_key else "",
            (row.get(note_key) or "").strip() if note_key else "",
        )
    return aliases
