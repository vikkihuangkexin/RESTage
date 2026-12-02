"""Dependency-free parsing of saved GEO HTML pages.

The html backend never scrapes a live site. It reads pages that a user saved
from a browser, which is the supported fallback when a server's egress is
blocked or rate limited. Two page kinds are understood:

* a GEO DataSets search result page, from which series accessions are read;
* a GEO series page (``acc.cgi?acc=GSE...``), from which the metadata fields
  used by this workflow are read.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

MONTHS = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
    "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}

FIELD_LABELS = (
    "title",
    "summary",
    "overall design",
    "organism",
    "experiment type",
    "status",
    "platforms",
    "samples",
)


class _TableParser(HTMLParser):
    """Collect table rows as ``[{"text": str, "links": [(href, text)]}]``."""

    def __init__(self):
        HTMLParser.__init__(self, convert_charrefs=True)
        self.rows = []
        self._row = None
        self._cell = None
        self._link = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            if self._row is None:
                self._row = []
            self._cell = {"text": [], "links": []}
        elif tag == "a" and self._cell is not None:
            self._link = {"href": attributes.get("href") or "", "text": []}
        elif tag == "br" and self._cell is not None:
            self._cell["text"].append(" ")

    def handle_startendtag(self, tag, attrs):
        if tag == "br" and self._cell is not None:
            self._cell["text"].append(" ")

    def handle_data(self, data):
        if self._cell is None:
            return
        self._cell["text"].append(data)
        if self._link is not None:
            self._link["text"].append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._link is not None and self._cell is not None:
            self._cell["links"].append(
                (self._link["href"], " ".join("".join(self._link["text"]).split()))
            )
            self._link = None
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            text = " ".join("".join(self._cell["text"]).split())
            self._row.append({"text": text, "links": self._cell["links"]})
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None


def _rows(html):
    parser = _TableParser()
    parser.feed(html)
    parser.close()
    return parser.rows


def parse_search_page(html):
    """Return unique GSE accessions found on a GEO DataSets search page."""
    found = re.findall(r"acc\.cgi\?acc=(GSE\d+)", html)
    found += re.findall(r"\b(GSE\d{3,7})\b", html)
    seen = set()
    ordered = []
    for accession in found:
        if accession in seen:
            continue
        seen.add(accession)
        ordered.append(accession)
    return ordered


def _label_map(rows):
    mapping = {}
    for row in rows:
        if len(row) < 2:
            continue
        label = row[0]["text"].strip().rstrip(":").lower()
        if label in FIELD_LABELS and label not in mapping:
            mapping[label] = row[1]
    return mapping


def _parse_public_date(text):
    match = re.search(
        r"([A-Z][a-z]{2})[a-z]*\s+(\d{1,2}),?\s+(\d{4})", text or ""
    )
    if not match:
        return ""
    month = MONTHS.get(match.group(1).lower(), "")
    if not month:
        return ""
    return "%s%s%02d" % (match.group(3), month, int(match.group(2)))


def parse_series_page(html):
    """Parse one saved GEO series page into a metadata dict."""
    rows = _rows(html)
    labels = _label_map(rows)

    title = labels.get("title", {}).get("text", "")
    summary = labels.get("summary", {}).get("text", "")
    design = labels.get("overall design", {}).get("text", "")
    organism = labels.get("organism", {}).get("text", "")
    experiment_type = labels.get("experiment type", {}).get("text", "")
    status_text = labels.get("status", {}).get("text", "")

    platform = ""
    platform_cell = labels.get("platforms")
    if platform_cell:
        candidates = [text for _, text in platform_cell.get("links", [])]
        candidates.append(platform_cell.get("text", ""))
        for candidate in candidates:
            match = re.search(r"GPL\d+", candidate or "")
            if match:
                platform = match.group(0)
                break

    samples = ""
    sample_match = re.search(r"Samples\s*\((\d[\d,]*)\)", html)
    if sample_match:
        samples = sample_match.group(1).replace(",", "")
    else:
        sample_match = re.search(r"(\d[\d,]*)\s+Samples", html)
        if sample_match:
            samples = sample_match.group(1).replace(",", "")

    sample_ids = []
    for row in rows:
        for cell in row:
            if re.match(r"^GSM\d+", cell["text"]):
                sample_ids.append(cell["text"].split()[0])

    ftp_links = []
    http_links = []
    for row in rows:
        for cell in row:
            for href, _ in cell["links"]:
                if not href:
                    continue
                if href.startswith("ftp://ftp.ncbi.nlm.nih.gov/geo/series"):
                    ftp_links.append(href)
                elif href.startswith(("http://", "https://")) and "/geo/" in href:
                    http_links.append(href)

    def unique(values):
        seen = set()
        ordered = []
        for value in values:
            if value not in seen:
                seen.add(value)
                ordered.append(value)
        return ordered

    return {
        "title": title,
        "summary": summary,
        "overall_design": design,
        "organism": organism,
        "experiment_type": experiment_type,
        "release_date": _parse_public_date(status_text),
        "platform": platform,
        "n_samples": samples,
        "sample_ids": unique(sample_ids),
        "ftp": "|".join(unique(ftp_links)),
        "http": "|".join(unique(http_links)),
    }
