#!/usr/bin/env python3
"""Unit and integration checks for the SASP reference retrieval scripts.

Run with::

    python3 tests/test_sasp_reference.py

The checks are offline. They cover credential redaction, portable metadata
paths, release-date bounds, unsafe supplementary links, and the download-plan
limit.
"""

from __future__ import annotations

import csv
import importlib
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import geo_common  # noqa: E402
import download_geo_supplementary as downloader  # noqa: E402
import fetch_geo_series as fetcher  # noqa: E402


class RedactionTest(unittest.TestCase):
    def test_api_key_is_masked_in_url(self):
        url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
               "?db=gds&term=IL6&api_key=DUMMY-KEY-123&email=a@b.c")
        masked = geo_common.redact_url(url)
        self.assertNotIn("DUMMY-KEY-123", masked)
        self.assertIn("api_key=***", masked)
        self.assertIn("term=IL6", masked)

    def test_url_without_credentials_is_unchanged(self):
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds"
        self.assertEqual(geo_common.redact_url(url), url)

    def test_free_text_exception_is_masked(self):
        message = "HTTP 429 for url with api_key=DUMMY-KEY-123 and more text"
        self.assertNotIn("DUMMY-KEY-123", geo_common.redact_text(message))


class PortablePathTest(unittest.TestCase):
    def test_relative_inside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "inputs", "genes.tsv")
            self.assertEqual(geo_common.relative_path(target, tmp), "inputs/genes.tsv")

    def test_outside_root_falls_back_to_basename(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = tempfile.mkdtemp()
            try:
                target = os.path.join(other, "genes.tsv")
                self.assertEqual(geo_common.relative_path(target, tmp), "genes.tsv")
            finally:
                os.rmdir(other)


class StrictDateParseTest(unittest.TestCase):
    def test_both_documented_spellings_are_accepted(self):
        self.assertEqual(geo_common.parse_date_strict("2026-06-01"), "20260601")
        self.assertEqual(geo_common.parse_date_strict("20260601"), "20260601")
        self.assertEqual(geo_common.parse_date_strict(" 2026-06-01 "), "20260601")
        self.assertEqual(geo_common.parse_date_strict(""), "")

    def test_malformed_values_are_rejected(self):
        for value in ("not-a-date", "abc20260601xyz", "2026/06/01", "2026-6-1",
                      "26-06-01", "20260601extra", "2026-06"):
            with self.assertRaises(ValueError, msg=value):
                geo_common.parse_date_strict(value, "--date-from")

    def test_impossible_calendar_dates_are_rejected(self):
        for value in ("2026-13-01", "2026-13-99", "2026-02-30", "20261301",
                      "20260230", "20260000"):
            with self.assertRaises(ValueError, msg=value):
                geo_common.parse_date_strict(value, "--date-to")

    def test_error_message_names_the_option_and_value(self):
        with self.assertRaises(ValueError) as caught:
            geo_common.parse_date_strict("oops", "--date-from")
        self.assertIn("--date-from", str(caught.exception))
        self.assertIn("oops", str(caught.exception))

    def test_record_dates_are_validated_but_leniently_parsed(self):
        self.assertEqual(geo_common.compact_date("2020/09/15"), "20200915")
        self.assertEqual(geo_common.compact_date("2020-09-15"), "20200915")
        self.assertEqual(geo_common.compact_date("20200915"), "20200915")
        self.assertEqual(geo_common.compact_date("2020/13/45"), "")
        self.assertEqual(geo_common.compact_date("not a date"), "")

    def test_fetch_main_rejects_a_bad_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            genes = os.path.join(tmp, "genes.txt")
            with open(genes, "w", encoding="utf-8") as handle:
                handle.write("AREG\n")
            status = fetcher.main([
                "--genes", genes,
                "--outdir", os.path.join(tmp, "out"),
                "--date-from", "2026-13-99",
                "--offline",
            ])
            self.assertEqual(status, 2)
            self.assertFalse(os.path.exists(os.path.join(tmp, "out",
                                                         "geo_series_evidence.csv")))


class DateBoundTest(unittest.TestCase):
    def test_no_bounds_keeps_everything(self):
        self.assertTrue(fetcher.date_within("20200101", "", ""))
        self.assertTrue(fetcher.date_within("", "", ""))

    def test_bounds_are_inclusive(self):
        self.assertTrue(fetcher.date_within("20200101", "20200101", "20201231"))
        self.assertTrue(fetcher.date_within("20201231", "20200101", "20201231"))
        self.assertFalse(fetcher.date_within("20191231", "20200101", "20201231"))
        self.assertFalse(fetcher.date_within("20210101", "20200101", "20201231"))

    def test_undated_record_is_excluded_when_a_bound_is_set(self):
        self.assertFalse(fetcher.date_within("", "20200101", ""))
        self.assertFalse(fetcher.date_within("", "", "20201231"))

    def test_rows_are_split(self):
        rows = [{"release_date": "20190101"}, {"release_date": "20200101"},
                {"release_date": ""}]
        kept, outside = fetcher.apply_date_bounds(rows, "20200101", "20201231")
        self.assertEqual(len(kept), 1)
        self.assertEqual(outside, 2)


class SharedColumnTest(unittest.TestCase):
    """The platform column must be spelled one way across both pipelines."""

    def test_shared_formatter_expands_every_token(self):
        self.assertEqual(geo_common.format_platforms("GPL24247;35012"),
                         "GPL24247;GPL35012")
        self.assertEqual(geo_common.format_platforms("24247, 35012"),
                         "GPL24247;GPL35012")
        self.assertEqual(geo_common.format_platforms("GPL570"), "GPL570")
        self.assertEqual(geo_common.format_platforms(""), "")

    def test_fetch_and_normalise_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "in.csv")
            with open(source, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["choose", "GSE", "Platforms", "Organism",
                                        "Samples", "Status", "Experiment_type"])
                writer.writeheader()
                writer.writerow({"choose": "IL6", "GSE": "GSE1",
                                 "Platforms": "GPL24247;35012",
                                 "Organism": "Homo sapiens", "Samples": "4",
                                 "Status": "20200102",
                                 "Experiment_type": "Expression profiling"})
            outdir = os.path.join(tmp, "out")
            normalize = importlib.import_module("normalize_sasp_table")
            normalize.main(["--input", source, "--outdir", outdir])
            with open(os.path.join(outdir, "sasp_gene_geo_evidence.csv"),
                      encoding="utf-8") as handle:
                row = list(csv.DictReader(handle))[0]
            self.assertEqual(row["platform"],
                             fetcher.format_platforms("GPL24247;35012"))
            self.assertEqual(row["platform"], "GPL24247;GPL35012")


class CacheKeyTest(unittest.TestCase):
    def test_long_urls_stay_distinct_after_truncation(self):
        base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE1000nnn/"
        first = base + "GSE1000001/suppl/"
        second = base + "GSE1000002/suppl/"
        self.assertNotEqual(geo_common.cache_file_name(first, ".html"),
                            geo_common.cache_file_name(second, ".html"))

    def test_shipped_listing_fixtures_are_resolvable(self):
        listing = os.path.join(HERE, "..", "examples", "fixtures",
                               "download_cache", "listing")
        names = os.listdir(listing)
        self.assertTrue(names)
        for gse in ("GSE334314", "GSE305039", "GSE205264"):
            expected = geo_common.cache_file_name(
                downloader.series_dir_url(gse), ".html")
            self.assertIn(expected, names, gse)


class SupplementaryLinkTest(unittest.TestCase):
    def test_plain_names_are_kept(self):
        self.assertEqual(downloader.safe_relative_name("GSE1_counts.txt.gz"),
                         "GSE1_counts.txt.gz")
        self.assertEqual(downloader.safe_relative_name("GSE1%5Fcounts.txt"),
                         "GSE1_counts.txt")

    def test_traversal_and_absolute_links_are_rejected(self):
        for href in ("../evil.txt", "%2e%2e%2fevil.txt", "%2E%2E/evil",
                     "%2Fetc%2Fpasswd", "/etc/passwd", "sub/dir/file.txt",
                     "file%2Fname.txt", "..", "."):
            self.assertIsNone(downloader.safe_relative_name(href), href)

    def test_within_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            inside = os.path.join(tmp, "a", "b.txt")
            outside = os.path.join(os.path.dirname(tmp), "b.txt")
            self.assertTrue(downloader.within_root(inside, tmp))
            self.assertFalse(downloader.within_root(outside, tmp))

    def test_traversal_in_a_cached_listing_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            outdir = os.path.join(tmp, "out")
            cache = os.path.join(tmp, "cache", "listing")
            os.makedirs(cache)
            url = downloader.series_dir_url("GSE1")
            listing = (
                "<html><body>"
                "<a href=\"%2e%2e%2fescape.txt\">x</a>"
                "<a href=\"ok.txt\">y</a>"
                "</body></html>"
            )
            with open(os.path.join(cache, geo_common.cache_file_name(url, ".html")),
                      "w", encoding="utf-8") as handle:
                handle.write(listing)

            evidence = os.path.join(tmp, "evidence.csv")
            with open(evidence, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["gene_symbol",
                                                            "query_term", "gse"])
                writer.writeheader()
                writer.writerow({"gene_symbol": "IL6", "query_term": "IL6",
                                 "gse": "GSE1"})

            status = downloader.main([
                "--evidence", evidence,
                "--outdir", outdir,
                "--cache-dir", os.path.join(tmp, "cache"),
                "--dry-run", "--offline",
            ])
            self.assertEqual(status, 0)
            with open(os.path.join(outdir, "download_manifest.csv"),
                      encoding="utf-8") as handle:
                items = list(csv.DictReader(handle))
            statuses = sorted(item["status"] for item in items)
            self.assertIn("unsafe_name", statuses)
            self.assertIn("planned", statuses)
            self.assertFalse(os.path.exists(os.path.join(tmp, "escape.txt")))
            self.assertFalse(os.path.exists(os.path.join(outdir, "escape.txt")))


class DownloadLimitTest(unittest.TestCase):
    def _evidence(self, path, count):
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["gene_symbol",
                                                        "query_term", "gse"])
            writer.writeheader()
            for index in range(count):
                writer.writerow({"gene_symbol": "IL6", "query_term": "IL6",
                                 "gse": "GSE90%02d" % index})

    def _cache(self, cache_dir):
        listing_dir = os.path.join(cache_dir, "listing")
        os.makedirs(listing_dir, exist_ok=True)
        body = "".join("<a href=\"file%d.txt\">f</a>" % index for index in range(6))
        for index in range(3):
            url = downloader.series_dir_url("GSE90%02d" % index)
            with open(os.path.join(listing_dir, geo_common.cache_file_name(url, ".html")),
                      "w", encoding="utf-8") as handle:
                handle.write("<html><body>%s</body></html>" % body)

    def test_dry_run_honours_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            outdir = os.path.join(tmp, "out")
            cache = os.path.join(tmp, "cache")
            self._cache(cache)
            evidence = os.path.join(tmp, "evidence.csv")
            self._evidence(evidence, 3)

            status = downloader.main([
                "--evidence", evidence,
                "--outdir", outdir,
                "--cache-dir", cache,
                "--dry-run", "--offline", "--limit", "4",
            ])
            self.assertEqual(status, 0)
            with open(os.path.join(outdir, "download_manifest.csv"),
                      encoding="utf-8") as handle:
                items = list(csv.DictReader(handle))
            planned = [item for item in items if item["status"] == "planned"]
            self.assertEqual(len(planned), 4)

            import json
            with open(os.path.join(outdir, "download_metadata.json"),
                      encoding="utf-8") as handle:
                metadata = json.load(handle)
            self.assertEqual(metadata["counts"]["processed"], 4)
            self.assertTrue(metadata["limit_reached"])
            for item in planned:
                self.assertFalse(os.path.isabs(item["local_path"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
