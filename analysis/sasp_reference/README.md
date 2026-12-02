# SASP reference retrieval

Rebuilds the public GEO metadata tables used to prepare the SASP gene reference
for STEP 1. The crawler is optional; it does not run automatically.

| File | Input → output |
|---|---|
| `fetch_geo_series.py` | Query-term table → GEO evidence and unique-series tables |
| `normalize_sasp_table.py` | Crawler or legacy CSV/XLSX table → normalized gene list and gene–series evidence |
| `download_geo_supplementary.py` | Evidence table → download manifest and optional public files |
| `geo_common.py`, `geo_html.py` | Required shared helpers; not entry points |

Input query tables use one query term per row. The normalized output includes a
gene list, source evidence, unresolved terms, and run metadata. Use
`--emit-restage-gene-list` to write the gene-list format consumed by STEP 1.

Run the offline example:

```bash
bash examples/run_sasp_reference_demo.sh
```

The example inputs and representative tables are in `examples/`. Live GEO
retrieval uses HTTPS; `--offline` uses cached responses. The HTML mode reads
saved pages only. `NCBI_API_KEY` and `NCBI_EMAIL` are optional. XLSX input
requires `openpyxl`; see the project-wide
[REQUIREMENTS.md](../../REQUIREMENTS.md) for dependency details.

```bash
python3 fetch_geo_series.py --genes examples/example_gene_queries.tsv \
  --gene-column query_term --outdir results/geo --max-per-gene 50
python3 normalize_sasp_table.py --input results/geo/geo_series_evidence.csv \
  --aliases examples/example_gene_aliases.tsv --outdir results/reference \
  --emit-restage-gene-list results/reference/cytokine_list.txt
```
