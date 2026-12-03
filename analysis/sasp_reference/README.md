# SASP reference retrieval

Rebuilds the public GEO metadata tables used to prepare the SASP gene reference
for STEP 1. The crawler is optional; it does not run automatically.

| File | Input → output |
|---|---|
| `fetch_geo_series.py` | Query-term table → GEO evidence and unique-series tables |
| `normalize_sasp_table.py` | Crawler or legacy CSV/XLSX table → normalized gene list and gene–series evidence |
| `download_geo_supplementary.py` | Evidence table → download manifest and optional public files |
| `geo_common.py`, `geo_html.py` | Required shared helpers; not entry points |
| `scripts/build_sasp_matrix.py` | Merged log-ratio table → STEP 1 gene × cytokine signature matrix |
| `scripts/verify_reference_inputs.py` | Check reference inputs against STEP 1/2 file contracts |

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

## STEP 1 signature matrix

`reference_assets/sasp_matrix.txt` is the bundled reference matrix used by the
STEP 1 activity calculation. Rebuild it from a merged source table with:

```bash
python3 scripts/build_sasp_matrix.py \
  --merged <merged-log-ratio-table> \
  --out results/sasp_matrix.txt \
  --compare-to reference_assets/sasp_matrix.txt \
  --add-column PTGS2
```

`PTGS2` is included in the bundled reference matrix but absent from the merged
source table, so this option preserves its empty column during rebuild.

STEP 1 reads `sasp_matrix.txt` from
`<RESTAGE_DATA_ROOT>/senescence/sasp_matrix.txt` (default:
`<repo>/data_demo/senescence/sasp_matrix.txt`). The bundled installer can place
the asset in both `data_references/` and an explicitly supplied data root. Pass
the actual runtime data root when using a non-default `RESTAGE_DATA_ROOT`; no
dataset-specific path is assumed here:

```bash
bash reference_assets/install_reference_assets.sh \
  --repo <RESTage-checkout> --data-root <RESTAGE_DATA_ROOT>
```

The installer leaves existing files untouched unless `--force` is supplied.
