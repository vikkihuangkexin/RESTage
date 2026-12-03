# Shared reference assets

This directory contains gene, ligand–receptor, cytokine-target, and pathway
reference tables used by the RESTage preprocessing and training steps. These
are reference inputs, not cohort-level expression or result data.

## Files and code use

| Files | Contents and observed shape | Code use |
|---|---|---|
| `cytokine_list.txt` | One `cytokine` column | STEP 2 `01.seurat2arrow.R` intersects this list with cytokines measured in the STEP 1 activity table before building positive-gene sets. |
| `sasp_matrix.txt` | SASP gene-by-cytokine signature matrix | Reference asset in this directory; STEP 1 `04.activity.py` reads its runtime copy from `<data-root>/senescence/sasp_matrix.txt`. |
| `cytokine/<CYTOKINE>.csv` | 48 one-column tables named `SYMBOL`; each contains target-gene symbols (60–521 rows in the current files) | STEP 2 `01.seurat2arrow.R` reads the table for each selected cytokine, adds the target symbols to the seed-gene set, and maps symbols to Ensembl IDs with `org.Hs.eg.db`. |
| `gene_info_table.csv` | 80,529 rows; index plus `ensembl_id`, `gene_name`, and `gene_type` | STEP 2 `03.training.py` and `04.att_map_saving.py` use the mapping to label token IDs and export gene-level attention results. |
| `human_lr_pair.txt` | 3,399 rows including a header; 10 tab-separated columns. The relevant fields are `ligand_gene_symbol` and `receptor_gene_symbol`. | STEP 1 `02.cell_interaction_2.py` uses the second and third columns as ligand/receptor symbols when calculating per-sample SASP-to-T-cell communication scores. |
| `Tres_T.kegg`, `Tres_NK.kegg`, `Tres_den.kegg`, `Tres_macro.kegg` | Tab-separated gene-set tables; 187 rows each. Rows contain a set name, source URL, and gene symbols. The corresponding activation rows are named `MY_T_CELL_ACTIVATION`, `MY_NK_CELL_ACTIVATION`, `MY_DEN_CELL_ACTIVATION`, and `MY_MACRO_CELL_ACTIVATION`. | STEP 1 `04.activity.py` reads `Tres_<CellType>.kegg` and selects `MY_<CellType>_CELL_ACTIVATION`. The current script uses `CellType = "T"`, matching `MY_T_CELL_ACTIVATION`. |

## Current path wiring

STEP 1 `02.cell_interaction_2.py` and `04.activity.py` accept
`RESTAGE_REFERENCE_ROOT`; set it to the repository's `data_references/`
directory to use `human_lr_pair.txt` and `Tres_<CellType>.kegg`. Their default
reference root remains the configured data root for compatibility. STEP 2
still expects the following references under its legacy `data_demo` layout:

- STEP 2 `01.seurat2arrow.R`: `data_demo/cytokine_list.txt` and
  `data_demo/cytokine/<CYTOKINE>.csv`.
- STEP 2 `03.training.py` and `04.att_map_saving.py`:
  `<data-root>/gene_info_table.csv` (default `<data-root>` is `data_demo`).

The STEP 1 references are configurable without copying them. STEP 2's cytokine
list/target tables still need to follow its legacy layout; the gene mapping is
read from the STEP 2 data root. Do not assume every asset in this directory is
automatically discovered by every stage.

The SASP reference module includes an installer for copying this matrix to the
runtime data root used by STEP 1.

## Interface notes

- `cytokine_list.txt` is comma-delimited and has a header. The target tables
  contain one `SYMBOL` field and a header.
- `gene_info_table.csv` is read with its first column as the index; the
  remaining columns provide the Ensembl ID, gene symbol, and gene type.
- `human_lr_pair.txt` has a header row, but STEP 1 currently reads it with
  `header=None` and selects columns 2 and 3 by position. The header is thus
  treated as a nonmatching pair row. If the reader is changed to use the named
  columns, update its input parser and validation together.
- The pathway files are GMT-like: field 1 is the set name, field 2 is the
  source URL, and remaining fields are gene symbols. Empty trailing fields are
  present in some rows and should be ignored when parsing.
- `04.activity.py` currently selects the T activation row. If its cell-type
  support is expanded, preserve the case and exact activation-row naming used
  in the reference files; the lineage-specific variants differ in capitalization.

## Provenance and updates

These files are bundled references in the repository. Their source/version
provenance is not recorded in the current tables. Add source URLs, retrieval
dates, and version/hash metadata when the reference assets are regenerated;
do not infer provenance from filenames alone.
