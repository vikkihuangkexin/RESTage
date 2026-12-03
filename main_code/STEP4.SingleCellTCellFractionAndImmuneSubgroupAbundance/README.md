# STEP 4 · Single-cell fractions and subgroup abundance

Calculates sample-level T-cell fraction, marker-positive fraction, and immune
subset abundance from annotated cell metadata.

The input table has one row per cell and requires `sample`, `cell_type`, and
`lineage`. Optional `patient`, `is_immune`, and `is_t` columns control grouping
and denominators; numeric marker columns enable marker-positive fractions.
`--denominator` selects `immune`, `all`, or `lineage`; T fraction uses `immune`
or `all`.

The scripts write `t_fraction.csv`, `marker_fraction.csv`,
`subset_abundance.csv`, and the joined `fraction_abundance.csv`. A missing
sample/subset combination is recorded as zero. The plot script draws one point
per sample and an optional descriptive trend line.

## GPTCelltype subgroup abundance

The standalone GPTCelltype bridge reads the per-cell
`<GPTCELLTYPE_OUT_ROOT>/<organ>/<organ>_immune_subset_final.csv` annotation and
the matching Seurat RDS used to create it. Dataset-specific paths are
intentionally blank in
[`examples/gptcelltype_subgroup_paths.example.env`](examples/gptcelltype_subgroup_paths.example.env):
the annotation path points to the final per-cell immune-subgroup CSV, and the
RDS path points to the corresponding Seurat object whose metadata has matching
cell IDs and a `sample` or `orig.ident` column.

The bridge maps `immune_subset` to `cell_type`, `lineage_block` to `lineage`,
and sets `is_immune=TRUE` for every annotation row, including
`Immune cell (unspecified)`. It joins `sample` by cell ID from the Seurat
metadata, preferring `sample` and falling back to `orig.ident`; `patient` is
included when present. Since GPTCelltype's final table contains immune cells
only, this route uses the `immune` denominator. Its `T_NK` lineage remains a
combined block for lineage-denominator analyses.

```bash
# Fill the two blank paths in the example env file for this dataset first.
source examples/gptcelltype_subgroup_paths.example.env
bash run_gptcelltype_subgroup_abundance.sh \
  --annotations "$GPTCELLTYPE_ANNOTATIONS" \
  --seurat-rds "$GPTCELLTYPE_SEURAT_RDS" \
  --outdir results/gptcelltype_subgroup_abundance
```

This entry writes `gptcelltype_step4_cells.csv` and `subset_abundance.csv`.
It does not calculate T fraction or marker-positive fraction.

```bash
python3 single_cell_fraction_abundance.py \
  --cells examples/example_annotated_cells.csv --marker MARKER \
  --reference-cell-types "CD8+ T cell" --t-fraction \
  --t-denominator immune --denominator immune --outdir results
python3 plot_single_cell_fraction_abundance.py \
  --table results/fraction_abundance.csv \
  --cell-type "Classical monocyte" --output results/fraction_abundance.png
bash examples/run_fraction_abundance_demo.sh
```

![Synthetic example fraction-abundance plot](examples/example_fraction_abundance.png)

See the project-wide [REQUIREMENTS.md](../../REQUIREMENTS.md) for the Python
runtime and packages.
