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
