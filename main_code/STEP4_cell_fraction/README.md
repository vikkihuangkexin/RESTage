# STEP 4 · Single-cell fractions and subgroup abundance

Calculates sample-level T-cell fraction, marker-positive fraction, and immune
subgroup abundance from annotated cell metadata. The bridge script also joins
GPTCelltype immune-subset labels to the matching Seurat metadata.

| Item | Value |
|---|---|
| Input | One row per cell with `sample`, `cell_type`, `lineage` |
| Optional columns | `patient`, `is_immune`, `is_t`, numeric marker columns |
| Main outputs | `t_fraction.csv`, `marker_fraction.csv`, `subset_abundance.csv`, `fraction_abundance.csv` |

`--denominator` selects `immune`, `all`, or `lineage`; the T fraction uses
`immune` or `all`. A missing sample/subset combination is recorded as zero. The
plot script draws one point per sample with an optional descriptive trend line.

| Script | Role |
|---|---|
| [`single_cell_fraction_abundance.py`](./single_cell_fraction_abundance.py) | Fractions and abundance tables |
| [`plot_single_cell_fraction_abundance.py`](./plot_single_cell_fraction_abundance.py) | Per-sample scatter with trend line |
| [`prepare_gptcelltype_subgroup_input.R`](./prepare_gptcelltype_subgroup_input.R) | Join GPTCelltype labels to Seurat sample metadata |
| [`run_gptcelltype_subgroup_abundance.sh`](./run_gptcelltype_subgroup_abundance.sh) | End-to-end bridge plus abundance run |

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

The GPTCelltype route reads the two paths in
[`examples/gptcelltype_subgroup_paths.example.env`](examples/gptcelltype_subgroup_paths.example.env),
writes `gptcelltype_step4_cells.csv` and `subset_abundance.csv`, and does not
compute the T fraction or the marker-positive fraction:

```bash
source examples/gptcelltype_subgroup_paths.example.env
bash run_gptcelltype_subgroup_abundance.sh \
  --annotations "$GPTCELLTYPE_ANNOTATIONS" --seurat-rds "$GPTCELLTYPE_SEURAT_RDS" \
  --outdir results/gptcelltype_subgroup_abundance
```

![Synthetic example fraction-abundance plot](examples/example_fraction_abundance.png)

See the top-level [REQUIREMENTS.md](../../REQUIREMENTS.md) for the Python runtime
and packages.
