# figure

Four plotting scripts, one per figure family. Each is self-contained: paths are
arguments, with no machine-specific defaults and no hard-coded cohort names.
Every script documents its inputs, outputs, options and source in its own header
— run any of them with `--help`.

| script | figure | example |
|---|---|---|
| `plot_shap_dot_bar.py` | Fig 4G — SHAP beeswarm + mean-SHAP bars | `examples/*_shap_{dot,bar}.svg` |
| `plot_cytokine_correlation_violin.R` | cytokine-correlation violins | `examples/<dataset>/<dataset>_corr_violin.pdf` |
| `plot_shap_gene_umap.R` | UMAP + SHAP-gene expression | `examples/<dataset>/<dataset>_umap_*.pdf` |
| `plot_sasp_cell_umap.R` | UMAP with SASP cells highlighted | `examples/<dataset>/<dataset>_umap_sasp.pdf` |

`INPUTS.md` records the input layouts and output tree. The `high_set` and
`low_set` interaction tables used by the Fig 4G script are written by STEP 3
`04_build_resilience_gene_sets.py`.

## Install and run

```bash
pip install pandas numpy scikit-learn shap matplotlib
```

```r
install.packages(c("ggplot2", "reshape2", "Seurat"))
```

```bash
python plot_shap_dot_bar.py --data-info-dir <dir> --out-dir <out> --model LR
Rscript plot_cytokine_correlation_violin.R --data-info-dir <dir> --senescence-root <dir> --out-dir <out>
Rscript plot_shap_gene_umap.R --data-info-dir <dir> --gene-table <csv> --out-dir <out>
Rscript plot_sasp_cell_umap.R --data-info-dir <dir> --out-dir <out> --group-by <col> --highlight <level>
```

## Panels and their inputs

- Panels encode effect size: SHAP magnitudes, Pearson `r` computed upstream, and
  cell embeddings. Upstream `_p` columns are read and dropped, so the panels show
  effect size while the statistics stay in the STEP 3 tables.
- `plot_shap_gene_umap.R` rebuilds the object from raw counts and recomputes
  PCA/UMAP; `plot_sasp_cell_umap.R` uses the stored UMAP embedding.
- `plot_sasp_cell_umap.R --self-test` checks the level-to-colour mapping without
  needing any data.

MIT, matching the parent repository.
