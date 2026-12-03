# figure

Four plotting scripts, one per figure family. Each is self-contained: paths are
arguments, no machine-specific defaults, no hard-coded cohort names. Every script
documents its inputs, outputs, options and source in its own header — run any of
them with `--help`.

| script | figure | example |
|---|---|---|
| `fig4G_shap_dot_bar.py` | Fig 4G — SHAP beeswarm + mean-SHAP bars | `examples/*_shap_{dot,bar}.svg` |
| `cytokine_correlation_violin.R` | cytokine-correlation violins | `examples/<dataset>/<dataset>_corr_violin.pdf` |
| `umap_shap_gene_expression.R` | UMAP + SHAP-gene expression | `examples/<dataset>/<dataset>_umap_*.pdf` |
| `umap_sasp_cell_highlight.R` | UMAP with SASP cells highlighted | `examples/<dataset>/<dataset>_umap_sasp.pdf` |

`INPUTS.md` records the input layouts and output tree. The `high_set` and
`low_set` interaction tables are upstream inputs to the Fig 4G plotting script;
their producer is not included in this figure module.

## Install and run

```bash
pip install pandas numpy scikit-learn shap matplotlib
```

```r
install.packages(c("ggplot2", "reshape2", "Seurat"))
```

```bash
python fig4G_shap_dot_bar.py --data-info-dir <dir> --out-dir <out> --model LR
Rscript cytokine_correlation_violin.R --data-info-dir <dir> --senescence-root <dir> --out-dir <out>
Rscript umap_shap_gene_expression.R --data-info-dir <dir> --gene-table <csv> --out-dir <out>
Rscript umap_sasp_cell_highlight.R --data-info-dir <dir> --out-dir <out> --group-by <col> --highlight <level>
```

## Read before using

- **No statistical testing here.** SHAP magnitudes, Pearson `r` computed
  upstream, and cell embeddings only. The `_p` columns are read and discarded, so
  no panel carries a p-value, CI, or multiple-testing correction.
- **The two UMAP scripts read different objects.** `umap_shap_gene_expression.R`
  rebuilds the object from raw counts and recomputes PCA/UMAP;
  `umap_sasp_cell_highlight.R` uses the stored UMAP.
- `umap_sasp_cell_highlight.R --self-test` checks the level-to-colour mapping
  without needing any data.

Scripts are standalone extractions of blocks inside an analysis workspace script;
that workspace is separate from this repository and is not modified.

MIT, matching the parent repository.
