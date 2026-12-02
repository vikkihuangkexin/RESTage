# Bulk immune profiling

R entry points for ssGSEA scoring, TIMER/CIBERSORT result import or execution,
sample-level correlation, and plotting.

| File | Input → output |
|---|---|
| `01_build_compliance_resilience_gene_sets.R` | Interaction tables → `set_id, gene` |
| `02_calculate_ssgsea_scores.R` | Genes × samples + gene sets → sample-level ssGSEA scores |
| `03_import_timer_cibersort_results.R` | Existing deconvolution table → `sample_id, method, cell_type, fraction` |
| `03b_run_timer_or_cibersort.R` | Expression + `--tool timer` or `--tool cibersort` → long fraction table |
| `04_correlate_scores_with_fractions.R` | Scores + fractions → Spearman rho, p, BH-adjusted p |
| `05_plot_fraction_correlations.R` | Correlations → PDF and PNG plots |

Expression matrices use genes as rows and samples as columns; delimited files
have gene identifiers in the first column. TIMER needs log2-scale expression
and an indication for each sample. CIBERSORT needs linear expression and a
user-provided licensed source/signature. Imported and computed fractions use
the same long schema shown above.

Run the synthetic workflow:

```bash
bash examples/run_bulk_demo.sh
```

For existing or computed deconvolution results:

```bash
Rscript 03_import_timer_cibersort_results.R --in timer.csv --format wide --method TIMER --out fractions.csv
Rscript 03b_run_timer_or_cibersort.R --tool timer --expr expression.tsv --indication <label> --out timer.csv
Rscript 03b_run_timer_or_cibersort.R --tool cibersort --expr expression.tsv --cibersort-source <licensed-source> --signature <signature-matrix> --out cibersort.csv
```

The import formats are `wide`, `long`, and `cibersort-results`. The synthetic
demo tests import and plotting; it does not execute TIMER or CIBERSORT.

ssGSEA uses [GSVA](https://github.com/rcastelo/GSVA). TIMER and CIBERSORT
wrappers use [immunedeconv](https://github.com/omnideconv/immunedeconv); the
CIBERSORT source and signature are licensed separately and are not included.
See the project-wide [REQUIREMENTS.md](../../REQUIREMENTS.md) for dependencies.

The figure is illustrative and uses synthetic correlation values.

![Synthetic ssGSEA and deconvolution correlation plot](examples/example_ssgsea_deconvolution_correlation.png)
