# Bulk ssGSEA and immune deconvolution

Standalone bulk-analysis workflow. Supply high- and low-response interaction tables, bulk expression, and either existing TIMER/CIBERSORT fractions or options to run a deconvolution tool. The input tables may come from upstream analyses; this module runs independently and does not call or modify them.

```bash
bash run_bulk_analysis.sh \
  --high high_set.csv --low low_set.csv --expr expression.rds \
  --fractions cibersort_results.txt --fraction-format cibersort-results \
  --fraction-method CIBERSORT --out results
```

To calculate fractions instead, replace `--fractions` options with `--run-tool timer --indication <label>` or `--run-tool cibersort --cibersort-source <licensed-source> --signature <matrix>`. Use `--absolute` for absolute CIBERSORT. TIMER expects log2 expression; CIBERSORT expects linear expression unless `--linearize` is explicitly used.

The high/low tables need `gene` and `corr` columns. The workflow builds Compliance from high-set genes with negative `corr` and Resilience from low-set genes with positive `corr`, each using `|corr| >= 0.3` by default. Delimited expression matrices have genes in rows, samples in columns, and gene IDs in the first column. Fraction inputs support `wide`, `long`, and official `cibersort-results` formats. The shared fraction output is `sample_id,method,cell_type,fraction`.

Run the bundled example with `bash examples/run_bulk_demo.sh`. It exercises the import and plotting path with the example tables in `examples/`.

Dependencies: R, GSVA, and ggplot2. Running TIMER or CIBERSORT additionally uses [immunedeconv](https://github.com/omnideconv/immunedeconv); CIBERSORT runs use the licensed CIBERSORT source and signature matrix obtained from the CIBERSORT authors. ssGSEA is provided by [GSVA](https://github.com/rcastelo/GSVA). See the project-wide [REQUIREMENTS.md](../../REQUIREMENTS.md).
