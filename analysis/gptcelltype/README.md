# GPTCelltype immune subgroup annotation

This module annotates immune-cell subgroups in Seurat objects. It supports
lineage-specific clustering, GPTCelltype annotation, annotation review and UMAP
plots.

## Entry points

| Script | Purpose |
|---|---|
| `organs/pan_cancer_immune.R` | Annotate a configured profile by immune lineage and write a per-cell result |
| `run_screen.R` | Score existing annotations and create a migration or annotation plan |
| `run_annotate_subsets.R` | Annotate cells selected by an annotation plan |
| `run_annotate.R` | Run the general organ-manifest workflow |
| `plot_umap_subtypes.R` | Plot subgroup labels on a Seurat object with an existing UMAP |

## Inputs and configuration

The annotation entry points read Seurat RDS files with RNA count data. The
profile-specific input paths and metadata columns are defined in
`organs/pan_cancer_immune.R`; the general workflow uses the organ manifest and
metadata cache configured for the project.

Copy the templates and set the input paths for the local data:

```bash
cp config/api.env.example config/api.env
cp config/organs.csv.example config/organs.csv
```

`config/api.env` supplies the OpenAI-compatible endpoint and model settings.
Keep the completed file private; it is ignored by Git. `config/organs.csv`
maps organ identifiers to tissue names and annotation-cache tags. For datasets
whose barcodes repeat across samples, `config/sample_map.csv` maps source
prefixes to sample IDs.

| Environment variable | Default | Purpose |
|---|---|---|
| `GPTCELLTYPE_DATA_ROOT` | `<module>/data` | Root directory for source Seurat objects |
| `GPTCELLTYPE_OUT_ROOT` | `<module>/results/organs` | Profile annotation output directory |
| `GPTCELLTYPE_UMAP_OUT` | `<module>/results/umap` | UMAP plot output directory |
| `GPTCELLTYPE_ORGANS_CSV` | `<module>/config/organs.csv` | Organ and tissue manifest |
| `GPTCELLTYPE_DATA_INFO` | `<GPTCELLTYPE_DATA_ROOT>/data_info` | Metadata directory for the general runner |
| `GPTCELLTYPE_SAMPLE_MAP` | `<module>/config/sample_map.csv` | Optional barcode-to-sample mapping |

API settings can also be supplied as environment variables, including
`OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `GPTCelltype_MODEL`. Set the model name
explicitly for LLM runs; the code does not assume a deployment-specific default.

## Run

```bash
# Inspect inputs and write prompts without calling the API.
Rscript organs/pan_cancer_immune.R <profile> --dry-run

# Run annotation for the selected profile.
Rscript organs/pan_cancer_immune.R <profile>

# General manifest-based workflow.
Rscript run_screen.R --organ <organ>
Rscript run_annotate_subsets.R --organ <organ> --dry-run
```

Install the R packages listed in the project-wide
[requirements inventory](../../REQUIREMENTS.md). The workflow uses Seurat,
SeuratObject, Matrix, dplyr, curl and jsonlite. Harmony and the plotting packages
ggplot2 and ggrepel are required by the corresponding optional paths.

## Output for subgroup abundance

`organs/pan_cancer_immune.R` writes
`<GPTCELLTYPE_OUT_ROOT>/<organ>/<organ>_immune_subset_final.csv`. Its per-cell
table includes `cell`, `lineage_block`, and `immune_subset`. These fields are the
GPTCelltype input to STEP4 subgroup abundance; the STEP4 preparation script joins
the cell IDs to the matching Seurat RDS to add sample metadata. That Seurat
metadata must contain `sample` or `orig.ident`, unless STEP4 is given an explicit
sample-column name.
