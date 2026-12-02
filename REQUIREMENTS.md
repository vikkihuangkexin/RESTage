# RESTage project requirements

This file is the project-wide runtime and dependency inventory for the active
workflow and optional analysis tools. The project mixes R and Python and has
mode-specific external assets, so this document is not a single-environment lock
file. Install only the requirements for the stages and options being run.

Package versions below are marked **validated** only when a delivery report
records an executed test or demo. Minimum supported versions are **unknown**
unless explicitly established. No complete end-to-end environment has been
validated across all stages.

## Core workflow

| Stage | Runtime | Required direct packages / assets |
|---|---|---|
| STEP 1 · Preprocessing | R | `Seurat`, `SAVER`, `stringr`, `Matrix`, `dplyr`, `readxl`, `GSEABase`, `escape`, `AUCell`, `tidyverse`, `dittoSeq`, `gridExtra`, `patchwork`, `MAST`, `openxlsx`, `reshape2`, `ggpubr`, `gprofiler2`, `clusterProfiler`, `org.Hs.eg.db`, `enrichplot`, `ggplot2`, `stringi`, `GOplot`, `cowplot` |
| STEP 1 · Interaction/activity | Python | `pandas`, `numpy`, `scipy`, `anndata`, `statsmodels`, `CytoSig`, and the `ridge_significance` extension imported by `fun_def.py` |
| STEP 2 · Preparation | R | `Seurat`, `SeuratDisk`, `sceasy`, `loomR`, `org.Hs.eg.db`, `limma`, `edgeR` |
| STEP 2 · Tokenization/training/attention | Python | `geneformer`, `transformers`, `datasets`, `torch`, `scikit-learn`, `matplotlib`, `pandas`, `numpy`, `tqdm` |
| STEP 3 · Attention/SHAP | Python | `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `shap` |
| STEP 4 · Cell fractions | Python | `pandas`, `matplotlib` |

STEP 2 requires a compatible pretrained Geneformer backbone and token
dictionary; those model assets are not bundled. GPU-enabled PyTorch is needed
for GPU training; the scripts do not prescribe a specific GPU or CUDA version.
The STEP 1 interaction code's `DataFrame.groupby(..., axis=1)` call was checked
with pandas 1.4.4; compatibility with other pandas releases is not established.

## Optional analysis tools

| Tool | Runtime and required packages | Mode-dependent requirements |
|---|---|---|
| SASP reference retrieval | Python standard library; validated on Python 3.8.5, 3.8.10, and 3.9.13 | `openpyxl` only for legacy XLSX input (3.0.5 and 3.0.10 tested). Live GEO retrieval/download uses HTTPS. Optional environment variables: `NCBI_API_KEY`, `NCBI_EMAIL`. |
| Bulk ssGSEA/TIMER/CIBERSORT | R 4.4.3 tested; `GSVA` for ssGSEA; `ggplot2` for plotting; `immunedeconv` for TIMER/CIBERSORT execution | Tested: GSVA 2.0.0, ggplot2 4.0.3, immunedeconv 2.1.0. CIBERSORT execution needs a separately licensed CIBERSORT source and signature matrix supplied by the user; neither is included. |
| GPTCelltype annotation | R; `jsonlite` required | `yaml` for YAML config; `Seurat` for RDS input and marker-rule mode; LLM mode needs one HTTP transport: R `curl`, R `httr`, or the `curl` executable. R 4.1.2 and 4.4.2 were tested. |

GPTCelltype's tested transport versions were R `curl` 5.2.1 / 7.1.0 and
`httr` 1.4.7 / 1.4.8; the command-line `curl` version was not captured. Manual,
marker-rule, and dry-run modes do not contact a remote model. LLM mode reads
`OPENAI_API_KEY` from the environment. `OPENAI_BASE_URL` optionally selects
another OpenAI-compatible endpoint. A live provider was not tested.

## Observed versions and validation limits

| Component | Versions observed in tests/demos | Limit |
|---|---|---|
| STEP 1–3 core dependencies | No complete dependency environment recorded | Package versions/minimums are unknown except the pandas 1.4.4 compatibility check above. |
| STEP 4 | Python 3.10.20, pandas 2.3.3, matplotlib 3.10.9 | Minimum versions unknown; Python 3.8 was not validated. |
| SASP reference tool | Python 3.8.5, 3.8.10, 3.9.13; openpyxl 3.0.5 and 3.0.10 | Minimum Python version and Windows/macOS behavior unknown. Automated tests do not exercise live NCBI calls. |
| Bulk immune profiling | R 4.4.3, GSVA 2.0.0, ggplot2 4.0.3, immunedeconv 2.1.0 | Minimum versions unknown. TIMER and CIBERSORT execution were not tested; only import-only/synthetic paths were validated. |
| GPTCelltype | R 4.1.2 and 4.4.2; jsonlite 1.8.8 / 2.0.0; yaml 2.3.8 / 2.3.12; Seurat 5.1.0 / 5.5.0 | Minimum R version unknown. The LLM path was tested against a local mock endpoint, not a live provider. |

The optional tool tests and demos do not establish biological validity on a real
cohort. External data, pretrained models, service behavior, and licensed
third-party files must be validated in the environment where they are used.

## Credentials and licensed assets

- `NCBI_API_KEY` is optional for live SASP/GEO retrieval; `NCBI_EMAIL` is
  optional. Neither is needed for offline/cache-only operation.
- `OPENAI_API_KEY` is required only for GPTCelltype LLM mode. `OPENAI_BASE_URL`
  is an optional endpoint setting, not a credential.
- CIBERSORT requires a licensed source and signature matrix supplied outside
  this repository. Do not commit either file.
- No credentials are stored in the project. Tool scripts are configured to
  read credentials from environment variables.

## Installing and selecting dependencies

Use the command examples in each stage/tool README and install only the
corresponding mode's packages. The R and Python requirements are listed here in
one place; there is no project-wide `requirements.txt` because it cannot encode
R packages, CUDA-specific PyTorch builds, model files, credentials, or the
separately licensed CIBERSORT assets without implying an invalid universal
environment.
