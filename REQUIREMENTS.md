# RESTage runtime and dependency inventory

The pipeline mixes R and Python, so it ships as two conda environments plus the
pinned requirement files. Versions below are the ones the study runs used and
the ones the environment files install; use
`envs/python-environment.yaml` and `envs/r-environment.yaml` for a reproducible
setup.

## Environments

| Environment | File | Contents |
|---|---|---|
| `restage-python` | `envs/python-environment.yaml` | Python 3.10.14, GSL (for the ridge extension), `requirements-step1.txt`, `requirements-step2.txt` |
| `restage-r` | `envs/r-environment.yaml` | R 4.1.2, Seurat 4.4.0, SAVER 1.1.2, limma 3.50.3, edgeR 3.36.0, tidyverse stack |
| Bioconductor extras | `envs/install_r_packages.R` | AUCell, escape, GSEABase, MAST, dittoSeq, clusterProfiler, org.Hs.eg.db, enrichplot, ggpubr, gprofiler2, GOplot, cowplot, SeuratDisk, sceasy |

```bash
conda env create -f envs/python-environment.yaml && conda activate restage-python
conda env create -f envs/r-environment.yaml     && conda activate restage-r
Rscript envs/install_r_packages.R
```

`run_step1.py`/`run_step2.py`/`run_step3.py` pick the interpreters from
`runtime.python` and `runtime.rscript` in `config.yaml`, so the two environments
can stay separate.

## Per-stage direct dependencies

| Stage | Runtime | Direct packages and assets |
|---|---|---|
| STEP 1 · Preprocessing | R | `Seurat`, `SAVER`, `stringr`, `Matrix`, `dplyr`, `readxl`, `GSEABase`, `escape`, `AUCell`, `tidyverse`, `dittoSeq`, `gridExtra`, `patchwork`, `MAST`, `openxlsx`, `reshape2`, `ggpubr`, `gprofiler2`, `clusterProfiler`, `org.Hs.eg.db`, `enrichplot`, `ggplot2`, `stringi`, `GOplot`, `cowplot` |
| STEP 1 · Interaction/activity | Python | `pandas`, `numpy`, `scipy`, `anndata`, `h5py`, `statsmodels`, `ridge_significance` (GSL-backed C extension) |
| STEP 2 · Preparation | R | `Seurat`, `SeuratDisk`, `sceasy`, `loomR`, `org.Hs.eg.db`, `limma`, `edgeR` |
| STEP 2 · Tokenisation/training/attention | Python | `geneformer`, `transformers`, `datasets`, `torch`, `scikit-learn`, `matplotlib`, `pandas`, `numpy`, `tqdm`, `pyarrow` |
| STEP 3 · Attention/SHAP | Python | `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `shap` |
| STEP 4 · Cell fractions | Python | `pandas`, `matplotlib` |

## Pinned versions

| Package | Version | Why it is pinned |
|---|---|---|
| `transformers` | 4.40.0 | 4.41 renamed `TrainingArguments.evaluation_strategy` to `eval_strategy`; the pin fixes the release the checkpoints were trained on |
| `geneformer` | `873a2fd` (jkobject/geneformer) | `geneformer.pretrainer.token_dictionary` supplies the token mapping |
| `CytoSig` | `ce53cc7` | Defines the cytokine centroid layout behind `data_references/sasp_matrix.txt` |
| `ridge_significance` | `5ba19d0` | Compiled extension used by `interaction_math.py` |
| `torch` | 2.2.2+cu121 | Verified CUDA build for the RTX 3090 host |
| `datasets` | 2.18.0 | Verified with transformers 4.40.0 |
| `scikit-learn` | 1.4.2 | Verified with the STEP 2/3 estimators |
| `shap` | 0.46.0 | Verified with the STEP 3 explainers |
| GSL | 2.7 | Header and library for the ridge extension build |

## Optional analysis tools

| Tool | Runtime and packages | Notes |
|---|---|---|
| SASP reference retrieval | Python standard library; `openpyxl` for legacy XLSX input | Live GEO retrieval uses HTTPS; `NCBI_API_KEY` and `NCBI_EMAIL` are optional settings |
| Bulk ssGSEA/TIMER/CIBERSORT | R 4.4.3; `GSVA` for ssGSEA, `ggplot2` for plotting, `immunedeconv` for TIMER/CIBERSORT | CIBERSORT runs need the licensed CIBERSORT source and signature matrix supplied by the user |
| GPTCelltype annotation | R; `Seurat`, `SeuratObject`, `Matrix`, `dplyr`, `curl`, `jsonlite`, `harmony`, `ggplot2`, `ggrepel` | LLM mode reads `OPENAI_API_KEY`; `OPENAI_BASE_URL` selects an OpenAI-compatible endpoint |

## Verified versions from the analysis host

| Component | Versions |
|---|---|
| STEP 4 | Python 3.10.20, pandas 2.3.3, matplotlib 3.10.9 |
| SASP reference tool | Python 3.8.5, 3.8.10, 3.9.13; openpyxl 3.0.5, 3.0.10 |
| Bulk immune profiling | R 4.4.3, GSVA 2.0.0, ggplot2 4.0.3, immunedeconv 2.1.0 |
| STEP 1 R stack | R 4.1.2, Seurat 4.4.0, SAVER 1.1.2, tidyverse 2.0.0, limma 3.50.3, edgeR 3.36.0 |
| STEP 2/3 Python stack | torch 2.2.2+cu121, transformers 4.40.0, datasets 2.18.0, scikit-learn 1.4.2, shap 0.46.0 |

## Credentials and licensed assets

- `NCBI_API_KEY` and `NCBI_EMAIL` are optional for live SASP/GEO retrieval.
- `OPENAI_API_KEY` is required only for GPTCelltype LLM mode; `OPENAI_BASE_URL`
  is an endpoint setting.
- CIBERSORT requires its licensed source and signature matrix, obtained from the
  CIBERSORT authors.
