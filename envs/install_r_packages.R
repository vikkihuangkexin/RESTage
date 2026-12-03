#!/usr/bin/env Rscript
# Install the Bioconductor packages used by STEP 1 and STEP 2 at a fixed
# Bioconductor release, so a fresh environment matches the published runs.
#
#   Rscript envs/install_r_packages.R
#
# Bioconductor 3.14 is the release paired with R 4.1.2.

required_r <- "4.1.2"
bioc_release <- "3.14"

if (as.character(getRversion()) != required_r) {
  message(
    "This script targets R ", required_r, " (Bioconductor ", bioc_release,
    "); detected R ", getRversion(), "."
  )
}

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", repos = "https://cloud.r-project.org")
}

options(BiocManager.check_repositories = FALSE)
BiocManager::install(version = bioc_release, ask = FALSE, update = FALSE)

bioconductor_packages <- c(
  "AUCell",          # SASP gene-set scoring driver used by escape
  "escape",          # enrichIt() AUCell wrapper used in 01_identify_sasp_cells.R
  "GSEABase",        # GeneSet / GeneSetCollection containers
  "MAST",            # FindMarkers(test.use = "MAST")
  "dittoSeq",        # expression and UMAP panels
  "clusterProfiler", # GO / KEGG enrichment
  "org.Hs.eg.db",    # human annotation
  "enrichplot",      # enrichment figures
  "limma",           # differential expression in 01_export_seurat_arrow.R
  "edgeR"            # DGEList / voom in 01_export_seurat_arrow.R
)

cran_packages <- c(
  "ggpubr",          # grouped violin panels
  "gprofiler2",      # GO / KEGG / Reactome enrichment
  "GOplot",          # enrichment circle plots
  "cowplot",         # figure composition
  "SeuratDisk",      # h5Seurat / h5ad interop for STEP 2
  "sceasy"           # loom export helper
)

BiocManager::install(bioconductor_packages, ask = FALSE, update = FALSE)
install.packages(cran_packages, repos = "https://cloud.r-project.org")

installed <- installed.packages()[, "Version"]
report <- data.frame(
  package = c(bioconductor_packages, cran_packages),
  stringsAsFactors = FALSE
)
report$version <- ifelse(report$package %in% names(installed),
                         installed[report$package], NA_character_)
print(report, row.names = FALSE)
