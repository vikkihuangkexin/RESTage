# 00_impute_counts.R - quality control and SAVER imputation
#
# Input
#   <data-root>/data_impute/<organ>_ori.rds
#     Raw Seurat object with nFeature_RNA, nCount_RNA and orig.ident. An `age`
#     column is read later by 01_identify_sasp_cells.R.
#
# Processing
#   1. percent.mt from the ^MT- genes; UMI/gene/mitochondrial distributions as
#      violin plots, feature scatters, and a per-sample quantile table.
#   2. Cell filter: nFeature_RNA > 200, 1000 < nCount_RNA < 20000,
#      percent.mt < 10. The bounds are overridable through RESTAGE_QC_MIN_GENES,
#      RESTAGE_QC_MIN_COUNTS, RESTAGE_QC_MAX_COUNTS and RESTAGE_QC_MAX_MT.
#   3. SAVER::saver(ncores = RESTAGE_SAVER_NCORES, size.factor = 1). A chunked
#      variant for large matrices is kept commented below the call.
#
# Output
#   <data-root>/data_impute/impute.txt            imputed matrix (gene x cell)
#   <data-root>/data_impute/seurat.impute.rds     imputed Seurat object
#   <data-root>/seurat_QC.rds                     QC-filtered object
#   <data-root>/QC/*                              QC tables and figures
rm(list = ls())
library(Seurat)
library(SAVER)
library(stringr)
library(Matrix)
library(dplyr)

# Resolve paths from this script so execution does not depend on the caller's
# current working directory.
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
if (!length(script_arg)) {
  stop("Run this script with Rscript so its repository-relative paths can be resolved.")
}
script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg[[1]])))
repo_root <- normalizePath(file.path(script_dir, "../.."))
data_root <- Sys.getenv("RESTAGE_DATA_ROOT", unset = file.path(repo_root, "data_demo"))
if (!nzchar(data_root)) {
  data_root <- file.path(repo_root, "data_demo")
}
if (!grepl("^(/|[A-Za-z]:)", data_root)) {
  data_root <- file.path(repo_root, data_root)
}
data_root <- normalizePath(path.expand(data_root), mustWork = FALSE)
organ <- Sys.getenv("RESTAGE_ORGAN", unset = "")
if (!nzchar(organ)) {
  stop("Set RESTAGE_ORGAN to the input organ/cohort name before running this script.")
}

## Analysis parameters (defaults match the published configuration).
qc_min_genes <- as.integer(Sys.getenv("RESTAGE_QC_MIN_GENES", "200"))
qc_min_counts <- as.integer(Sys.getenv("RESTAGE_QC_MIN_COUNTS", "1000"))
qc_max_counts <- as.integer(Sys.getenv("RESTAGE_QC_MAX_COUNTS", "20000"))
qc_max_mt <- as.numeric(Sys.getenv("RESTAGE_QC_MAX_MT", "10"))
saver_ncores <- as.integer(Sys.getenv("RESTAGE_SAVER_NCORES", "4"))

impute_dir <- file.path(data_root, "data_impute")
dir.create(impute_dir, recursive = TRUE, showWarnings = FALSE)
setwd(data_root)
#####Load data####
processed <- readRDS(file.path("data_impute", paste0(organ, "_ori.rds")))

###Quality Control
dir.create(file.path(data_root, "QC"), recursive = TRUE, showWarnings = FALSE)
processed[["percent.mt"]] <- PercentageFeatureSet(processed,
                                                             pattern = "^MT-")
pdf(paste0("QC/QC-VlnPlot.pdf"),width = 8,height = 4.5)
VlnPlot(processed, features = c("nFeature_RNA", "nCount_RNA", "percent.mt"),
        ncol = 3)
dev.off()

##QC: Statistics of gene count, RNA, and mitochondrial gene distribution
gene.freq <- do.call("cbind", tapply(processed@meta.data$nFeature_RNA,processed@meta.data$orig.ident,quantile,probs=seq(0,1,0.05)))
rna.freq <- do.call("cbind", tapply(processed@meta.data$nCount_RNA,processed@meta.data$orig.ident,quantile,probs=seq(0,1,0.05)))
mt.freq <- do.call("cbind", tapply(processed@meta.data$percent.mt,processed@meta.data$orig.ident,quantile,probs=seq(0,1,0.05)))
freq.combine <- as.data.frame(cbind(gene.freq,rna.freq,mt.freq))
colnames(freq.combine) <- c("Count_Gene","Count_RNA","MT_percent")
if (interactive()) {
  View(freq.combine)
}
write.table(freq.combine,file = paste0("QC/QC-gene_frequency.txt"),quote = F,sep = "\t")
rm(gene.freq,rna.freq,mt.freq)


##QC: Correlation between gene number and distribution of mitochondrial genes and RNA quantity
plot1 <- FeatureScatter(processed, feature1 = "nCount_RNA", feature2 = "percent.mt")
plot2 <- FeatureScatter(processed, feature1 = "nCount_RNA", feature2 = "nFeature_RNA")
pdf(paste0("QC/QC-FeatureScatter.pdf"),width = 8,height = 4.5)
CombinePlots(plots = list(plot1, plot2),legend = "none")
dev.off()
rm(plot1,plot2)

#### QC: Filter Cell ####
cat("Before filter :",nrow(processed@meta.data),"cells\n")
#Filtering cells primarily considers cell quality.
# The proportion of mitochondrial genes should be kept below 10%.
# The number of expressed genes should be at least 200.
# The number of detected RNA molecules should not be less than 1,000 (too few indicates insufficient data from the cell)
# nor greater than 20,000 (too many indicates impure cells).
processed <- subset(processed,
                            subset =
                              nFeature_RNA > qc_min_genes &
                              nCount_RNA > qc_min_counts &
                              nCount_RNA < qc_max_counts &
                              percent.mt < qc_max_mt)
cat("After filter :",nrow(processed@meta.data),"cells\n")
saveRDS(processed,'seurat_QC.rds')

cell_exp = as.matrix(processed@assays$RNA@counts)
####Run Saver####
cell_exp.saver <- saver(cell_exp, ncores = saver_ncores, estimates.only = TRUE, size.factor = 1)
str(cell_exp.saver)
####large database####
# saver1 <- saver(cell_exp, pred.genes = 1:10000, pred.genes.only = TRUE,
#                 do.fast = FALSE,ncores = 4)
# saver2 <- saver(cell_exp, pred.genes = 10001:20000, pred.genes.only = TRUE,
#                 do.fast = FALSE,ncores = 4)
# saver3 <- saver(cell_exp, pred.genes = 20002:30000, pred.genes.only = TRUE,
#                 do.fast = FALSE,ncores = 8)
# saver4 <- saver(cell_exp, pred.genes = 30000:length(rownames(cell_exp)), pred.genes.only = TRUE,
#                 do.fast = FALSE,ncores = 8)
# cell_exp.saver <- combine.saver(list(saver1, saver2, saver3, saver4))
####Save count martix only####
write.table(cell_exp.saver,"data_impute/impute.txt",sep="\t",quote=F)
###Save as seurat object####
seurat.impute <- CreateSeuratObject(cell_exp.saver,meta.data=processed@meta.data)
saveRDS(seurat.impute,"data_impute/seurat.impute.rds")