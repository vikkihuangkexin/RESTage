#!/usr/bin/env Rscript
# =============================================================================
# umap_shap_gene_expression — UMAP of a rebuilt object plus SHAP-gene expression panels
# =============================================================================
# Source: analysis pipeline `process.R` (UMAP + SHAP-gene FeaturePlot block),
# with paths turned into arguments.
#
# Inputs
#   --data-info-dir <dir>   one <organ>.csv per dataset; needs a `data_path`
#                           column pointing at a directory containing --rds-name
#   --gene-table <csv>      WIDE table with one `<cell>_half` column per cell
#                           type; empty strings mark "no gene for this cell".
#                           Optional: without it only the two DimPlots are drawn.
#   --out-dir <dir>         panel output directory
#
# Outputs (per dataset)
#   <out-dir>/<dataset>/<dataset>_umap_celltype.pdf        DimPlot of `ident`
#   <out-dir>/<dataset>/<dataset>_umap_ageGroup.pdf        DimPlot of `group`
#   <out-dir>/<dataset>/<dataset>_<cell>_umap_shap_gene.pdf
#                                                          FeaturePlot of that
#                                                          cell type's genes
#
# Usage
#   Rscript umap_shap_gene_expression.R \
#       --data-info-dir <metadata-dir> \
#       --gene-table <shap-gene.csv> \
#       --out-dir <output-dir>
#
# Requires: Seurat 5, ggplot2.
#
# NOTE: reads one Seurat object per dataset (0.3-4.9 GB). Runtime is dominated by
# loading the RDS and re-running PCA/UMAP, not by plotting; allow several times
# the file size in RAM.
# =============================================================================

suppressPackageStartupMessages({
  library(Seurat)
  library(ggplot2)
})

# --------------------------------------------------------------------------- #
# argument and path helpers
# --------------------------------------------------------------------------- #
# No path in this file defaults to a machine-specific location: a path is passed
# on the command line, taken from an environment variable, or the run stops with
# a clear message.

#' Read an environment variable, returning `default` when unset.
env_or <- function(name, default = "") {
  v <- Sys.getenv(name, unset = "")
  if (nzchar(v)) v else default
}

#' Stop unless `path` is a non-empty string that exists.
require_path <- function(path, what) {
  if (is.null(path) || !nzchar(path)) {
    stop(sprintf(
      "%s is required. Pass it on the command line, e.g. --%s <path>.",
      what, gsub("_", "-", what)), call. = FALSE)
  }
  if (!file.exists(path)) {
    stop(sprintf("%s not found: %s", what, path), call. = FALSE)
  }
  invisible(path)
}

#' Stop unless `path` is a non-empty string; create it as a directory.
require_outdir <- function(path, what = "out_dir") {
  if (is.null(path) || !nzchar(path)) {
    stop(sprintf("%s is required (an output directory).", what), call. = FALSE)
  }
  dir.create(path, showWarnings = FALSE, recursive = TRUE)
  if (!dir.exists(path)) stop(sprintf("cannot create %s: %s", what, path),
                              call. = FALSE)
  invisible(path)
}

#' Dataset keys in a metadata directory.
#'
#' A key is the basename of a CSV whose header carries every one of
#' `required_columns`, so unrelated CSVs sitting in the same directory are not
#' treated as datasets.
discover_organs <- function(metadata_dir, required_columns = c("data_path")) {
  require_path(metadata_dir, "data_info_dir")
  files <- list.files(metadata_dir, pattern = "\\.csv$", full.names = FALSE)
  keys <- sub("\\.csv$", "", files, ignore.case = TRUE)
  keep <- vapply(keys, function(k) {
    f <- file.path(metadata_dir, paste0(k, ".csv"))
    hdr <- tryCatch(names(read.csv(f, nrows = 1, check.names = FALSE)),
                    error = function(e) character(0))
    all(required_columns %in% hdr)
  }, logical(1))
  sort(keys[keep])
}

#' Print the settings a run used.
report_settings <- function(script, settings) {
  message("== ", script)
  for (k in names(settings)) {
    v <- settings[[k]]
    message(sprintf("   %-14s %s", k,
                    if (is.null(v)) "<null>" else paste(v, collapse = ", ")))
  }
}


# --------------------------------------------------------------------------- #
# arguments
# --------------------------------------------------------------------------- #
#' Print this script's header comment.
#'
#' `--help` documents inputs, outputs and usage from the header, so the file is
#' self-describing and the README only needs to summarise.
print_header <- function() {
  f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(f) != 1 || !file.exists(f)) return(invisible(NULL))
  lines <- readLines(f, warn = FALSE)
  rules <- grep("^# ={10,}$", lines)
  last <- if (length(rules)) max(rules) else min(length(lines), 80)
  cat(paste(sub("^# ?", "", lines[3:(last - 1)]), collapse = "\n"), "\n")
}

parse_args <- function(argv) {
  a <- list(
    data_info_dir = NULL,
    gene_table    = NULL,
    out_dir       = NULL,
    rds_name      = "seurat_cccFullGene_P.rds",
    cell_types    = NULL,      # NULL = derive from the gene table's columns
    organs        = NULL,
    dims          = 20,
    n_neighbors   = 30,
    min_dist      = 0.3,
    nfeatures     = 2000,
    overwrite     = FALSE
  )
  i <- 1
  while (i <= length(argv)) {
    k <- argv[i]
    v <- if (i < length(argv)) argv[i + 1] else NA
    if (k == "--data-info-dir")    { a$data_info_dir <- v; i <- i + 2 }
    else if (k == "--gene-table")  { a$gene_table <- v;     i <- i + 2 }
    else if (k == "--out-dir")     { a$out_dir <- v;        i <- i + 2 }
    else if (k == "--rds-name")    { a$rds_name <- v;       i <- i + 2 }
    else if (k == "--dims")        { a$dims <- as.integer(v);        i <- i + 2 }
    else if (k == "--n-neighbors") { a$n_neighbors <- as.integer(v); i <- i + 2 }
    else if (k == "--min-dist")    { a$min_dist <- as.numeric(v);    i <- i + 2 }
    else if (k == "--nfeatures")   { a$nfeatures <- as.integer(v);   i <- i + 2 }
    else if (k == "--overwrite")   { a$overwrite <- TRUE;            i <- i + 1 }
    else if (k == "--cell-types")  {
      j <- i + 1; v2 <- character(0)
      while (j <= length(argv) && !startsWith(argv[j], "--")) {
        v2 <- c(v2, argv[j]); j <- j + 1
      }
      a$cell_types <- v2; i <- j
    }
    else if (k == "--organs") {
      j <- i + 1; v2 <- character(0)
      while (j <= length(argv) && !startsWith(argv[j], "--")) {
        v2 <- c(v2, argv[j]); j <- j + 1
      }
      a$organs <- v2; i <- j
    }
    else if (k %in% c("-h", "--help")) {
      print_header()
      cat("\nusage: Rscript umap_shap_gene_expression.R --data-info-dir <dir>",
          "[--gene-table <csv>] --out-dir <dir> [--organs <o> ...]\n")
      quit(save = "no", status = 0)
    }
    else stop("unknown argument: ", k, call. = FALSE)
  }

  if (is.null(a$data_info_dir)) a$data_info_dir <- env_or("FIGURE_DATA_INFO_DIR")
  if (is.null(a$gene_table))    a$gene_table    <- env_or("FIGURE_SHAP_GENE_TABLE")
  if (is.null(a$out_dir))       a$out_dir       <- env_or("FIGURE_UMAP_SHAPGEN_OUT")

  require_path(a$data_info_dir, "data_info_dir")
  require_outdir(a$out_dir, "out_dir")
  if (is.null(a$gene_table) || !nzchar(a$gene_table)) {
    a$gene_table <- NULL
  } else {
    require_path(a$gene_table, "gene_table")
  }
  a
}

#' Cell types implied by a wide gene table: every `<cell>_half` column.
cell_types_from_table <- function(genes) {
  cols <- grep("_half$", names(genes), value = TRUE)
  sub("_half$", "", cols)
}

# --------------------------------------------------------------------------- #
# object rebuild
# --------------------------------------------------------------------------- #
#' Rebuild a plotable object from raw counts.
#'
#' A new object is created from @assays$RNA@counts and re-normalised,
#' re-variable-gened and re-UMAP'd. Only orig.ident / ident / group are carried
#' over, so the panels come from a recomputed embedding rather than the stored one.
#'
#' ScaleData(do.scale = FALSE, do.center = FALSE) means PCA runs on unscaled
#' log-normalised data.
rebuild_object <- function(counts, meta, a) {
  seu <- CreateSeuratObject(counts, project = "figure")
  seu$orig.ident <- meta$orig.ident
  seu$ident      <- meta$ident
  seu$group      <- meta$group
  seu[["percent.mt"]] <- PercentageFeatureSet(seu, pattern = "^MT-")

  seu <- NormalizeData(seu, normalization.method = "LogNormalize",
                       scale.factor = 10000, verbose = FALSE)
  seu <- FindVariableFeatures(seu, selection.method = "vst",
                              nfeatures = a$nfeatures, verbose = FALSE)
  seu <- ScaleData(seu, do.scale = FALSE, do.center = FALSE, verbose = FALSE)
  seu <- RunPCA(seu, features = VariableFeatures(seu), verbose = FALSE)
  RunUMAP(seu, dims = 1:a$dims, n.neighbors = a$n_neighbors,
          min.dist = a$min_dist, verbose = FALSE)
}

# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
main <- function() {
  a <- parse_args(commandArgs(trailingOnly = TRUE))

  organs <- a$organs
  if (is.null(organs)) {
    organs <- discover_organs(a$data_info_dir, required_columns = "data_path")
  }

  genes <- NULL
  if (!is.null(a$gene_table)) {
    genes <- read.csv(a$gene_table, check.names = FALSE)
    if (is.null(a$cell_types)) a$cell_types <- cell_types_from_table(genes)
  }
  report_settings("umap_shap_gene_expression.R", list(
    data_info_dir = a$data_info_dir,
    gene_table = if (is.null(a$gene_table)) "<none>" else a$gene_table,
    out_dir = a$out_dir, organs = organs, cell_types = a$cell_types,
    rds_name = a$rds_name, dims = a$dims, n_neighbors = a$n_neighbors,
    min_dist = a$min_dist, nfeatures = a$nfeatures))

  drawn <- 0L
  for (organ in organs) {
    info <- read.csv(file.path(a$data_info_dir, paste0(organ, ".csv")))
    data_path <- info$data_path[1]
    rds <- file.path(data_path, a$rds_name)
    if (!file.exists(rds)) {
      message("  skip ", organ, ": ", a$rds_name, " absent")
      next
    }

    organ_dir <- file.path(a$out_dir, organ)
    dir.create(organ_dir, showWarnings = FALSE, recursive = TRUE)

    pbmc <- readRDS(rds)
    counts <- pbmc@assays$RNA@counts
    gene_name <- rownames(counts)
    meta <- data.frame(orig.ident = pbmc$orig.ident,
                       ident      = pbmc$ident,
                       group      = pbmc$group)
    seu <- rebuild_object(counts, meta, a)
    message(sprintf("  %-14s %d cells x %d genes", organ,
                    ncol(seu), nrow(seu)))

    # Layout: <out-dir>/<dataset>/<dataset>_<panel>.pdf, so a glob
    # `<dataset>_*` collects every panel for that dataset across all scripts.
    for (spec in list(list(by = "ident",
                           file = paste0(organ, "_umap_celltype.pdf")),
                      list(by = "group",
                           file = paste0(organ, "_umap_ageGroup.pdf")))) {
      out <- file.path(organ_dir, spec$file)
      if (!a$overwrite && file.exists(out)) {
        message("    ", spec$file, ": exists, skipped (use --overwrite)")
        next
      }
      pdf(out, width = 8, height = 4.5)
      print(DimPlot(seu, reduction = "umap", group.by = spec$by))
      dev.off()
      drawn <- drawn + 1L
    }

    if (is.null(genes)) next
    for (cell in a$cell_types) {
      col <- paste0(cell, "_half")
      if (!col %in% names(genes)) {
        message("    ", cell, ": no ", col, " column, skipped")
        next
      }
      gene_list <- unique(genes[[col]])
      gene_list <- gene_list[!is.na(gene_list) & gene_list != ""]
      n_requested <- length(gene_list)
      # FeaturePlot errors on unknown features, so intersect with the object
      gene_list <- intersect(gene_list, gene_name)
      if (length(gene_list) == 0) {
        message("    ", cell, ": 0 of ", n_requested,
                " genes present in the object")
        next
      }

      out <- file.path(organ_dir,
                       paste0(organ, "_", cell, "_umap_shap_gene.pdf"))
      if (!a$overwrite && file.exists(out)) {
        message("    ", cell, ": exists, skipped (use --overwrite)")
        next
      }
      # fixed 16 x 9 in canvas for every cell type, as in the source. Long gene
      # lists make a very dense panel; reduce the gene list upstream rather than
      # resizing here, or the panels stop being comparable to the published ones.
      ggsave(out, plot = FeaturePlot(seu, features = gene_list),
             width = 16, height = 9, limitsize = FALSE)
      drawn <- drawn + 1L
      message(sprintf("    %-5s %2d/%3d genes -> %s", cell, length(gene_list),
                      n_requested, basename(out)))
    }
  }
  message("[umap_shap_gene] ", drawn, " panels written to ", a$out_dir)
}

# run only when executed, so the helpers can be sourced for testing
if (sys.nframe() == 0L) main()
