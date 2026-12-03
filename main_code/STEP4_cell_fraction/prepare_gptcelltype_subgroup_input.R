#!/usr/bin/env Rscript
# Join GPTCelltype's immune-only labels to sample metadata from the matching Seurat RDS.
# The resulting table is ready for STEP4's immune subgroup-abundance calculation.
#
# Inputs
#   --annotations  <GPTCELLTYPE_OUT_ROOT>/<organ>/<organ>_immune_subset_final.csv
#                  One row per immune cell with `immune_subset` and
#                  `lineage_block` columns.
#   --seurat-rds   Seurat object used to create that annotation; its metadata
#                  must share the cell IDs and carry `sample` or `orig.ident`.
#
# Mapping
#   immune_subset -> cell_type, lineage_block -> lineage, and is_immune = TRUE
#   for every row (including "Immune cell (unspecified)"). `sample` is joined by
#   cell ID from the Seurat metadata, preferring `sample` and falling back to
#   `orig.ident`; `patient` is carried over when present.
#
# Notes
#   GPTCelltype's final table holds immune cells only, so this route uses the
#   `immune` denominator in single_cell_fraction_abundance.py. Its `T_NK`
#   lineage stays a combined block for lineage-denominator analyses.
#
# Output
#   gptcelltype_step4_cells.csv, the per-cell input for the abundance step.

parse_args <- function(args) {
  out <- list()
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--") || i == length(args) || startsWith(args[[i + 1L]], "--")) {
      stop("Expected --name value argument pairs", call. = FALSE)
    }
    out[[substring(key, 3L)]] <- args[[i + 1L]]
    i <- i + 2L
  }
  out
}

opt <- parse_args(commandArgs(trailingOnly = TRUE))
required <- c("annotations", "seurat-rds", "out")
missing <- required[!vapply(required, function(key) !is.null(opt[[key]]) && nzchar(opt[[key]]), logical(1))]
if (length(missing)) stop("Required options: ", paste0("--", missing, collapse = ", "), call. = FALSE)

annotations <- utils::read.csv(opt$annotations, check.names = FALSE, stringsAsFactors = FALSE)
needed <- c("cell", "immune_subset", "lineage_block")
missing_cols <- setdiff(needed, colnames(annotations))
if (length(missing_cols)) {
  stop("GPTCelltype annotation table is missing: ", paste(missing_cols, collapse = ", "), call. = FALSE)
}
annotations$cell <- trimws(as.character(annotations$cell))
if (anyNA(annotations$cell) || any(!nzchar(annotations$cell))) stop("Annotation cell IDs must be non-empty")
if (anyDuplicated(annotations$cell)) stop("Annotation table contains duplicated cell IDs")
if (!nrow(annotations)) stop("Annotation table has no rows")

obj <- readRDS(opt[["seurat-rds"]])
if (!methods::isS4(obj) || !("meta.data" %in% methods::slotNames(obj))) {
  stop("The supplied RDS must contain a Seurat object with metadata")
}
metadata <- obj@meta.data
metadata_cells <- rownames(metadata)
if (is.null(metadata_cells) || anyNA(metadata_cells) || any(!nzchar(metadata_cells)) || anyDuplicated(metadata_cells)) {
  stop("Seurat metadata must have unique cell IDs as row names")
}

sample_col <- opt[["sample-col"]]
if (is.null(sample_col) || !nzchar(sample_col)) {
  candidates <- c("sample", "orig.ident")
  available <- candidates[candidates %in% colnames(metadata)]
  if (!length(available)) stop("Seurat metadata needs a 'sample' or 'orig.ident' column")
  sample_col <- available[[1L]]
}
if (!(sample_col %in% colnames(metadata))) stop("Sample column not found in Seurat metadata: ", sample_col)

idx <- match(annotations$cell, metadata_cells)
if (anyNA(idx)) {
  missing_cells <- annotations$cell[is.na(idx)]
  stop(length(missing_cells), " annotation cell IDs are absent from the supplied Seurat RDS; first: ",
       paste(utils::head(missing_cells, 5L), collapse = ", "))
}
sample <- trimws(as.character(metadata[[sample_col]][idx]))
if (anyNA(sample) || any(!nzchar(sample))) stop("Matched Seurat sample IDs must be non-empty")

cell_type <- trimws(as.character(annotations$immune_subset))
lineage <- trimws(as.character(annotations$lineage_block))
if (anyNA(cell_type) || any(!nzchar(cell_type))) stop("immune_subset labels must be non-empty")
if (anyNA(lineage) || any(!nzchar(lineage))) stop("lineage_block labels must be non-empty")

out <- data.frame(
  cell = annotations$cell,
  sample = sample,
  cell_type = cell_type,
  lineage = lineage,
  is_immune = TRUE,
  stringsAsFactors = FALSE
)
patient_col <- opt[["patient-col"]]
if (is.null(patient_col)) patient_col <- "patient"
if (nzchar(patient_col) && patient_col %in% colnames(metadata)) {
  out$patient <- as.character(metadata[[patient_col]][idx])
}

utils::write.csv(out, opt$out, row.names = FALSE, na = "")
cat(sprintf("Wrote %d immune-cell rows from %d samples using metadata column '%s'\n",
            nrow(out), length(unique(out$sample)), sample_col))
