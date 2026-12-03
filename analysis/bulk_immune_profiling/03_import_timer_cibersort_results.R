#!/usr/bin/env Rscript
# Import a TIMER or CIBERSORT result into one schema:
#   sample_id, method, cell_type, fraction
#
# Accepted inputs:
#   --format wide     first column is cell_type; remaining columns are samples
#   --format long     columns sample_id, cell_type, fraction (names overridable)
#   --format cibersort-results
#                     official CIBERSORT table: rows are samples, first column
#                     is the mixture id, last columns are P-value/Correlation/RMSE
#
# This script does not call TIMER or CIBERSORT. Those tools have separate
# license and account requirements; see README.md.

source(file.path(local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[[1]]
  path <- sub("^--file=", "", file_arg)
  path <- gsub("~+~", " ", path, fixed = TRUE)
  dirname(normalizePath(path))
}), "bulk_immune_io_helpers.R"))

opt <- parse_args()
in_f <- need(opt, "in")
out_f <- need(opt, "out")
method <- need(opt, "method")
fmt <- if (is.null(opt[["format"]])) "wide" else opt[["format"]]

to_long <- function(mat, method) {
  data.frame(
    sample_id = rep(colnames(mat), each = nrow(mat)),
    method = method,
    cell_type = rep(rownames(mat), times = ncol(mat)),
    fraction = as.numeric(mat),
    stringsAsFactors = FALSE
  )
}

if (fmt == "wide") {
  df <- read_table(in_f)
  cell <- as.character(df[[1]])
  mat <- as.matrix(df[, -1, drop = FALSE])
  storage.mode(mat) <- "double"
  rownames(mat) <- cell
  long <- to_long(mat, method)
} else if (fmt == "long") {
  df <- read_table(in_f)
  sample_col <- if (is.null(opt[["sample-col"]])) {
    pick_col(df, c("sample_id", "sampleID", "sample"))
  } else opt[["sample-col"]]
  cell_col <- if (is.null(opt[["cell-col"]])) "cell_type" else opt[["cell-col"]]
  value_col <- if (is.null(opt[["value-col"]])) "fraction" else opt[["value-col"]]
  missing <- setdiff(c(sample_col, cell_col, value_col), colnames(df))
  if (length(missing)) stop("Missing columns: ", paste(missing, collapse = ", "))
  long <- data.frame(
    sample_id = as.character(df[[sample_col]]),
    method = method,
    cell_type = as.character(df[[cell_col]]),
    fraction = as.numeric(df[[value_col]]),
    stringsAsFactors = FALSE
  )
} else if (fmt == "cibersort-results") {
  df <- read_table(in_f)
  # Relative output uses P.value; absolute output uses P-value.
  drop <- c("P-value", "P.value", "Correlation", "RMSE")
  drop <- c(drop, grep("^Absolute score", colnames(df), value = TRUE))
  cells <- setdiff(colnames(df)[-1], drop)
  mat <- t(as.matrix(df[, cells, drop = FALSE]))
  storage.mode(mat) <- "double"
  colnames(mat) <- as.character(df[[1]])
  rownames(mat) <- cells
  long <- to_long(mat, method)
} else {
  stop("Unknown --format. Use wide, long, or cibersort-results.")
}

long <- long[is.finite(long$fraction), , drop = FALSE]
write_table(long, out_f)
cat(sprintf("Imported %d rows, %d samples, %d cell types\n",
            nrow(long), length(unique(long$sample_id)), length(unique(long$cell_type))))
