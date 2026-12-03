#!/usr/bin/env Rscript
# Optional local TIMER / CIBERSORT run.
#
# This does not call a web service and does not read credentials.
# TIMER requires the immunedeconv R package and an indication label per sample.
# CIBERSORT requires a user-supplied copy of the licensed CIBERSORT source and
# a signature matrix such as LM22. Do not commit either file.
#
# Expression must be genes x samples. TIMER accepts the log2 matrix used by its
# reference implementation. CIBERSORT requires non-log linear expression; pass
# --linearize only with --tool cibersort when the supplied matrix is log2(x + 1).
# The option is rejected for TIMER.
#
# Output is the shared long schema:
#   sample_id, method, cell_type, fraction

source(file.path(local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[[1]]
  path <- sub("^--file=", "", file_arg)
  path <- gsub("~+~", " ", path, fixed = TRUE)
  dirname(normalizePath(path))
}), "bulk_immune_io_helpers.R"))

opt <- parse_args()
expr_f <- need(opt, "expr")
out_f <- need(opt, "out")
tool <- tolower(need(opt, "tool"))
default_method <- if (tool == "cibersort" && flag(opt, "absolute", FALSE)) {
  "CIBERSORT_ABS"
} else {
  toupper(tool)
}
method <- if (is.null(opt[["method"]])) default_method else opt[["method"]]

expr <- read_expr(expr_f)
if (any(!is.finite(expr))) stop("Expression contains non-finite values")
if (identical(tool, "timer") && flag(opt, "linearize", FALSE)) {
  stop("--linearize is only valid for CIBERSORT. TIMER expects the log2-scale matrix used by its reference implementation.")
}

to_long <- function(mat, method) {
  data.frame(
    sample_id = rep(colnames(mat), each = nrow(mat)),
    method = method,
    cell_type = rep(rownames(mat), times = ncol(mat)),
    fraction = as.numeric(mat),
    stringsAsFactors = FALSE
  )
}

if (tool == "timer") {
  if (!requireNamespace("immunedeconv", quietly = TRUE)) {
    stop("immunedeconv is required for TIMER. Use 03_import_timer_cibersort_results.R for an existing result.")
  }
  indication <- opt[["indication"]]
  meta_f <- opt[["metadata"]]
  if (!is.null(meta_f)) {
    meta <- read_table(meta_f)
    sample_col <- if (is.null(opt[["sample-col"]])) "sample_id" else opt[["sample-col"]]
    ind_col <- if (is.null(opt[["indication-col"]])) "indication" else opt[["indication-col"]]
    if (!all(c(sample_col, ind_col) %in% colnames(meta))) {
      stop("Metadata must contain sample and indication columns")
    }
    indications <- as.character(meta[[ind_col]][match(colnames(expr), meta[[sample_col]])])
    if (anyNA(indications) || any(!nzchar(indications))) {
      stop("Every expression sample needs an indication in the metadata")
    }
  } else if (!is.null(indication) && nzchar(indication)) {
    indications <- rep(indication, ncol(expr))
  } else {
    stop("TIMER needs --indication or --metadata with an indication column")
  }
  res <- immunedeconv::deconvolute(expr, "timer", indications = indications)
  cell <- as.character(res[[1]])
  mat <- as.matrix(res[, -1, drop = FALSE])
  storage.mode(mat) <- "double"
  rownames(mat) <- cell
  colnames(mat) <- colnames(expr)
} else if (tool == "cibersort") {
  if (flag(opt, "linearize", FALSE)) expr <- log2_to_linear(expr)
  if (!requireNamespace("immunedeconv", quietly = TRUE)) {
    stop("immunedeconv is required for this CIBERSORT wrapper.")
  }
  source_f <- need(opt, "cibersort-source")
  sig_f <- need(opt, "signature")
  if (!file.exists(source_f)) stop("CIBERSORT source not found: ", source_f)
  if (!file.exists(sig_f)) stop("Signature matrix not found: ", sig_f)
  immunedeconv::set_cibersort_binary(source_f)
  immunedeconv::set_cibersort_mat(sig_f)
  absolute <- flag(opt, "absolute", FALSE)
  algo <- if (absolute) "cibersort_abs" else "cibersort"
  args <- list(expr, algo, arrays = FALSE)
  if (absolute) args$abs_method <- if (is.null(opt[["abs-method"]])) "no.sumto1" else opt[["abs-method"]]
  res <- do.call(immunedeconv::deconvolute, args)
  cell <- as.character(res[[1]])
  mat <- as.matrix(res[, -1, drop = FALSE])
  storage.mode(mat) <- "double"
  rownames(mat) <- cell
  colnames(mat) <- colnames(expr)
} else {
  stop("Unknown --tool. Use timer or cibersort.")
}

long <- to_long(mat, method)
long <- long[is.finite(long$fraction), , drop = FALSE]
write_table(long, out_f)
cat(sprintf(
  "Wrote %s: %d rows, %d samples, %d cell types\n",
  tool, nrow(long), length(unique(long$sample_id)), length(unique(long$cell_type))
))
