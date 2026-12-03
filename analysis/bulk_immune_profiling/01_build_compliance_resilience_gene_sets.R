#!/usr/bin/env Rscript
# Build Compliance / Resilience gene sets from interaction tables.
#
# Definition used by the published analysis:
#   Compliance = genes in the high-response table with corr < 0 and |corr| >= threshold
#   Resilience = genes in the low-response table with corr > 0 and |corr| >= threshold
# Genes that appear in more than one interaction are kept once.
#
# The two tables and the threshold are arguments. Nothing is hard-coded to a cohort.

source(file.path(local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[[1]]
  path <- sub("^--file=", "", file_arg)
  path <- gsub("~+~", " ", path, fixed = TRUE)
  dirname(normalizePath(path))
}), "bulk_immune_io_helpers.R"))

opt <- parse_args()
high_f <- need(opt, "high")
low_f <- need(opt, "low")
out_f <- need(opt, "out")
gene_col <- if (is.null(opt[["gene-col"]])) "gene" else opt[["gene-col"]]
corr_col <- if (is.null(opt[["corr-col"]])) "corr" else opt[["corr-col"]]
corr_min <- num_opt(opt, "corr-min", 0.3)
comp_name <- if (is.null(opt[["compliance-name"]])) "Compliance" else opt[["compliance-name"]]
resi_name <- if (is.null(opt[["resilience-name"]])) "Resilience" else opt[["resilience-name"]]

pick <- function(path, expected_sign, set_id) {
  df <- read_table(path)
  if (!all(c(gene_col, corr_col) %in% colnames(df))) {
    stop(path, " must contain columns ", gene_col, " and ", corr_col)
  }
  gene <- trimws(as.character(df[[gene_col]]))
  corr <- as.numeric(df[[corr_col]])
  ok <- !is.na(gene) & nzchar(gene) & !is.na(corr) & sign(corr) == expected_sign & abs(corr) >= corr_min
  genes <- sort(unique(gene[ok]))
  if (!length(genes)) stop("No genes passed the filter for ", set_id, " in ", path)
  data.frame(
    set_id = set_id,
    gene = genes,
    n_interactions = sum(ok),
    stringsAsFactors = FALSE
  )
}

sets <- rbind(
  pick(high_f, expected_sign = -1, set_id = comp_name),
  pick(low_f, expected_sign = 1, set_id = resi_name)
)
write_table(sets[, c("set_id", "gene")], out_f)
audit <- aggregate(gene ~ set_id, sets, function(x) length(unique(x)))
colnames(audit)[2] <- "n_genes"
audit$n_interactions <- tapply(sets$n_interactions, sets$set_id, max)[audit$set_id]
audit$corr_min <- corr_min
write_table(audit, sub("(\\.[^.]+)$", "_audit\\1", out_f))
cat(sprintf("Wrote %d memberships to %s\n", nrow(sets), out_f))
