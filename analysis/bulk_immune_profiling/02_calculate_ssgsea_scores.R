#!/usr/bin/env Rscript
# Score one or more gene sets on a supplied expression matrix with ssGSEA.
#
# Expression is genes x samples. Scores are normalized by the range of each
# gene set across samples (Barbie et al. 2009). That normalization does not
# force scores into [0, 1].

source(file.path(local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[[1]]
  path <- sub("^--file=", "", file_arg)
  path <- gsub("~+~", " ", path, fixed = TRUE)
  dirname(normalizePath(path))
}), "bulk_immune_io_helpers.R"))

opt <- parse_args()
expr_f <- need(opt, "expr")
sets_f <- need(opt, "genesets")
out_f <- need(opt, "out")
alpha <- num_opt(opt, "alpha", 0.25)
min_size <- as.integer(num_opt(opt, "min-size", 1))
normalize <- flag(opt, "normalize", TRUE)
set_col <- if (is.null(opt[["set-col"]])) "set_id" else opt[["set-col"]]
gene_col <- if (is.null(opt[["gene-col"]])) "gene" else opt[["gene-col"]]

if (!requireNamespace("GSVA", quietly = TRUE)) {
  stop("GSVA is required. Install it before running this script.")
}

expr <- read_expr(expr_f)
membership <- read_table(sets_f)
if (!all(c(set_col, gene_col) %in% colnames(membership))) {
  stop("Gene-set table must contain ", set_col, " and ", gene_col)
}

sets <- split(as.character(membership[[gene_col]]), membership[[set_col]])
audit <- lapply(names(sets), function(nm) {
  genes <- unique(trimws(sets[[nm]]))
  genes <- genes[!is.na(genes) & nzchar(genes)]
  used <- intersect(genes, rownames(expr))
  data.frame(
    set_id = nm,
    n_listed = length(genes),
    n_used = length(used),
    n_missing = length(setdiff(genes, used)),
    genes_used = paste(used, collapse = ";"),
    genes_missing = paste(setdiff(genes, used), collapse = ";"),
    stringsAsFactors = FALSE
  )
})
audit <- do.call(rbind, audit)
if (any(audit$n_used < min_size)) {
  bad <- audit$set_id[audit$n_used < min_size]
  stop("Gene sets below --min-size: ", paste(bad, collapse = ", "))
}
sets <- lapply(split(membership, membership[[set_col]]), function(df) {
  intersect(unique(trimws(as.character(df[[gene_col]]))), rownames(expr))
})

param <- GSVA::ssgseaParam(
  exprData = expr,
  geneSets = sets,
  minSize = min_size,
  maxSize = Inf,
  alpha = alpha,
  normalize = normalize
)
scored <- GSVA::gsva(param, verbose = FALSE)
scores <- as.data.frame(t(as.matrix(scored)), check.names = FALSE)
scores <- cbind(sample_id = rownames(scores), scores)
write_table(scores, out_f)
write_table(audit, sub("(\\.[^.]+)$", "_audit\\1", out_f))
cat(sprintf("Scored %d samples x %d sets\n", nrow(scores), ncol(scores) - 1L))
