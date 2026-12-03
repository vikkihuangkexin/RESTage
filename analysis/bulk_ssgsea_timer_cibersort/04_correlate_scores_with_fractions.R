#!/usr/bin/env Rscript
# Spearman correlation between ssGSEA scores and imported immune fractions.
#
# Benjamini-Hochberg adjustment is performed inside each score x method group,
# across the cell types tested for that score. Supply one cohort or analysis
# group per run. This script does not infer groups from sample identifiers.

source(file.path(local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[[1]]
  path <- sub("^--file=", "", file_arg)
  path <- gsub("~+~", " ", path, fixed = TRUE)
  dirname(normalizePath(path))
}), "bulk_immune_io_helpers.R"))

opt <- parse_args()
scores_f <- need(opt, "scores")
frac_f <- need(opt, "fractions")
out_f <- need(opt, "out")
scores_keep <- split_opt(opt, "score-cols")
min_n <- as.integer(num_opt(opt, "min-n", 5))

scores <- read_table(scores_f)
frac <- read_table(frac_f)
if (!"sample_id" %in% colnames(scores)) {
  id_col <- pick_col(scores, c("sampleID", "sample"))
  names(scores)[names(scores) == id_col] <- "sample_id"
}
need_frac <- c("sample_id", "method", "cell_type", "fraction")
if (!all(need_frac %in% colnames(frac))) {
  stop("Fraction table needs: ", paste(need_frac, collapse = ", "))
}

score_cols <- setdiff(colnames(scores), "sample_id")
if (length(scores_keep)) score_cols <- intersect(score_cols, scores_keep)
if (!length(score_cols)) stop("No score columns selected")

common <- intersect(scores$sample_id, frac$sample_id)
if (length(common) < min_n) stop("Fewer than ", min_n, " shared samples")
scores <- scores[match(common, scores$sample_id), , drop = FALSE]
frac <- frac[frac$sample_id %in% common, , drop = FALSE]

spearman_one <- function(x, y) {
  ok <- is.finite(x) & is.finite(y)
  n <- sum(ok)
  if (n < min_n || length(unique(x[ok])) < 2L || length(unique(y[ok])) < 2L) {
    return(c(rho = NA_real_, p = NA_real_, n = n))
  }
  ct <- suppressWarnings(stats::cor.test(x[ok], y[ok], method = "spearman", exact = FALSE))
  c(rho = unname(ct$estimate), p = ct$p.value, n = n)
}

rows <- list()
for (method in unique(frac$method)) {
  sub <- frac[frac$method == method, , drop = FALSE]
  for (cell in unique(sub$cell_type)) {
    one <- sub[sub$cell_type == cell, c("sample_id", "fraction"), drop = FALSE]
    y <- one$fraction[match(scores$sample_id, one$sample_id)]
    for (score_name in score_cols) {
      st <- spearman_one(scores[[score_name]], y)
      rows[[paste(method, cell, score_name)]] <- data.frame(
        method = method,
        cell_type = cell,
        score = score_name,
        rho = st[["rho"]],
        p = st[["p"]],
        n = st[["n"]],
        stringsAsFactors = FALSE
      )
    }
  }
}
res <- do.call(rbind, rows)
rownames(res) <- NULL
res$padj <- ave(res$p, res$method, res$score, FUN = function(p) {
  ifelse(is.na(p), NA_real_, p.adjust(p, method = "BH"))
})
res$sig <- ifelse(is.na(res$padj), FALSE, res$padj < 0.05)
res <- res[order(res$method, res$score, res$padj, res$cell_type), ]
write_table(res, out_f)
cat(sprintf("Wrote %d tests; %d with BH p < 0.05\n",
            nrow(res), sum(res$sig, na.rm = TRUE)))
