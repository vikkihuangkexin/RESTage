#!/usr/bin/env Rscript
# Final figure: Compliance only, one deconvolution method per file.
# Vertical bars about a horizontal zero axis. Positive rho is orange-red and
# negative rho is blue. Subset names sit on the opposite side of zero, and the
# BH-adjusted p value is printed at the bar tip. Only adjusted p < 0.05 is shown.

source(file.path(local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[[1]]
  path <- sub("^--file=", "", file_arg)
  path <- gsub("~+~", " ", path, fixed = TRUE)
  dirname(normalizePath(path))
}), "bulk_immune_io_helpers.R"))

opt <- parse_args()
in_f <- need(opt, "in")
out_dir <- need(opt, "out-dir")
score_name <- if (is.null(opt[["score"]])) "Compliance" else opt[["score"]]
alpha <- num_opt(opt, "alpha", 0.05)
methods <- split_opt(opt, "methods")
title_prefix <- if (is.null(opt[["title"]])) "" else opt[["title"]]

if (!requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required")
library(ggplot2)

d <- read_table(in_f)
need_cols <- c("method", "cell_type", "score", "rho", "padj")
if (!all(need_cols %in% colnames(d))) {
  stop("Correlation table needs: ", paste(need_cols, collapse = ", "))
}
d <- d[d$score == score_name & !is.na(d$padj) & d$padj < alpha, , drop = FALSE]
if (length(methods)) d <- d[d$method %in% methods, , drop = FALSE]
if (!nrow(d)) stop("No rows passed the adjusted-p filter")

fmt_p <- function(p) {
  ifelse(p < 0.001, formatC(p, format = "e", digits = 1), sprintf("%.3f", p))
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
for (method in unique(d$method)) {
  sub <- d[d$method == method, , drop = FALSE]
  sub <- sub[order(sub$rho, sub$cell_type), ]
  sub$cell_type <- factor(sub$cell_type, levels = sub$cell_type)
  sub$direction <- ifelse(sub$rho >= 0, "Positive", "Negative")
  sub$label <- fmt_p(sub$padj)
  span <- max(abs(sub$rho))
  sub$label_y <- ifelse(sub$rho >= 0, sub$rho + span * 0.08, sub$rho - span * 0.08)
  sub$name_y <- ifelse(sub$rho >= 0, -span * 0.08, span * 0.08)
  sub$name_hjust <- ifelse(sub$rho >= 0, 1, 0)

  p <- ggplot(sub, aes(cell_type, rho, fill = direction)) +
    geom_hline(yintercept = 0, linewidth = 0.4, color = "grey20") +
    geom_col(width = 0.372) +
    geom_text(aes(y = label_y, label = label), size = 2.6, color = "grey15") +
    geom_text(aes(y = name_y, label = cell_type, hjust = name_hjust),
              size = 2.7, color = "grey15", angle = 90) +
    scale_fill_manual(values = c(Positive = "#E07A5F", Negative = "#3D6F99"),
                      name = NULL) +
    coord_cartesian(ylim = c(-span * 1.85, span * 1.45), clip = "off") +
    labs(title = paste(title_prefix, method),
         subtitle = sprintf("%s only; BH-adjusted p < %.2f", score_name, alpha),
         x = NULL, y = "Spearman rho") +
    theme_bw(base_size = 11) +
    theme(axis.text.x = element_blank(),
          axis.ticks.x = element_blank(),
          panel.grid.major.x = element_blank(),
          panel.grid.minor = element_blank(),
          plot.title = element_text(face = "bold"),
          plot.margin = margin(14, 12, 28, 12),
          legend.position = "bottom")

  stem <- gsub("[^A-Za-z0-9._-]+", "_", paste(score_name, method, sep = "_"))
  width <- max(7.2, 0.62 * nrow(sub) + 2.4)
  ggsave(file.path(out_dir, paste0(stem, ".pdf")), p, width = width, height = 7.2)
  ggsave(file.path(out_dir, paste0(stem, ".png")), p, width = width, height = 7.2, dpi = 160)
  cat(sprintf("%s: %d bars\n", method, nrow(sub)))
}
