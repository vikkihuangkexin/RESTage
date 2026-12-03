#!/usr/bin/env Rscript
# Synthetic smoke-test inputs. No cohort data.

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args)) args[[1]] else "examples/demo"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

set.seed(1)
genes <- c(paste0("COMP", 1:6), paste0("RESI", 1:4), paste0("BG", 1:20))
samples <- paste0("S", sprintf("%02d", 1:12))
expr <- matrix(rnorm(length(genes) * length(samples), mean = 4, sd = 1.2),
               nrow = length(genes), dimnames = list(genes, samples))
expr[1:6, ] <- expr[1:6, ] + rep(seq(-1.5, 1.5, length.out = 12), each = 6)
utils::write.table(data.frame(gene = rownames(expr), expr, check.names = FALSE),
                   file.path(out_dir, "expression.tsv"),
                   sep = "\t", quote = FALSE, row.names = FALSE)

high <- data.frame(
  gene = paste0("COMP", 1:6),
  corr = c(-0.62, -0.41, -0.18, -0.55, -0.33, -0.71)
)
low <- data.frame(
  gene = paste0("RESI", 1:4),
  corr = c(0.44, 0.12, 0.58, -0.21)
)
utils::write.csv(high, file.path(out_dir, "high_response.csv"), row.names = FALSE)
utils::write.csv(low, file.path(out_dir, "low_response.csv"), row.names = FALSE)

cells <- c("Macrophages M0", "Macrophages M2", "T cells CD8", "B cells naive")
frac <- expand.grid(sample_id = samples, cell_type = cells, stringsAsFactors = FALSE)
frac$method <- "CIBERSORT"
trend <- seq(-1, 1, length.out = length(samples))
names(trend) <- samples
frac$fraction <- runif(nrow(frac), 0.02, 0.08)
frac$fraction[frac$cell_type == "Macrophages M2"] <-
  0.20 + 0.12 * trend[frac$sample_id[frac$cell_type == "Macrophages M2"]]
utils::write.csv(frac, file.path(out_dir, "cibersort_long.csv"), row.names = FALSE)
cat("Demo inputs written to", normalizePath(out_dir), "\n")
