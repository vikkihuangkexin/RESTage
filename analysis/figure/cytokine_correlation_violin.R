#!/usr/bin/env Rscript
# =============================================================================
# cytokine_correlation_violin — per-dataset cytokine correlation violin plots
# =============================================================================
# Scope: correlation of SASP/cytokine signal with age group, one violin per
# group, from a pre-computed Pearson correlation table. This is NOT the bulk
# ssGSEA/TIMER/CIBERSORT correlation analysis; that lives in the bulk module
# and shares no inputs, tables, or code with this script.
#
# Source: Train/propress/stand_process/cor_plot.R (per-organ and merged blocks),
# with paths turned into arguments. Behaviour changes are noted where they occur.
#
# Inputs
#   --data-info-dir <dir>     one <organ>.csv per dataset; needs a `threshold`
#                             column, and the correlation table must exist at
#                             <senescence-root>/<organ>/<--subset with %s=threshold>
#   --senescence-root <dir>   root of the correlation tables
#   --out-dir <dir>           panel output directory
#   --cytokine-list <file>    optional two-column whitelist, merged panel only
#
# Outputs
#   <out-dir>/<dataset>/<dataset>_corr_violin.pdf
#                             one violin per group, x = group, y = Pearson r
#   <out-dir>/merge_N_corr_violin.pdf
#                             all datasets pooled across groups, whitelisted
#
# Usage
#   Rscript cytokine_correlation_violin.R \
#       --data-info-dir <metadata-dir> \
#       --senescence-root <correlation-root> \
#       --out-dir <output-dir>
#
#   # two named organs, per-organ panels only
#   Rscript cytokine_correlation_violin.R --data-info-dir <metadata-dir> \
#       --senescence-root <root> --out-dir <out> --organs <organA> <organB> \
#       --no-merge
#
# Requires: ggplot2, reshape2.
# =============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(reshape2)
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
    data_info_dir   = NULL,
    senescence_root = NULL,
    out_dir         = NULL,
    subset          = "test_3_1/no_filtered/max_min_index_%s_new/cor_result.txt",
    cytokine_list   = NULL,
    organs          = NULL,
    width           = 18,
    height          = 9,
    do_merge        = TRUE
  )
  i <- 1
  while (i <= length(argv)) {
    k <- argv[i]
    v <- if (i < length(argv)) argv[i + 1] else NA
    if (k == "--data-info-dir")        { a$data_info_dir <- v;   i <- i + 2 }
    else if (k == "--senescence-root") { a$senescence_root <- v; i <- i + 2 }
    else if (k == "--out-dir")         { a$out_dir <- v;         i <- i + 2 }
    else if (k == "--subset")          { a$subset <- v;          i <- i + 2 }
    else if (k == "--cytokine-list")   { a$cytokine_list <- v;   i <- i + 2 }
    else if (k == "--width")           { a$width <- as.numeric(v);  i <- i + 2 }
    else if (k == "--height")          { a$height <- as.numeric(v); i <- i + 2 }
    else if (k == "--no-merge")        { a$do_merge <- FALSE;    i <- i + 1 }
    else if (k == "--organs") {
      j <- i + 1
      org <- character(0)
      while (j <= length(argv) && !startsWith(argv[j], "--")) {
        org <- c(org, argv[j]); j <- j + 1
      }
      a$organs <- org; i <- j
    }
    else if (k %in% c("-h", "--help")) {
      print_header()
      cat("\nusage: Rscript cytokine_correlation_violin.R --data-info-dir <dir>",
          "--senescence-root <dir> --out-dir <dir>",
          "[--organs <o> ...] [--cytokine-list <csv>] [--no-merge]\n")
      quit(save = "no", status = 0)
    }
    else stop("unknown argument: ", k, call. = FALSE)
  }

  # no machine-specific fallbacks: a missing path is an error, not a guess
  if (is.null(a$data_info_dir))   a$data_info_dir   <- env_or("FIGURE_DATA_INFO_DIR")
  if (is.null(a$senescence_root)) a$senescence_root <- env_or("FIGURE_SENESCENCE_ROOT")
  if (is.null(a$out_dir))         a$out_dir         <- env_or("FIGURE_ORGAN_COR_OUT")
  if (is.null(a$cytokine_list))   a$cytokine_list   <- env_or("FIGURE_CYTOKINE_LIST")

  require_path(a$data_info_dir, "data_info_dir")
  require_path(a$senescence_root, "senescence_root")
  require_outdir(a$out_dir, "out_dir")
  if (is.null(a$cytokine_list) || !nzchar(a$cytokine_list)) {
    a$cytokine_list <- NULL
  } else {
    require_path(a$cytokine_list, "cytokine_list")
  }
  a
}

# --------------------------------------------------------------------------- #
# input
# --------------------------------------------------------------------------- #
#' Read one correlation table as a matrix: rows = cytokines, columns = groups.
#'
#' The table alternates `<n>_r` / `<n>_p` columns. Only the odd (r) columns are
#' kept; keeping every column silently plots p-values on the same axis.
read_cor <- function(senescence_root, organ, threshold, subset_fmt) {
  rel <- sprintf(subset_fmt, threshold)
  path <- file.path(senescence_root, organ, rel)
  if (!file.exists(path)) {
    return(NULL)
  }
  b <- read.table(path, sep = "\t", row.names = 1, header = TRUE,
                  check.names = FALSE)
  b <- b[, seq(1, ncol(b), 2), drop = FALSE]
  as.matrix(b)
}

# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
violin_plot <- function(long_df, title = NULL) {
  ggplot(long_df, aes(x = Var2, y = value, fill = Var2)) +
    geom_violin(alpha = 1, trim = TRUE, scale = "area") +
    stat_summary(fun = median, geom = "point", shape = 18, size = 3,
                 colour = "white", fill = "white") +
    geom_jitter(size = 0.2) +
    labs(title = title, x = NULL, y = "correlation (Pearson r)") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 90, vjust = 0.5),
          legend.position = "none",
          plot.title = element_text(hjust = 0.5))
}

# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
main <- function() {
  a <- parse_args(commandArgs(trailingOnly = TRUE))

  organs <- a$organs
  if (is.null(organs)) {
    organs <- discover_organs(a$data_info_dir, required_columns = "threshold")
  }
  report_settings("cytokine_correlation_violin.R", list(
    data_info_dir = a$data_info_dir, senescence_root = a$senescence_root,
    out_dir = a$out_dir, organs = organs, subset = a$subset,
    cytokine_list = if (is.null(a$cytokine_list)) "<none>" else a$cytokine_list,
    merge = a$do_merge))

  merged <- NULL
  used <- 0L
  for (organ in organs) {
    info_path <- file.path(a$data_info_dir, paste0(organ, ".csv"))
    if (!file.exists(info_path)) {
      message("  skip ", organ, ": no metadata CSV")
      next
    }
    threshold <- read.csv(info_path)$threshold[1]
    b <- read_cor(a$senescence_root, organ, threshold, a$subset)
    if (is.null(b) || nrow(b) == 0) {
      message("  skip ", organ, ": correlation table missing for threshold ",
              threshold)
      next
    }

    # rows = cytokines, columns = groups -> transpose for the x axis.
    # Layout: <out-dir>/<dataset>/<dataset>_corr_violin.pdf, matching the other
    # scripts so that one dataset's panels sit together and a glob
    # `<dataset>_*` collects them.
    organ_dir <- file.path(a$out_dir, organ)
    dir.create(organ_dir, showWarnings = FALSE, recursive = TRUE)
    out <- file.path(organ_dir, paste0(organ, "_corr_violin.pdf"))
    ggsave(out, violin_plot(melt(t(b))), width = a$width, height = a$height)
    used <- used + 1L
    message(sprintf("  %-14s %2d groups x %3d cytokines -> %s",
                    organ, ncol(b), nrow(b), basename(out)))

    # accumulate: one row per cytokine, one column per group. No organ column
    # goes into merge(), or every value column would take a .x/.y suffix.
    # When several datasets share a group label, merge() still renames the
    # duplicate group columns to <n>.x / <n>.y. Cosmetic only: both columns are
    # plotted, so the merged panel just carries more violins.
    cur <- as.data.frame(b, check.names = FALSE)
    cur$.cytokine <- rownames(b)
    merged <- if (is.null(merged)) cur else merge(merged, cur,
                                                  by = ".cytokine", all = TRUE)
  }

  if (!a$do_merge) {
    message("[cytokine_corr] per-organ panels only (", used, " written)")
    return(invisible(NULL))
  }
  if (is.null(merged)) {
    warning("no organ produced a table; nothing merged", call. = FALSE)
    return(invisible(NULL))
  }

  mat <- as.matrix(merged[, -1, drop = FALSE])
  rownames(mat) <- merged$.cytokine
  mat <- mat[rowSums(!is.na(mat)) > 0, , drop = FALSE]

  if (!is.null(a$cytokine_list)) {
    cy <- read.csv(a$cytokine_list)
    col <- intersect(names(cy), c("cytokine", "Cytokine", names(cy)[1]))[1]
    keep <- intersect(rownames(mat), as.character(cy[[col]]))
    message(sprintf("[cytokine_corr] merged: %d -> %d cytokines after whitelist",
                    nrow(mat), length(keep)))
    if (length(keep) > 0) mat <- mat[keep, , drop = FALSE]
  } else {
    message("[cytokine_corr] no cytokine whitelist, keeping every row")
  }

  # pooled across datasets, so it sits at the top level rather than in a
  # per-dataset directory
  out <- file.path(a$out_dir, "merge_N_corr_violin.pdf")
  ggsave(out, violin_plot(melt(t(mat))), width = a$width, height = a$height)
  message("[cytokine_corr] merged panel -> ", out)
}

# run only when executed, so the helpers can be sourced for testing
if (sys.nframe() == 0L) main()
