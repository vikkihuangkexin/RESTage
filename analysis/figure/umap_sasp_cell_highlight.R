#!/usr/bin/env Rscript
# =============================================================================
# umap_sasp_cell_highlight — SASP cells highlighted on the analysis UMAP
# =============================================================================
# Source: analysis pipeline `plot_stand.R` (SASP UMAP block), with paths turned
# into arguments.
#
# Scope: highlights one level of a metadata grouping on the stored UMAP of the
# analysis object. `umap_shap_gene_expression.R` reads a different object.
#
# Colour mapping
#   Colours are assigned BY LEVEL NAME, not by position: every level of the
#   grouping gets the background colour and the named highlight level gets the
#   accent colour. Reordering or extending factor levels does not change which
#   population is highlighted.
#
# Inputs
#   --data-info-dir <dir>   one <organ>.csv per dataset; needs a `data_path`
#                           column pointing at a directory containing --rds-name
#   --out-dir <dir>         panel output directory
#   --group-by <col>        metadata column to colour by (default cluster_id_2)
#   --highlight <level>     level to highlight; the run stops if absent
#
# Output
#   <out-dir>/<dataset>/<dataset>_umap_sasp.pdf
#
# Usage
#   Rscript umap_sasp_cell_highlight.R \
#       --data-info-dir <metadata-dir> \
#       --out-dir <output-dir> \
#       --group-by <metadata-column> --highlight <level-name>
#
# Requires: Seurat 5, ggplot2.
#
# NOTE: reads one Seurat object per dataset (0.3-15 GB). Loading the object
# dominates the runtime; the DimPlot call itself is instant.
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
    data_info_dir    = NULL,
    out_dir          = NULL,
    rds_name         = "seurat.rds",
    group_by         = "cluster_id_2",
    highlight        = "SASP cells",
    highlight_colour = "#6B4778",
    background       = "grey",
    organs           = NULL,
    dims             = 20,
    n_neighbors      = 30,
    min_dist         = 0.3,
    nfeatures        = 2000,
    pt_size          = 0.5,
    width            = 7,
    height           = 6,
    recode_group     = NULL,
    check_levels     = FALSE,
    overwrite        = FALSE
  )
  i <- 1
  while (i <= length(argv)) {
    k <- argv[i]
    v <- if (i < length(argv)) argv[i + 1] else NA
    if (k == "--data-info-dir")       { a$data_info_dir <- v; i <- i + 2 }
    else if (k == "--out-dir")        { a$out_dir <- v;       i <- i + 2 }
    else if (k == "--rds-name")       { a$rds_name <- v;      i <- i + 2 }
    else if (k == "--group-by")       { a$group_by <- v;      i <- i + 2 }
    else if (k == "--highlight")      { a$highlight <- v;     i <- i + 2 }
    else if (k == "--highlight-colour") { a$highlight_colour <- v; i <- i + 2 }
    else if (k == "--background")     { a$background <- v;    i <- i + 2 }
    else if (k == "--recode-group") {
      pairs <- strsplit(v, ",")[[1]]
      rc <- list()
      for (p in pairs) {
        kv <- strsplit(p, "=")[[1]]
        if (length(kv) == 2) rc[[kv[1]]] <- kv[2]
      }
      a$recode_group <- rc; i <- i + 2
    }
    else if (k == "--dims")        { a$dims <- as.integer(v);        i <- i + 2 }
    else if (k == "--n-neighbors") { a$n_neighbors <- as.integer(v); i <- i + 2 }
    else if (k == "--min-dist")    { a$min_dist <- as.numeric(v);    i <- i + 2 }
    else if (k == "--nfeatures")   { a$nfeatures <- as.integer(v);   i <- i + 2 }
    else if (k == "--pt-size")     { a$pt_size <- as.numeric(v);     i <- i + 2 }
    else if (k == "--check-levels") { a$check_levels <- TRUE;        i <- i + 1 }
    else if (k == "--self-test")  {
      # runs the colour-mapping assertions and exits; needs no data
      ok <- self_test()
      quit(save = "no", status = if (ok) 0L else 1L)
    }
    else if (k == "--overwrite")   { a$overwrite <- TRUE;            i <- i + 1 }
    else if (k == "--organs") {
      j <- i + 1; v2 <- character(0)
      while (j <= length(argv) && !startsWith(argv[j], "--")) {
        v2 <- c(v2, argv[j]); j <- j + 1
      }
      a$organs <- v2; i <- j
    }
    else if (k %in% c("-h", "--help")) {
      print_header()
      cat("\nusage: Rscript umap_sasp_cell_highlight.R --data-info-dir <dir>",
          "--out-dir <dir> --group-by <col> --highlight <level>",
          "[--check-levels] [--overwrite]\n",
          "       Rscript umap_sasp_cell_highlight.R --self-test\n")
      quit(save = "no", status = 0)
    }
    else stop("unknown argument: ", k, call. = FALSE)
  }

  if (is.null(a$data_info_dir)) a$data_info_dir <- env_or("FIGURE_DATA_INFO_DIR")
  if (is.null(a$out_dir))       a$out_dir       <- env_or("FIGURE_SASP_UMAP_OUT")

  require_path(a$data_info_dir, "data_info_dir")
  require_outdir(a$out_dir, "out_dir")
  a
}

#' Named colour vector: highlight level accent, every other level background.
#'
#' Returns a character vector named by level. Passing a named vector to
#' DimPlot(cols = ...) maps by name, so a reordered factor cannot swap colours.
named_level_colours <- function(levels_present, highlight, accent, background) {
  if (!highlight %in% levels_present) {
    stop(sprintf(paste0(
      "highlight level %s is not present in the grouping (levels: %s).\n",
      "Refusing to draw: a positional colour vector would paint a different ",
      "population. Pass --highlight with an exact level name."),
      dQuote(highlight), paste(sQuote(levels_present), collapse = ", ")),
      call. = FALSE)
  }
  cols <- stats::setNames(rep(background, length(levels_present)), levels_present)
  cols[[highlight]] <- accent
  cols
}

#' Self-test for named_level_colours(). Run with --self-test.
#'
#' Checks the mapping by name rather than by position: a positional vector such as
#' `c("grey", "<accent>")` only works while the highlight is the second level of a
#' two-level factor.
self_test <- function() {
  accent <- "#6B4778"
  bg <- "grey"
  fails <- 0L
  expect <- function(label, ok) {
    cat(sprintf("%-58s %s\n", label, if (isTRUE(ok)) "PASS" else "FAIL"))
    if (!isTRUE(ok)) fails <<- fails + 1L
  }

  # highlight second, the ordering the old code happened to work in
  cols <- named_level_colours(c("other", "SASP cells"), "SASP cells", accent, bg)
  expect("two levels, highlight second", cols[["SASP cells"]] == accent)
  expect("two levels, other level background", cols[["other"]] == bg)

  # highlight first, the ordering the old code got wrong
  cols <- named_level_colours(c("SASP cells", "other"), "SASP cells", accent, bg)
  expect("two levels, highlight first", cols[["SASP cells"]] == accent)
  expect("two levels, other level background (reordered)", cols[["other"]] == bg)

  # more than two levels
  cols <- named_level_colours(c("a", "b", "SASP cells", "d"), "SASP cells",
                              accent, bg)
  expect("four levels, highlight named level", cols[["SASP cells"]] == accent)
  expect("four levels, every other level background",
         all(cols[c("a", "b", "d")] == bg))

  # an absent highlight must stop the run, not fall back
  err <- tryCatch({
    named_level_colours(c("a", "b"), "SASP cells", accent, bg)
    NULL
  }, error = function(e) e)
  expect("absent highlight level raises an error", !is.null(err))
  expect("error names the missing level",
         !is.null(err) && grepl("SASP cells", conditionMessage(err), fixed = TRUE))
  expect("error lists the levels that do exist",
         !is.null(err) && grepl(sQuote("a"), conditionMessage(err), fixed = TRUE))

  # a named vector is what makes DimPlot map by name
  cols <- named_level_colours(c("a", "SASP cells"), "SASP cells", accent, bg)
  expect("colours are a named vector",
         !is.null(names(cols)) && setequal(names(cols), c("a", "SASP cells")))

  cat("\n", if (fails == 0L) "all assertions passed"
      else sprintf("%d assertion(s) FAILED", fails), "\n", sep = "")
  invisible(fails == 0L)
}

ensure_umap <- function(seu, a) {
  if ("umap" %in% Reductions(seu)) return(seu)
  if (!"pca" %in% Reductions(seu)) {
    seu <- FindVariableFeatures(seu, selection.method = "vst",
                                nfeatures = a$nfeatures, verbose = FALSE)
    seu <- ScaleData(seu, do.scale = FALSE, do.center = FALSE, verbose = FALSE)
    seu <- RunPCA(seu, features = VariableFeatures(seu), verbose = FALSE)
  }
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
  report_settings("umap_sasp_cell_highlight.R", list(
    data_info_dir = a$data_info_dir, out_dir = a$out_dir, organs = organs,
    rds_name = a$rds_name, group_by = a$group_by, highlight = a$highlight,
    highlight_colour = a$highlight_colour, background = a$background,
    recode_group = if (is.null(a$recode_group)) "<none>"
                   else paste(names(a$recode_group), a$recode_group,
                              sep = "=", collapse = ",")))

  drawn <- 0L
  for (organ in organs) {
    info <- read.csv(file.path(a$data_info_dir, paste0(organ, ".csv")))
    rds <- file.path(info$data_path[1], a$rds_name)
    if (!file.exists(rds)) {
      message("  skip ", organ, ": ", a$rds_name, " absent")
      next
    }

    seu <- readRDS(rds)

    if (!is.null(a$recode_group)) {
      g <- as.character(seu$group)
      for (old in names(a$recode_group)) g[g == old] <- a$recode_group[[old]]
      seu$group <- g
      message("  ", organ, ": group recoded")
    }

    if (!a$group_by %in% colnames(seu@meta.data)) {
      message("  skip ", organ, ": no ", a$group_by, " column")
      next
    }
    levels_present <- unique(as.character(seu@meta.data[[a$group_by]]))
    levels_present <- sort(levels_present[!is.na(levels_present)])
    if (a$check_levels) {
      message(sprintf("  %s: %s levels = %s", organ, a$group_by,
                      paste(levels_present, collapse = " | ")))
    }

    # fails loudly instead of falling back to a positional mapping
    cols <- named_level_colours(levels_present, a$highlight,
                                a$highlight_colour, a$background)

    seu <- ensure_umap(seu, a)
    # Layout: <out-dir>/<dataset>/<dataset>_umap_sasp.pdf, matching the other
    # scripts so a glob `<dataset>_*` collects every panel for that dataset.
    organ_dir <- file.path(a$out_dir, organ)
    dir.create(organ_dir, showWarnings = FALSE, recursive = TRUE)
    out <- file.path(organ_dir, paste0(organ, "_umap_sasp.pdf"))
    if (!a$overwrite && file.exists(out)) {
      message("  ", organ, ": exists, skipped (use --overwrite)")
      next
    }

    pdf(out, width = a$width, height = a$height)
    print(DimPlot(seu, reduction = "umap", group.by = a$group_by,
                  cols = cols, order = a$highlight, pt.size = a$pt_size,
                  label = TRUE, repel = TRUE))
    dev.off()
    drawn <- drawn + 1L
    message(sprintf("  %-14s %d cells, %d levels -> %s", organ, ncol(seu),
                    length(levels_present), basename(out)))
  }
  message("[umap_sasp] ", drawn, " panels written to ", a$out_dir)
}

# run only when executed, so the helpers can be sourced for testing
if (sys.nframe() == 0L) main()
