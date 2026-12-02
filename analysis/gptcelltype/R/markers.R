# =============================================================================
# markers.R -- Marker filtering and per-cluster marker selection
#
# Seurat's FindAllMarkers sorts by p-value, which is frequently dominated by
# long non-coding / antisense transcripts and by noise genes from small
# clusters. The functions here filter those out first, then prefer genes that
# are broadly detected inside the cluster and comparatively depleted outside
# it, and only then rank by effect size.
# =============================================================================

#' Patterns that identify features we do not want to send to the model.
#'
#' Kept as a single exported vector so a caller can extend it without editing
#' this file:
#'   options(gptcelltype.exclude_patterns = c(getOption(...), "^MYGENE$"))
#' @export
default_exclude_patterns <- function() {
  c(
    # long intergenic / unplaced / clone-based identifiers
    "^LINC", "^LOC[0-9]", "^AC[0-9]", "^AL[0-9]", "^AP[0-9]",
    "^RP[0-9]", "^RP11", "^CTD-", "^CTC-", "^KB-",
    # antisense / divergent / intronic
    "-(AS|DT|IT)[0-9]*$",
    # Ensembl-style suffixed duplicates
    "\\.(\\d+|\\d+-\\w+)$",
    # mitochondrial, ribosomal, haemoglobin
    "^MTRNR", "^MT-", "^RPL", "^RPS", "^HB[ABDMGQZ]",
    # immunoglobulin segments
    "^IG[HKL][VDJC]"
  )
}

#' Filter a marker table down to features worth prompting with.
#'
#' @param df        data.frame with at least `gene`; ideally also
#'                  `avg_log2FC`, `pct.1`, `pct.2`, `p_val_adj`, `cluster`.
#' @param min_fold  Minimum avg_log2FC.
#' @param min_pct1  Minimum detection rate inside the cluster.
#' @param min_delta Minimum pct.1 - pct.2 (specificity).
#' @param alpha     Adjusted p-value cut-off; ignored if the column is absent.
#' @param exclude   Regex vector of features to drop. Defaults to
#'                  `default_exclude_patterns()`.
filter_marker_table <- function(df,
                                min_fold = 0.5,
                                min_pct1 = 0.30,
                                min_delta = 0.10,
                                alpha = 0.05,
                                exclude = default_exclude_patterns()) {
  df <- as.data.frame(df, stringsAsFactors = FALSE)
  if (!nrow(df)) return(df)
  if (!"gene" %in% names(df)) stop("marker table needs a 'gene' column")

  g <- as.character(df$gene)

  keep <- !is.na(g) & nzchar(g)
  if (length(exclude)) {
    pat <- paste(exclude, collapse = "|")
    keep <- keep & !grepl(pat, g)
  }
  if ("avg_log2FC" %in% names(df)) {
    keep <- keep & !is.na(df$avg_log2FC) & df$avg_log2FC > min_fold
  }
  if ("p_val_adj" %in% names(df) && alpha > 0) {
    keep <- keep & (is.na(df$p_val_adj) | df$p_val_adj < alpha)
  }
  df <- df[keep, , drop = FALSE]
  if (!nrow(df)) return(df)

  ## Prefer genes detected in most cells of the cluster and clearly enriched
  ## relative to the rest. Only apply when enough genes survive, otherwise we
  ## would empty out small or low-quality clusters.
  if (all(c("pct.1", "pct.2") %in% names(df))) {
    strict <- !is.na(df$pct.1) & !is.na(df$pct.2) &
      df$pct.1 >= min_pct1 & (df$pct.1 - df$pct.2) >= min_delta
    if (sum(strict) >= 5) df <- df[strict, , drop = FALSE]
  }
  df
}

#' Select the top `topn` markers per cluster.
#'
#' @param df   marker table (see `filter_marker_table`)
#' @param topn markers kept per cluster
#' @param cluster_col name of the cluster column
#' @return filtered data.frame, ordered by cluster and decreasing effect size
select_top_markers <- function(df, topn = 10, cluster_col = "cluster",
                               min_fold = 0.5, min_pct1 = 0.30,
                               min_delta = 0.10, alpha = 0.05,
                               exclude = default_exclude_patterns()) {
  df <- filter_marker_table(df, min_fold = min_fold, min_pct1 = min_pct1,
                            min_delta = min_delta, alpha = alpha,
                            exclude = exclude)
  if (!nrow(df) || !cluster_col %in% names(df)) return(df)

  ## Rank: effect size first, then breadth of detection.
  ## Build the ordering keys as vectors and hand them to do.call(order, ...):
  ## parse(text = "a, b") is a syntax error at top level, so the previous
  ## string-based approach failed for any table with more than one rank column.
  ord_keys <- list(df[[cluster_col]])
  if ("avg_log2FC" %in% names(df)) ord_keys <- c(ord_keys, list(-df$avg_log2FC))
  if ("pct.1" %in% names(df))      ord_keys <- c(ord_keys, list(-df$pct.1))
  if (length(ord_keys) > 1L) {
    df <- df[do.call(order, ord_keys), , drop = FALSE]
  } else {
    df <- df[order(df[[cluster_col]]), , drop = FALSE]
  }
  idx <- unlist(lapply(split(seq_len(nrow(df)), as.character(df[[cluster_col]])),
                       function(i) head(i, topn)), use.names = FALSE)
  df[idx, , drop = FALSE]
}

#' Collapse a marker table into a named character vector of comma-joined genes.
#'
#' @param df  output of `select_top_markers()`
#' @param topn genes per cluster
#' @return named character vector: names are clusters, values are "G1,G2,..."
markers_to_vector <- function(df, topn = 10, cluster_col = "cluster") {
  if (!nrow(df)) return(stats::setNames(character(0), character(0)))
  spl <- split(as.character(df$gene), as.character(df[[cluster_col]]))
  v <- vapply(spl, function(g) {
    g <- unique(g[!is.na(g) & nzchar(g)])
    paste(head(g, topn), collapse = ",")
  }, character(1))
  v[nzchar(v)]
}

#' Build a marker vector straight from a "gene list per cluster" table.
#'
#' Convenience for callers who already computed markers elsewhere (for example
#' a CSV with columns `cluster, gene`).
markers_from_table <- function(df, cluster_col = "cluster", gene_col = "gene",
                               topn = 10) {
  df <- as.data.frame(df, stringsAsFactors = FALSE)
  if (!all(c(cluster_col, gene_col) %in% names(df))) {
    stop("table needs columns '", cluster_col, "' and '", gene_col, "'")
  }
  keep <- !is.na(df[[gene_col]]) & nzchar(as.character(df[[gene_col]]))
  df <- df[keep, , drop = FALSE]
  markers_to_vector(df, topn = topn, cluster_col = cluster_col)
}
