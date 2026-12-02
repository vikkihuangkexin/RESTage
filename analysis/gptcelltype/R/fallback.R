# =============================================================================
# fallback.R -- Non-LLM labelling paths
#
# Every analysis that depends on a remote model needs an escape hatch: reviewers
# ask for reproducibility, and some clusters are simply better decided by a
# human looking at a dot plot.
#
# Three strategies are provided:
#
#   manual      -- read a cluster -> label table produced by hand
#   marker_rule -- assign the label whose marker set scores highest in the
#                  cluster, with explicit thresholds and a runner-up margin
#   none        -- leave everything unlabelled (useful for a dry run)
#
# All three return the same structure as the LLM path so downstream code does
# not branch on provenance.
# =============================================================================

#' Read a manual cluster -> label assignment table.
#'
#' @param path        CSV/TSV with a cluster column and a label column.
#' @param cluster_col name of the cluster column
#' @param label_col   name of the label column
#' @return data.frame(row_label, label, supporting_markers, raw, matched,
#'                    parse_mode)
manual_labels <- function(path, cluster_col = "cluster", label_col = "label") {
  if (!file.exists(path)) stop("manual label file not found: ", path)
  sep <- if (grepl("\\.csv$", path, ignore.case = TRUE)) "," else "\t"
  df <- utils::read.table(path, sep = sep, header = TRUE,
                          stringsAsFactors = FALSE, comment.char = "",
                          quote = "\"", fill = TRUE)
  if (!all(c(cluster_col, label_col) %in% names(df))) {
    stop("manual label file needs columns '", cluster_col, "' and '",
         label_col, "'")
  }
  out <- data.frame(
    row_label          = as.character(df[[cluster_col]]),
    label              = normalise_label(df[[label_col]]),
    supporting_markers = NA_character_,
    raw                = as.character(df[[label_col]]),
    matched            = TRUE,
    parse_mode         = "manual",
    stringsAsFactors   = FALSE
  )
  out
}

#' Score clusters against a marker signature table.
#'
#' Score for label L in cluster C is the mean, over the markers of L, of the
#' fraction of cells in C that detect the marker. Using a detection fraction
#' rather than a mean count keeps the score comparable between sparse and dense
#' matrices.
#'
#' @param expr       genes x cells matrix (counts or normalised); only the genes
#'                   present in `signatures` are used
#' @param clusters   character vector, one entry per cell
#' @param signatures named list: label -> character vector of markers
#' @param min_detect minimum detection fraction for a marker to count
#' @return list(scores = clusters x labels matrix, best = data.frame)
score_clusters <- function(expr, clusters, signatures, min_detect = 0.10) {
  clusters <- as.character(clusters)
  genes <- rownames(expr)
  keep <- intersect(unique(unlist(signatures)), genes)
  if (!length(keep)) stop("none of the signature genes are present in the matrix")

  sub <- as.matrix(expr[keep, , drop = FALSE])
  ## Binarise so that the score is a pure detection fraction.
  sub <- (sub > 0) * 1

  cl_levels <- sort(unique(clusters))
  lab_levels <- names(signatures)

  frac <- vapply(cl_levels, function(cl) {
    cols <- which(clusters == cl)
    if (!length(cols)) return(rep(NA_real_, length(keep)))
    rowMeans(sub[, cols, drop = FALSE], na.rm = TRUE)
  }, numeric(length(keep)))
  if (is.null(dim(frac))) frac <- matrix(frac, nrow = length(keep))
  rownames(frac) <- keep
  colnames(frac) <- cl_levels

  scores <- matrix(NA_real_, nrow = length(cl_levels), ncol = length(lab_levels),
                   dimnames = list(cl_levels, lab_levels))
  for (L in lab_levels) {
    g <- intersect(signatures[[L]], keep)
    if (!length(g)) next
    m <- frac[g, , drop = FALSE]

    ## Score = mean detection fraction across the label's markers, as described
    ## above. Averaging a binarised "detected in >= min_detect of cells" flag
    ## made the score saturate at 1 for any gene with more than min_detect
    ## detection, which is most genes in a sparse matrix, so every cluster
    ## scored 1 for every label.
    s <- colMeans(m, na.rm = TRUE)
    s[!is.finite(s)] <- NA_real_

    ## A label none of whose markers reach the detection floor is not supported
    ## by the data, whatever the arithmetic says.
    unsupported <- apply(m, 2, function(v) {
      all(!is.finite(v) | v < min_detect)
    })
    s[unsupported] <- 0

    scores[, L] <- s
  }
  list(scores = scores)
}

#' Assign labels from marker scores with explicit decision rules.
#'
#' @param scores      clusters x labels matrix from `score_clusters()`
#' @param min_score   minimum score for the winning label
#' @param min_margin  required gap between the winner and the runner-up;
#'                    below this the cluster is labelled `ambiguous_label`
#' @param ambiguous_label label used when the evidence is not decisive
#' @return data.frame(row_label, label, supporting_markers, raw, matched,
#'                    parse_mode, score, runner_up, margin)
marker_rule_labels <- function(scores, min_score = 0.30, min_margin = 0.10,
                               ambiguous_label = "Unassigned") {
  cl <- rownames(scores)
  out <- lapply(cl, function(c1) {
    ## `scores[c1, ]` on a one-column matrix drops to an unnamed scalar, which
    ## silently turned every label into NA/NULL for single-label vocabularies.
    v <- as.numeric(scores[c1, ])
    names(v) <- colnames(scores)
    v <- v[!is.na(v)]
    if (!length(v)) {
      return(data.frame(row_label = c1, label = ambiguous_label,
                        supporting_markers = NA_character_, raw = NA_character_,
                        matched = FALSE, parse_mode = "marker_rule",
                        score = NA_real_, runner_up = NA_character_,
                        margin = NA_real_, stringsAsFactors = FALSE))
    }
    o <- order(-v)
    best <- names(v)[o[1]]
    best_s <- unname(v[o[1]])

    ## Break near-ties in favour of the most specific label. A pan-lineage
    ## marker set (e.g. "T cell" = CD3D/CD3E/CD2) scores just as high in a
    ## CD4+ T cell as the subtype's own markers do, so a plain argmax always
    ## returns the generic label. The prompt asks the model to prefer the most
    ## specific subtype, and the rule should behave the same way.
    tied <- names(v)[v >= best_s - min_margin]
    if (length(tied) > 1L) {
      is_generic <- vapply(tied, function(a) {
        any(vapply(tied, function(b) {
          a != b && grepl(a, b, fixed = TRUE)
        }, logical(1)))
      }, logical(1))
      refined <- tied[!is_generic]
      if (length(refined) == 1L) {
        best <- refined
        best_s <- unname(v[refined])
      }
    }

    ## The runner-up is the strongest label that is not merely a generic parent
    ## of the winner: a CD4+ T cell *is* a T cell, so the parent is not a
    ## competing call and must not eat into the margin.
    others <- setdiff(names(v), best)
    if (length(others)) {
      parent <- vapply(others, function(a) grepl(a, best, fixed = TRUE),
                       logical(1))
      others <- others[!parent]
    }
    if (length(others)) {
      run <- others[which.max(v[others])]
      run_s <- unname(v[run])
    } else {
      run <- NA_character_
      run_s <- 0
    }

    ok <- best_s >= min_score && (best_s - run_s) >= min_margin
    data.frame(row_label = c1,
               label = if (ok) best else ambiguous_label,
               supporting_markers = NA_character_,
               raw = sprintf("%s=%.3f;%s=%.3f", best, best_s,
                             ifelse(is.na(run), "NA", run), run_s),
               matched = ok, parse_mode = "marker_rule",
               score = best_s, runner_up = run,
               margin = best_s - run_s, stringsAsFactors = FALSE)
  })
  do.call(rbind, out)
}

#' Convenience dispatcher used by the annotation driver.
#'
#' Each fallback strategy takes a different set of options, so the arguments are
#' routed explicitly rather than forwarded through `...`: doing that previously
#' handed `cluster_col`/`label_col` to `marker_rule_labels()`, which does not
#' accept them.
#'
#' @param mode   "llm" | "manual" | "marker_rule" | "none"
#' @param rows   row labels (clusters) that need a label
#' @param path   manual label table; required for `mode = "manual"`
#' @param expr   genes x cells matrix; required for `mode = "marker_rule"`
#' @param clusters per-cell cluster vector; required for `mode = "marker_rule"`
#' @param signatures named list label -> markers; required for `marker_rule`
#' @param ambiguous_label label used when the evidence is not decisive
#' @param cluster_col,label_col column names inside the manual label table
#' @param min_score,min_margin decision thresholds for `marker_rule`
#' @return a label table with the standard columns
make_fallback_table <- function(mode, rows, path = NULL, expr = NULL,
                                clusters = NULL, signatures = NULL,
                                ambiguous_label = "Unassigned",
                                cluster_col = "cluster", label_col = "label",
                                min_score = 0.30, min_margin = 0.10) {
  mode <- match.arg(mode, c("llm", "manual", "marker_rule", "none"))

  if (mode == "manual") {
    if (is.null(path)) stop("manual mode needs a label table path")
    tb <- manual_labels(path, cluster_col = cluster_col, label_col = label_col)
    ## Re-index to the rows the LLM path would have handled.
    idx <- match(as.character(rows), tb$row_label)
    tb <- tb[idx, , drop = FALSE]
    tb$row_label <- as.character(rows)
    return(tb)
  }

  if (mode == "marker_rule") {
    if (is.null(expr) || is.null(clusters) || is.null(signatures)) {
      ## Say which of the three is missing and why the common case happens:
      ## input.mode = "markers" carries no expression matrix, so marker_rule
      ## cannot score anything there.
      absent <- c(if (is.null(expr))       "an expression matrix",
                  if (is.null(clusters))   "per-cell cluster assignments",
                  if (is.null(signatures)) "marker_signatures for the block")
      stop("marker_rule needs ", paste(absent, collapse = ", "),
           ". It scores clusters from expression, so it requires ",
           "input.mode = \"rds\"; input.mode = \"markers\" supplies neither ",
           "expression nor clusters. Use --fallback manual or llm with a marker ",
           "table, or switch to an rds input.")
    }
    sc <- score_clusters(expr, clusters, signatures)
    tb <- marker_rule_labels(sc$scores, min_score = min_score,
                             min_margin = min_margin,
                             ambiguous_label = ambiguous_label)
    idx <- match(as.character(rows), tb$row_label)
    tb <- tb[idx, , drop = FALSE]
    tb$row_label <- as.character(rows)
    return(tb)
  }

  ## "none" -- everything unlabelled
  data.frame(row_label = as.character(rows), label = NA_character_,
             supporting_markers = NA_character_, raw = NA_character_,
             matched = FALSE, parse_mode = mode, stringsAsFactors = FALSE)
}
