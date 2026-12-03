# ============================================================
#  gptcelltype_immune.R - Immune-cell subtype annotation
#
#  Extends the original GPTCelltype prompt to:
#    - explicitly request immune-cell subtypes;
#    - support newer models such as GPT-5/6 (see llm_api.R for parameter handling);
#    - support custom API base_url values; and
#    - return cluster names with labels for direct mapping back to Seurat objects.
# ============================================================

# ---------- Prompt construction ----------

#' Build an immune-subgroup annotation prompt.
#' @param input Named list or character vector; each entry contains comma-separated marker genes.
#' @param tissuename Tissue name, for example, human liver.
#' @param allowed_labels Optional output vocabulary, used to align with existing annotation levels.
#' @param lineage_hint Optional lineage-specific subgroup marker reference, built by build_lineage_hint().
#' @param report_markers Whether to ask the model to report supporting markers for review.
build_immune_prompt <- function(input, tissuename = NULL, allowed_labels = NULL,
                                lineage_hint = NULL, report_markers = FALSE) {
  vocab <- if (!is.null(allowed_labels) && length(allowed_labels) > 0) {
    paste0("Choose the name strictly from this vocabulary: ",
           paste(allowed_labels, collapse = "; "), ". ")
  } else {
    ""
  }
  sub_level <- paste0(
    "Prefer the most specific subtype that the markers actually support ",
    "(for example CD56dim NK cell instead of NK cell; M2 macrophage instead of macrophage; ",
    "exhausted CD8+ T cell instead of T cell). ",
    "If the markers are not sufficient for a subtype, give the lineage-level name. "
  )
  hint <- if (!is.null(lineage_hint) && nzchar(lineage_hint)) lineage_hint else ""
  fmt <- if (isTRUE(report_markers)) {
    paste0("For each row, answer exactly as \"<row label>: <cell subtype> | <markers from ",
           "that row that support the call, comma separated>\". ")
  } else {
    paste0("For each row, answer exactly as \"<row label>: <cell subtype>\". ")
  }
  # Require the model to return each row label: it may reorder similar cell types.
  # Matching by position alone can shift all marker-to-cluster assignments.
  fmt <- paste0(fmt, "Copy the row label verbatim before the colon so each answer ",
                "can be matched to its row. Do not reorder the rows. ")
  head <- paste0(
    "Identify the cell subtypes of ", tissuename, " cells ",
    "using the following markers separately for each\n row. ",
    fmt, sub_level, vocab, hint, "\n"
  )
  paste0(head, paste0(names(input), ":", unlist(input), collapse = "\n"))
}

# ---------- Marker selection ----------

#' Filter non-coding/antisense transcripts and select specific markers per cluster.
#' Seurat's default p-value ranking can be dominated by lncRNAs, antisense
#' transcripts, and noise genes from small clusters. This function filters
#' non-coding genes, prefers high pct.1 and low pct.2, then ranks by avg_log2FC.
#'
#' @param expr_mean Optional named vector of global mean expression. When supplied,
#'                  use it to avoid markers with near-zero expression and inflated fold changes.
#' @param min_expr Minimum mean expression within a cluster. avg_log2FC ranking can
#'                  favor low-expression artifacts; use within-cluster means so
#'                  low-abundance genes with real cluster signal are retained.
select_top_markers <- function(df, topn = 10, min_pct1 = 0.30, min_fold = 1.0,
                               expr_mean = NULL, min_expr = 0.25) {
  df <- df[df$avg_log2FC > 0, , drop = FALSE]
  df <- df[!is.na(df$gene) & nzchar(as.character(df$gene)), , drop = FALSE]
  g <- as.character(df$gene)
  noncoding <- grepl("^(LINC|LOC[0-9]|AC[0-9]|AL[0-9]|AP[0-9]|RP[0-9]|RP11|CTD-|CTC-)", g) |
    grepl("-(AS|DT|IT)[0-9]*$", g) |
    grepl("\\.(\\d+|\\d+\\-\\w+)$", g) |
    grepl("^MTRNR|^MT-|^RPL|^RPS|^HB[ABDMGQZ]", g)
  keep <- !noncoding
  if (sum(keep) == 0) keep <- rep(TRUE, nrow(df))
  df <- df[keep, , drop = FALSE]
  if (!is.null(df$p_val_adj)) df <- df[is.na(df$p_val_adj) | df$p_val_adj < 0.05, , drop = FALSE]
  if (nrow(df) == 0) return(df)

  # Prefer genes expressed in many cells and elevated relative to other clusters.
  strict <- df$pct.1 >= 0.5 & (df$pct.1 - df$pct.2) >= 0.1
  if (sum(strict) >= 5) df <- df[strict, , drop = FALSE]

  # Apply an absolute expression floor, preferring the cluster mean attached by annotate_clusters().
  if ("mean_in_cluster" %in% colnames(df)) {
    df <- df[!is.na(df$mean_in_cluster) & df$mean_in_cluster >= min_expr, , drop = FALSE]
    if (nrow(df) == 0) return(df)
  } else if (!is.null(expr_mean)) {
    em <- expr_mean[as.character(df$gene)]
    df <- df[!is.na(em) & em >= min_expr, , drop = FALSE]
    if (nrow(df) == 0) return(df)
  }

  df <- df[order(df$cluster, -df$avg_log2FC, -df$pct.1), , drop = FALSE]
  cl <- as.character(df$cluster)
  idx <- unlist(lapply(split(seq_len(nrow(df)), cl), function(i) head(i, topn)),
                use.names = FALSE)
  df[idx, , drop = FALSE]
}



clean_celltype_line <- function(x) {
  x <- trimws(as.character(x))
  x <- gsub("\\*\\*|__|`", "", x)                    # Remove Markdown emphasis.
  x <- sub("^[-*•·>]+\\s*", "", x)                   # Remove list bullets.
  x <- sub("^(cluster|row)\\s*[0-9A-Za-z_.-]*\\s*[:：、)>.-]?\\s*", "", x,
           ignore.case = TRUE)                        # Remove prefixes such as "cluster 12:", "12)", or "12.".
  x <- sub("^[0-9A-Za-z_.-]+\\s*[:：、)>.-]\\s*", "", x)  # Remove a remaining bare label prefix.
  x <- gsub("^[\"'`]|[\"'`]$", "", x)
  trimws(x)
}

#' Extract the row label (cluster ID) at the start of a line.
#' "12: T cell" / "cluster 12 - T cell" / "**10** : F" / "7、Plasma" / "13. Mast"
#' Return the matching cluster ID, or NA when no label is present.
extract_row_label <- function(x) {
  s <- trimws(as.character(x))
  s <- gsub("\\*\\*|__|`", "", s)
  s <- sub("^[-*•·>]+\\s*", "", s)
  # Match a label lazily until a delimiter (colon, parenthesis, punctuation, dash, or comma).
  m <- regexec("^(?:cluster[ _]*)?([A-Za-z0-9_.]+?)\\s*[:：、)>.\\-–—,]",
               s, perl = TRUE, ignore.case = TRUE)
  g <- regmatches(s, m)[[1]]
  if (length(g) < 2 || !nzchar(g[2])) return(NA_character_)
  lbl <- gsub("[:：、)>.\\-–—,\\s]+$", "", g[2])
  if (!nzchar(lbl)) NA_character_ else trimws(lbl)
}

#' Parse the model response.
#'
#' Key requirement: **align by row label, not by position**.
#' Models may reorder similar cell types, so positional matching can assign
#' markers to the wrong clusters.
#'
#' @param txt        Model response text.
#' @param n_expected Expected number of rows.
#' @param expected   Expected row labels (for example, cluster names); when provided, align strictly by label.
#' @return Character vector of length n_expected, ordered as expected; NULL on failure.
parse_celltype_response <- function(txt, n_expected, expected = NULL) {
  lines <- strsplit(as.character(txt), "\n", fixed = TRUE)[[1]]
  lines <- trimws(lines)
  lines <- lines[nzchar(lines)]
  # Drop obvious headers and explanatory lines that do not look like answers.
  if (length(lines) == 0) return(NULL)

  if (!is.null(expected) && length(expected) > 0) {
    labels <- vapply(lines, extract_row_label, character(1), USE.NAMES = FALSE)
    keep <- !is.na(labels) & labels %in% as.character(expected)
    if (any(keep)) {
      labels <- labels[keep]
      lines  <- lines[keep]
      # Keep only the first occurrence of a duplicate label.
      dup <- duplicated(labels)
      labels <- labels[!dup]; lines <- lines[!dup]
      out <- rep(NA_character_, length(expected))
      names(out) <- as.character(expected)
      out[labels] <- clean_celltype_line(lines)
      # Allow some missing rows, but retry if fewer than half can be parsed.
      if (sum(!is.na(out)) >= max(1, ceiling(length(expected) * 0.5))) {
        return(unname(out))
      }
    }
    # If the model omitted labels, fall back to positional matching for compatibility.
    if (length(lines) < n_expected) return(NULL)
    cleaned <- clean_celltype_line(lines)
    cleaned <- cleaned[nzchar(cleaned)]
    if (length(cleaned) < n_expected) return(NULL)
    return(cleaned[seq_len(n_expected)])
  }

  cleaned <- clean_celltype_line(lines)
  cleaned <- cleaned[nzchar(cleaned)]
  if (length(cleaned) < n_expected) return(NULL)
  cleaned[seq_len(n_expected)]
}

#' Remove citation links and parenthetical notes from model responses.
#'
#' Models may append source links after markers, for example:
#'   "CCL18 FN1 MCEMP1 CCL2 CLEC5A ([pmc.ncbi.nlm.nih.gov](https://pmc...))"
#' These URLs would pollute supporting_markers and interfere with marker review.
clean_citation_noise <- function(x) {
  s <- as.character(x)
  # Iteratively remove nested Markdown links and surrounding parentheses.
  for (i in 1:4) {
    before <- s
    s <- gsub("\\[[^\\]]*\\]\\([^()]*\\)", "", s, perl = TRUE)   # [text](url)
    s <- gsub("\\([^()]*(?:https?://|\\.(?:org|com|gov|edu|net|cn|io)\\b)[^()]*\\)",
              "", s, perl = TRUE)                                # Parentheses containing a domain.
    s <- gsub("https?://\\S+", "", s, perl = TRUE)               # Bare URL.
    s <- gsub("\\(\\s*\\)", "", s, perl = TRUE)                  # Empty parentheses.
    if (identical(s, before)) break
  }
  s <- gsub("[[:space:]]{2,}", " ", s)
  trimws(s)
}

#' Split the "<cell subtype> | <markers>" format.
#' @return list(subtype=, markers=)
split_subtype_markers <- function(x) {
  s <- clean_citation_noise(trimws(as.character(x)))
  if (grepl("|", s, fixed = TRUE)) {
    parts <- trimws(strsplit(s, "|", fixed = TRUE)[[1]])
    mk <- if (length(parts) >= 2) paste(parts[-1], collapse = "|") else NA_character_
    if (!is.na(mk)) mk <- trimws(clean_citation_noise(gsub("\\s*,\\s*", ",", mk)))
    return(list(subtype = trimws(parts[1]), markers = mk))
  }
  list(subtype = s, markers = NA_character_)
}

#' Select the primary label (first) from a possibly multi-label string and return all candidates.
#' "Naive B cell; ILC" -> primary="Naive B cell", all=c("Naive B cell","ILC")
pick_single_label <- function(x, vocab = NULL) {
  x <- split_subtype_markers(x)$subtype
  parts <- trimws(strsplit(as.character(x), ";", fixed = TRUE)[[1]])
  parts <- parts[nzchar(parts)]
  if (length(parts) == 0) return(list(primary = NA_character_, all = character(0)))
  if (!is.null(vocab) && length(vocab) > 0) {
    # Keep vocabulary matches when available; otherwise preserve labels for manual review.
    hit <- parts[parts %in% vocab]
    if (length(hit) > 0) parts <- hit
  }
  list(primary = parts[1], all = parts)
}

# ---------- Main function ----------

#' Annotate immune-cell subgroups with a GPT model.
#'
#' @param input FindAllMarkers() data frame, named list, or named character vector.
#' @param tissuename Tissue name; providing it may improve specificity.
#' @param model Model name; defaults to the configured model.
#' @param topgenenumber Number of top markers per cluster.
#' @param chunk_size Number of clusters per request.
#' @param cfg Value returned by get_api_config().
#' @param project_dir Project root used to read config/api.env.
#' @param verbose Whether to print progress.
#' @return Named character vector with cluster names and cell-subtype labels.
gptcelltype_immune <- function(input, tissuename = NULL, model = NULL,
                               topgenenumber = 10, chunk_size = NULL,
                               cfg = NULL, project_dir = ".",
                               allowed_labels = NULL,
                               lineage_hint = NULL,
                               report_markers = FALSE,
                               expr_mean = NULL, min_expr = 0.25,
                               return_prompt = FALSE, verbose = TRUE) {
  if (is.null(cfg)) cfg <- get_api_config(project_dir)
  if (is.null(model)) model <- cfg$model
  if (is.null(chunk_size)) chunk_size <- cfg$chunk_size

  # Normalize input to a named vector.
  if (is.list(input) && !is.data.frame(input)) {
    input <- vapply(input, function(x) paste(x, collapse = ","), character(1))
  } else if (is.data.frame(input)) {
    df <- select_top_markers(input, topn = topgenenumber,
                             expr_mean = expr_mean, min_expr = min_expr)
    if (nrow(df) == 0) stop("FindAllMarkers output contains no usable positive markers.")
    input <- tapply(df$gene, as.character(df$cluster), function(g) {
      paste(head(unique(g), topgenenumber), collapse = ",")
    })
    input <- input[!is.na(input) & nzchar(input)]
  } else if (is.character(input)) {
    if (is.null(names(input))) stop("Character-vector input must have cluster names.")
  } else {
    stop("Unsupported input type: provide a FindAllMarkers data frame, list, or named character vector.")
  }

  if (any(!nzchar(input))) {
    warning("Some clusters have no marker genes and will be labeled Unknown.")
  }

  clusters <- names(input)
  if (return_prompt) {
    return(build_immune_prompt(input, tissuename, allowed_labels,
                               lineage_hint = lineage_hint,
                               report_markers = report_markers))
  }

  # Mock mode: skip API calls and return placeholder annotations.
  if (isTRUE(cfg$mock)) {
    res <- paste0("Mock immune subtype ", clusters)
    names(res) <- clusters
    if (verbose) message("  [mock] Skipping API call and returning placeholder labels.")
    return(res)
  }
  # Send requests in chunks while preserving cluster order.
  idx <- split(seq_along(clusters), ceiling(seq_along(clusters) / chunk_size))
  res <- character(length(clusters)); names(res) <- clusters

  for (k in seq_along(idx)) {
    ii <- idx[[k]]
    sub_input <- input[ii]
    prompt <- build_immune_prompt(sub_input, tissuename, allowed_labels,
                                  lineage_hint = lineage_hint,
                                  report_markers = report_markers)
    ans <- NULL
    for (try_i in seq_len(3)) {
      out <- llm_chat(
        messages = list(list(role = "user", content = prompt)),
        cfg = cfg, model = model,
        max_tokens = max(1024, 80 * length(ii) + 512),
        temperature = 0, quiet = !verbose
      )
      ans <- parse_celltype_response(out$content, length(ii), expected = clusters[ii])
      if (!is.null(ans)) break
      if (verbose) message("  Response row count does not match the cluster count; retrying...")
      Sys.sleep(1)
    }
    if (is.null(ans)) {
      warning("Could not parse chunk ", k, "; labeling its clusters Unknown.")
      ans <- rep("Unknown", length(ii))
    }
    res[ii] <- ans
  }

  # Apply fallback cleanup.
  res[!nzchar(res)] <- "Unknown"
  # Select one primary label while retaining the raw response for review.
  parsed <- lapply(res, pick_single_label, vocab = allowed_labels)
  raw_res <- res
  res <- vapply(parsed, function(z) z$primary, character(1))
  attr(res, "raw_labels") <- raw_res
  attr(res, "all_candidates") <- lapply(parsed, function(z) z$all)
  # Store the markers reported by the model.
  attr(res, "supporting_markers") <- vapply(raw_res, function(z) {
    m <- split_subtype_markers(z)$markers
    if (is.na(m)) NA_character_ else m
  }, character(1))
  res
}

#' Return a prompt for offline inspection or manual review without using the API.
show_immune_prompt <- function(markers, tissuename = NULL, topgenenumber = 10,
                               allowed_labels = NULL, lineage_hint = NULL,
                               report_markers = FALSE) {
  gptcelltype_immune(markers, tissuename = tissuename,
                     topgenenumber = topgenenumber,
                     allowed_labels = allowed_labels,
                     lineage_hint = lineage_hint,
                     report_markers = report_markers,
                     return_prompt = TRUE)
}
