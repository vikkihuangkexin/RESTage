# =============================================================================
# parsers.R -- Turning model replies into a labels vector
#
# The reply is free text. In practice it arrives with markdown emphasis, bullet
# characters, "cluster 12:" prefixes, full-width colons, occasional citation
# URLs, and sometimes the rows in a different order.
#
# Alignment strategy, in priority order:
#   1. Match by the row label the model echoed back. This is the only reliable
#      mode; see prompts.R for why the label is requested.
#   2. If fewer than half the labels can be recovered, fall back to positional
#      mapping but flag it, because that is exactly the case that shifts tables.
# =============================================================================

#' Remove markdown emphasis, bullets, and residual label prefixes.
clean_label_line <- function(x) {
  x <- trimws(as.character(x))
  x <- gsub("\\*\\*|__|`", "", x)
  x <- sub("^[-*\u2022\u00b7>]+\\s*", "", x)
  x <- sub("^(cluster|row|group)\\s*[0-9A-Za-z_.-]*\\s*[:\uff1a\u3001)>.\\-]?\\s*",
           "", x, ignore.case = TRUE)
  x <- sub("^[0-9A-Za-z_.-]+\\s*[:\uff1a\u3001)>.\\-]\\s*", "", x)
  x <- gsub("^[\"'\u201c\u201d]|[\"'\u201c\u201d]$", "", x)
  trimws(x)
}

#' Extract the leading row label from a reply line.
#'
#' Handles "12: T cell", "cluster 12 - T cell", "**10** : B cell",
#' "7\u3001Plasma cell", "13. Mast cell".
#' @return a string, or NA if no label could be isolated
extract_row_label <- function(x) {
  s <- trimws(as.character(x))
  s <- gsub("\\*\\*|__|`", "", s)
  s <- sub("^[-*\u2022\u00b7>]+\\s*", "", s)
  m <- regexec("^(?:cluster[ _]*)?([A-Za-z0-9_.]+?)\\s*[:\uff1a\u3001)>.\\-\u2013\u2014,]",
               s, perl = TRUE, ignore.case = TRUE)
  g <- regmatches(s, m)[[1]]
  if (length(g) < 2 || !nzchar(g[2])) return(NA_character_)
  lbl <- gsub("[:\uff1a\u3001)>.\u2013\u2014,\\-\\s]+$", "", g[2])
  if (!nzchar(lbl)) NA_character_ else trimws(lbl)
}

#' Strip citation noise that some gateways append after the markers.
#'
#' Example: "CCL18 FN1 CCL2 ([pmc.ncbi.nlm.nih.gov](https://pmc...))"
clean_citations <- function(x) {
  s <- as.character(x)
  for (i in 1:4) {
    before <- s
    s <- gsub("\\[[^\\]]*\\]\\([^()]*\\)", "", s, perl = TRUE)          # [t](u)
    s <- gsub("\\([^()]*(?:https?://|\\.(?:org|com|gov|edu|net|io|cn)\\b)[^()]*\\)",
              "", s, perl = TRUE)                                      # (url)
    s <- gsub("https?://\\S+", "", s, perl = TRUE)                     # bare url
    s <- gsub("\\(\\s*\\)", "", s, perl = TRUE)                        # empty ()
    if (identical(s, before)) break
  }
  trimws(gsub("[[:space:]]{2,}", " ", s))
}

#' Split "<label> | <markers>".
#' @return list(label=, markers=)
split_label_markers <- function(x) {
  s <- clean_citations(trimws(as.character(x)))
  if (grepl("|", s, fixed = TRUE)) {
    parts <- trimws(strsplit(s, "|", fixed = TRUE)[[1]])
    mk <- if (length(parts) >= 2) paste(parts[-1], collapse = "|") else NA_character_
    if (!is.na(mk)) mk <- trimws(clean_citations(gsub("\\s*,\\s*", ",", mk)))
    return(list(label = trimws(parts[1]), markers = mk))
  }
  list(label = s, markers = NA_character_)
}

#' Choose the primary label from a possibly multi-label answer.
#'
#' "Naive B cell; ILC" -> primary "Naive B cell".
#' When a vocabulary is supplied, only vocabulary members are kept; if none
#' match, the raw string is retained so the caller can see the drift.
pick_primary_label <- function(x, vocab = NULL) {
  x <- split_label_markers(x)$label
  parts <- trimws(strsplit(as.character(x), ";", fixed = TRUE)[[1]])
  parts <- parts[nzchar(parts)]
  if (!length(parts)) return(list(primary = NA_character_, all = character(0)))
  if (!is.null(vocab) && length(vocab)) {
    hit <- parts[parts %in% vocab]
    if (length(hit)) parts <- hit
  }
  list(primary = parts[1], all = parts)
}

#' Parse a reply into a labels vector aligned to `expected`.
#'
#' @param txt      raw reply text
#' @param expected character vector of row labels, in the intended order
#' @param min_frac minimum fraction of labels that must be recovered before the
#'                 label-matched result is accepted
#' @return list(labels=, mode=, n_matched=, matched=) where mode is
#'         "label" | "position" | "failed"
parse_reply <- function(txt, expected, min_frac = 0.5) {
  expected <- as.character(expected)
  n <- length(expected)
  empty <- list(labels = rep(NA_character_, n), mode = "failed",
                n_matched = 0L, matched = rep(FALSE, n))

  lines <- strsplit(as.character(txt), "\n", fixed = TRUE)[[1]]
  lines <- trimws(lines)
  lines <- lines[nzchar(lines)]
  if (!length(lines)) return(empty)

  ## --- 1) label-matched alignment -----------------------------------------
  labels <- vapply(lines, extract_row_label, character(1), USE.NAMES = FALSE)
  keep <- !is.na(labels) & labels %in% expected
  if (any(keep)) {
    lab_k <- labels[keep]
    ln_k  <- lines[keep]
    dup <- duplicated(lab_k)
    lab_k <- lab_k[!dup]; ln_k <- ln_k[!dup]

    out <- rep(NA_character_, n)
    matched <- rep(FALSE, n)
    for (i in seq_along(lab_k)) {
      j <- match(lab_k[i], expected)
      if (!is.na(j)) {
        out[j] <- clean_label_line(ln_k[i])
        matched[j] <- TRUE
      }
    }
    if (sum(matched) >= max(1, ceiling(n * min_frac))) {
      return(list(labels = out, mode = "label",
                  n_matched = sum(matched), matched = matched))
    }
  }

  ## --- 2) positional fallback ---------------------------------------------
  cleaned <- clean_label_line(lines)
  cleaned <- cleaned[nzchar(cleaned)]
  if (length(cleaned) >= n) {
    return(list(labels = cleaned[seq_len(n)], mode = "position",
                n_matched = n, matched = rep(TRUE, n)))
  }

  empty
}

#' Parse a reply and return the full structured result.
#'
#' @return data.frame with columns: row_label, label, raw, supporting_markers
parse_reply_table <- function(txt, expected) {
  pr <- parse_reply(txt, expected)
  raw <- pr$labels
  label <- vapply(raw, function(z) {
    if (is.na(z)) NA_character_ else pick_primary_label(z)$primary
  }, character(1))
  markers <- vapply(raw, function(z) {
    if (is.na(z)) NA_character_ else split_label_markers(z)$markers
  }, character(1))

  data.frame(
    row_label          = as.character(expected),
    label              = label,
    supporting_markers = markers,
    raw                = raw,
    matched            = pr$matched,
    parse_mode         = pr$mode,
    stringsAsFactors   = FALSE
  )
}
