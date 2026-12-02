# =============================================================================
# taxonomy.R -- Label vocabulary, harmonisation, and lineage bookkeeping
#
# Downstream code (fraction per subtype, abundance tables) needs a label
# vocabulary that is (a) explicit and (b) stable across runs. Free-text model
# output drifts between synonyms; these helpers normalise it against a
# caller-supplied vocabulary and record anything that did not match so that the
# drift is visible instead of silently absorbed.
#
# All patterns are supplied by the caller/config. This file contains no organ,
# tissue, or cancer-type defaults.
# =============================================================================

#' Normalise whitespace and unicode punctuation in a label.
#'
#' Non-breaking and ideographic spaces appear in real annotations and break
#' exact matching.
normalise_label <- function(x) {
  x <- as.character(x)
  x <- gsub("\u00a0", " ", x, fixed = TRUE)
  x <- gsub("\u3000", " ", x, fixed = TRUE)
  x <- gsub("[[:space:]]+", " ", x)
  trimws(x)
}

#' Case- and whitespace-insensitive matching key.
#'
#' Annotation columns routinely mix "T", "t" and "T cell". Comparing on this
#' key keeps the block selection tolerant without changing the stored labels.
match_key <- function(x) {
  x <- normalise_label(x)
  x <- tolower(x)
  x <- gsub("_", " ", x, fixed = TRUE)
  x <- gsub("[-/]+", " ", x)
  gsub("[[:space:]]+", " ", trimws(x))
}

#' TRUE where `x` matches any entry of `keys`, ignoring case and separators.
match_any <- function(x, keys) {
  keys <- keys[!is.na(keys) & nzchar(keys)]
  if (!length(keys)) return(rep(FALSE, length(x)))
  k <- match_key(x)
  k %in% match_key(keys) | vapply(k, function(one) {
    any(vapply(match_key(keys), function(kk) grepl(kk, one, fixed = TRUE),
               logical(1)))
  }, logical(1), USE.NAMES = FALSE)
}

#' Map labels to a lineage using an ordered regex table.
#'
#' @param label   character vector of labels
#' @param rules   data.frame with columns `pattern` and `lineage`, evaluated in
#'                row order. The first match wins.
#' @param default lineage assigned when nothing matches.
#' @return character vector of lineages
assign_lineage <- function(label, rules, default = "Unassigned") {
  label <- normalise_label(label)
  out <- rep(default, length(label))
  if (is.null(rules) || !nrow(rules)) return(out)
  rules <- as.data.frame(rules, stringsAsFactors = FALSE)

  unassigned <- !is.na(label) & nzchar(label) & out == default
  for (i in seq_len(nrow(rules))) {
    pat <- as.character(rules$pattern[i])
    lin <- as.character(rules$lineage[i])
    if (is.na(pat) || !nzchar(pat)) next
    hit <- unassigned & grepl(pat, label, ignore.case = TRUE)
    out[hit] <- lin
    unassigned <- unassigned & !hit
  }
  out[is.na(label) | !nzchar(label)] <- default
  out
}

#' Constrain free-text labels to a vocabulary.
#'
#' Matching order: exact -> case-insensitive exact -> unique substring. A
#' substring match is only accepted when exactly one vocabulary member is
#' consistent with it; ambiguous matches are left unmatched rather than guessed.
#'
#' @param label character vector
#' @param vocab character vector of allowed labels
#' @return list(label=harmonised, matched=logical, n_substring=integer)
harmonise_labels <- function(label, vocab) {
  label <- normalise_label(label)
  if (is.null(vocab) || !length(vocab)) {
    return(list(label = label, matched = !is.na(label) & nzchar(label),
                n_substring = 0L, unmatched = character(0)))
  }
  vocab <- normalise_label(vocab)
  out <- rep(NA_character_, length(label))
  matched <- rep(FALSE, length(label))
  n_sub <- 0L

  ## 1) exact
  i <- match(label, vocab)
  out[!is.na(i)] <- vocab[i[!is.na(i)]]
  matched[!is.na(i)] <- TRUE

  ## 2) case-insensitive exact
  left <- which(!matched & !is.na(label) & nzchar(label))
  if (length(left)) {
    j <- match(tolower(label[left]), tolower(vocab))
    ok <- !is.na(j)
    out[left[ok]] <- vocab[j[ok]]
    matched[left[ok]] <- TRUE
    left <- left[!ok]
  }

  ## 3) unique substring, both directions
  for (k in left) {
    if (is.na(label[k]) || !nzchar(label[k])) next
    ## `grepl(pattern, x)` is vectorised over `x` only, so the reverse direction
    ## has to be built element by element; passing the whole vocabulary as
    ## `pattern` silently used just its first entry.
    fwd <- grepl(label[k], vocab, fixed = TRUE)
    rev <- vapply(vocab, function(v) grepl(v, label[k], fixed = TRUE),
                  logical(1), USE.NAMES = FALSE)
    cand <- unique(vocab[fwd | rev])
    if (length(cand) == 1) {
      out[k] <- cand
      matched[k] <- TRUE
      n_sub <- n_sub + 1L
    }
  }

  unmatched <- unique(label[!matched & !is.na(label) & nzchar(label)])
  list(label = out, matched = matched, n_substring = n_sub,
       unmatched = unmatched)
}

#' Split a vocabulary into per-lineage subsets.
#'
#' @param vocab   character vector
#' @param lineage named character vector or a `lineage` column on a data.frame
#'                giving each label's lineage
#' @return named list: lineage -> labels
vocab_by_lineage <- function(vocab, lineage) {
  if (is.data.frame(lineage)) {
    df <- lineage
    lineage <- stats::setNames(as.character(df$lineage),
                               as.character(df$label))
  }
  vocab <- normalise_label(vocab)
  lin <- normalise_label(lineage[vocab])
  out <- split(vocab, ifelse(is.na(lin), "Unassigned", lin))
  out[order(names(out))]
}

#' Check that a label is plausible for the lineage block it was assigned in.
#'
#' A mis-assignment usually shows up as a label from a different lineage (for
#' example a B-cell label produced inside a myeloid block). This is a cheap
#' guard, not a biological test.
#'
#' @param label       labels to check
#' @param lineage     lineage each label was expected to belong to
#' @param label_lineage named character vector: label -> true lineage
#' @return logical vector, TRUE where the label is compatible or unknown
label_lineage_ok <- function(label, lineage, label_lineage) {
  known <- !is.na(label) & label %in% names(label_lineage)
  expected <- as.character(lineage)
  actual <- unname(label_lineage[normalise_label(label)])
  ok <- !known | is.na(actual) | actual == expected
  ok
}

#' Build a stable, filesystem-safe slug for a label.
slugify <- function(x) {
  x <- normalise_label(x)
  x <- gsub("[^A-Za-z0-9]+", "_", x)
  x <- gsub("^_+|_+$", "", x)
  x <- tolower(x)
  ifelse(!nzchar(x), "unknown", x)
}

#' Read the label vocabulary from a file.
#'
#' Accepts either a one-column text file or a CSV/TSV. For a two-column table
#' the second column is taken as the lineage.
#'
#' @return list(labels=, lineage=named vector or NULL)
read_vocabulary <- function(path) {
  if (is.null(path) || !nzchar(path)) return(list(labels = NULL, lineage = NULL))
  if (!file.exists(path)) stop("vocabulary file not found: ", path)
  sep <- if (grepl("\\.csv$", path, ignore.case = TRUE)) "," else "\t"
  df <- utils::read.table(path, sep = sep, header = TRUE,
                          stringsAsFactors = FALSE, comment.char = "",
                          quote = "\"", fill = TRUE)
  if (!nrow(df)) return(list(labels = NULL, lineage = NULL))
  lab <- normalise_label(df[[1]])
  lin <- if (ncol(df) >= 2) stats::setNames(normalise_label(df[[2]]), lab) else NULL
  list(labels = unique(lab[nzchar(lab)]), lineage = lin)
}

#' Cluster ids that appear under more than one lineage block.
#'
#' Cluster ids are only unique inside a block, so the question "is this id
#' ambiguous?" can only be answered from a table that still contains every block.
#' Kept as a separate function so the invariant is testable in isolation and so
#' the caller cannot accidentally hand it a pre-filtered subset.
#'
#' @param row_label  cluster ids, one per label-file row
#' @param lineage_block  block name for each row
#' @return list(dup_ids, n_pairs, n_blocks): ids seen under >= 2 blocks, the
#'         number of distinct (id, block) pairs examined, and the block count
block_ambiguity <- function(row_label, lineage_block) {
  id  <- as.character(row_label)
  blk <- as.character(lineage_block)
  pair_tab <- unique(data.frame(id = id, block = blk, stringsAsFactors = FALSE))
  dup <- names(which(table(pair_tab$id) > 1))
  list(dup_ids = dup,
       n_pairs = nrow(pair_tab),
       n_blocks = length(unique(blk[!is.na(blk) & nzchar(blk)])))
}
