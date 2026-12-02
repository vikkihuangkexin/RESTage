# =============================================================================
# prompts.R -- Prompt construction
#
# Two hard requirements that came out of practice:
#
#  1. The model must repeat the row label verbatim before the answer. Models
#     tend to reorder rows by "similar cell type"; when the response is aligned
#     positionally the whole annotation table shifts by one row. Requiring an
#     explicit label makes alignment deterministic.
#
#  2. The answer format is "<row label>: <subtype> | <supporting markers>".
#     Asking for the markers back makes the call auditable without a second
#     round trip, and lets a caller verify the label against the evidence.
#
# Nothing here assumes an organ, a cancer type, or a vocabulary. All of that is
# supplied by the caller/config.
# =============================================================================

#' Default instruction block.
#'
#' @param tissue       Free-text tissue/organ description, e.g. "human <tissue>".
#' @param vocab        Character vector of allowed labels; NULL for free text.
#' @param granularity  "subtype" (default) or "lineage".
#' @param report_markers Ask the model to return the supporting markers.
#' @param hint         Extra text appended verbatim (e.g. lineage marker hints).
build_instruction <- function(tissue = NULL,
                              vocab = NULL,
                              granularity = c("subtype", "lineage"),
                              report_markers = TRUE,
                              hint = NULL) {
  granularity <- match.arg(granularity)

  where <- if (is.null(tissue) || !nzchar(tissue)) "the provided cells"
           else paste0("the provided ", tissue, " cells")

  gran <- if (granularity == "subtype") {
    paste0(
      "Prefer the most specific cell subtype that the markers actually support ",
      "(for example 'CD56dim NK cell' over 'NK cell', 'M2 macrophage' over ",
      "'macrophage', 'exhausted CD8+ T cell' over 'T cell'). ",
      "If the markers are not sufficient to justify a subtype, give the ",
      "lineage-level name instead. Do not invent subtypes that the listed ",
      "markers cannot support. "
    )
  } else {
    paste0("Return a lineage-level label only, not a subtype. ")
  }

  fmt <- if (isTRUE(report_markers)) {
    paste0("For each row answer exactly as \"<row label>: <label> | <markers from ",
           "that row that support the call, comma separated>\". ")
  } else {
    paste0("For each row answer exactly as \"<row label>: <label>\". ")
  }
  fmt <- paste0(fmt,
                "Copy the row label verbatim before the colon so that every ",
                "answer can be matched back to its row. ",
                "Do not reorder the rows. ",
                "Do not add commentary, numbering, tables, or a preamble. ")

  voc <- if (!is.null(vocab) && length(vocab)) {
    paste0("Choose the label strictly from this vocabulary: ",
           paste(vocab, collapse = "; "), ". ")
  } else ""

  ext <- if (!is.null(hint) && nzchar(hint)) paste0(hint, " ") else ""

  paste0("Identify the cell type of ", where, " using the markers listed for ",
         "each row separately. ", fmt, gran, voc, ext)
}

#' Assemble the full prompt.
#'
#' @param markers   Named character vector (names = row labels, values =
#'                  comma-joined markers) or a list of marker vectors.
#' @param tissue    See `build_instruction`.
#' @param vocab     See `build_instruction`.
#' @param granularity See `build_instruction`.
#' @param report_markers See `build_instruction`.
#' @param hint      See `build_instruction`.
#' @param template  Optional custom template. It must contain the placeholders
#'                  `{{instruction}}` and `{{rows}}`. Use this to plug in a
#'                  house style without editing the package.
#' @return a single string
build_prompt <- function(markers,
                         tissue = NULL,
                         vocab = NULL,
                         granularity = c("subtype", "lineage"),
                         report_markers = TRUE,
                         hint = NULL,
                         template = NULL) {
  if (is.list(markers) && !is.data.frame(markers)) {
    markers <- vapply(markers, function(x) paste(x, collapse = ","), character(1))
  }
  if (is.null(names(markers))) {
    stop("markers must be named: names are the row labels sent to the model")
  }
  if (!length(markers)) stop("no markers supplied")

  instruction <- build_instruction(tissue = tissue, vocab = vocab,
                                   granularity = granularity,
                                   report_markers = report_markers,
                                   hint = hint)
  rows <- paste0(names(markers), ":", unname(markers), collapse = "\n")

  if (!is.null(template)) {
    tpl <- paste(template, collapse = "\n")
    if (!grepl("{{instruction}}", tpl, fixed = TRUE) ||
        !grepl("{{rows}}", tpl, fixed = TRUE)) {
      stop("custom template must contain {{instruction}} and {{rows}}")
    }
    return(sub("{{instruction}}", instruction,
               sub("{{rows}}", rows, tpl, fixed = TRUE), fixed = TRUE))
  }

  paste0(instruction, "\n", rows)
}

#' Build a short "reference subtypes" hint from a marker signature table.
#'
#' The hint is advisory only -- it steers the model toward the vocabulary you
#' actually use downstream and reduces synonym drift (e.g. "Plasma cell" vs
#' "Plasmacytoid"). It is deliberately small: dumping a full atlas into the
#' prompt measurably degrades accuracy on small marker lists.
#'
#' @param signatures Named list: name = subtype, value = character vector of
#'                   canonical markers.
#' @param max_sets   Maximum number of reference subtypes to include.
#' @param max_markers Markers listed per subtype.
build_reference_hint <- function(signatures, max_sets = 25, max_markers = 6) {
  if (is.null(signatures) || !length(signatures)) return("")
  signatures <- signatures[seq_len(min(length(signatures), max_sets))]
  lines <- vapply(names(signatures), function(nm) {
    g <- utils::head(unique(signatures[[nm]]), max_markers)
    sprintf("%s (%s)", nm, paste(g, collapse = ", "))
  }, character(1))
  paste0("For reference, canonical markers of common subtypes are: ",
         paste(lines, collapse = "; "), ". ",
         "Use them only when the row markers are consistent with them.")
}
