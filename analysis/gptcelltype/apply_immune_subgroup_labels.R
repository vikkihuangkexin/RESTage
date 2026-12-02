#!/usr/bin/env Rscript
# =============================================================================
# apply_immune_subgroup_labels.R -- Write cluster labels back onto a Seurat object
#
# Usage
#   Rscript apply_immune_subgroup_labels.R --labels <cluster_labels.tsv> --input <obj.rds> \
#       --output <obj_annotated.rds> [--column gptcelltype] [--cluster-col NAME]
#
# The label file is the `cluster_labels.tsv` produced by
# annotate_immune_subgroups.R. Rows are clusters, so the mapping is applied to a
# per-cell cluster vector, not to the cells one by one.
#
# Exit codes: 0 success, 1 usage/input error, 2 runtime error.
# =============================================================================

## ---- locate module helpers -----------------------------------------------
script_path <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (length(f)) normalizePath(f[1], mustWork = FALSE) else NA_character_
}
SELF <- script_path()

PKG_DIR <- if (is.na(SELF)) getwd() else dirname(SELF)
if (!file.exists(file.path(PKG_DIR, "R", "taxonomy.R"))) {
  stop("module helper files are missing under: ", PKG_DIR)
}

source(file.path(PKG_DIR, "R", "taxonomy.R"))

usage <- function() {
  cat(
"Apply gptcelltype cluster labels to a Seurat object

Usage:
  Rscript apply_immune_subgroup_labels.R --labels <tsv> --input <rds> --output <rds> [options]

Options:
  --labels <tsv>       cluster_labels.tsv from annotate_immune_subgroups.R
  --input <rds>        Seurat object
  --output <rds>       Where to write the annotated object
  --column <name>      Metadata column to create (default: gptcelltype)
  --cluster-col <name> Metadata column holding the cluster ids used above.
                       Defaults to seurat_clusters; falls back to the active
                       identity if that column is absent.
  --coarse-col <name>  Metadata column holding the coarse lineage labels, used
                       to route each cluster to the right lineage block when
                       cluster ids repeat across blocks. Defaults to the column
                       named by --block-col.
  --block-col <name>   Metadata column named by the label file's lineage_block
                       (default: gptcelltype_block)
  --block-map <tsv>    lineage_block -> coarse_label table used to assign each
                       cell to a block. Defaults to block_map.tsv next to the
                       label file, which the annotate step writes.
  --block <name>       Only apply rows from this lineage block, and only to the
                       cells that map to it
  --overwrite          Replace an existing --column instead of refusing
  --min-matched <n>    Refuse to write if fewer than n clusters matched
                       (default: 1)
  -h, --help           Show this message

Cluster ids are only unique inside a lineage block: de novo clustering restarts
at 0 for every block. The script therefore routes each cell through
(lineage block, cluster id) when the label file carries a lineage_block column
and the object carries a matching coarse-label column. If that routing is not
possible it falls back to plain cluster ids, but it refuses to run when the
label file contains the same cluster id in more than one block.
", sep = "")
}

parse_args <- function(argv) {
  out <- list(labels = NULL, input = NULL, output = NULL,
              column = "gptcelltype", cluster_col = NULL,
              coarse_col = NULL, block_col = "gptcelltype_block",
              block_map = NULL, block = NULL, overwrite = FALSE,
              min_matched = 1L, help = FALSE)
  i <- 1L
  while (i <= length(argv)) {
    a <- argv[[i]]
    nxt <- function() {
      if (i + 1L > length(argv)) stop("option ", a, " needs a value")
      argv[[i + 1L]]
    }
    if (a %in% c("-h", "--help")) { out$help <- TRUE; i <- i + 1L }
    else if (a == "--labels")      { out$labels <- nxt(); i <- i + 2L }
    else if (a == "--input")       { out$input <- nxt(); i <- i + 2L }
    else if (a == "--output")      { out$output <- nxt(); i <- i + 2L }
    else if (a == "--column")      { out$column <- nxt(); i <- i + 2L }
    else if (a == "--cluster-col") { out$cluster_col <- nxt(); i <- i + 2L }
    else if (a == "--coarse-col")  { out$coarse_col <- nxt(); i <- i + 2L }
    else if (a == "--block-col")   { out$block_col <- nxt(); i <- i + 2L }
    else if (a == "--block-map")   { out$block_map <- nxt(); i <- i + 2L }
    else if (a == "--block")       { out$block <- nxt(); i <- i + 2L }
    else if (a == "--overwrite")   { out$overwrite <- TRUE; i <- i + 1L }
    else if (a == "--min-matched") { out$min_matched <- as.integer(nxt()); i <- i + 2L }
    else stop("unknown option: ", a)
  }
  out
}

main <- function() {
  opt <- tryCatch(parse_args(commandArgs(trailingOnly = TRUE)),
                  error = function(e) {
                    cat("error:", conditionMessage(e), "\n\n"); usage()
                    quit(status = 1L)
                  })
  if (isTRUE(opt$help)) { usage(); quit(status = 0L) }
  if (is.null(opt$labels) || is.null(opt$input) || is.null(opt$output)) {
    usage(); quit(status = 1L)
  }
  for (f in c(opt$labels, opt$input)) {
    if (!file.exists(f)) { cat("not found:", f, "\n"); quit(status = 1L) }
  }

  ok <- tryCatch({
    if (!requireNamespace("Seurat", quietly = TRUE)) {
      stop("this script needs the 'Seurat' package")
    }
    raw_labels <- utils::read.table(opt$labels, sep = "\t", header = TRUE,
                                    stringsAsFactors = FALSE, comment.char = "",
                                    quote = "\"", fill = TRUE)
    if (!"row_label" %in% names(raw_labels) ||
        !"label_final" %in% names(raw_labels)) {
      stop("label file needs columns 'row_label' and 'label_final'")
    }

    ## `all_labels` must be the table as read from disk, captured before ANY
    ## filtering. Duplicate cluster ids are a property of the whole file: if this
    ## snapshot were taken after the --block subset, a reused id would look
    ## unique and the plain-id fallback could then label other blocks' cells.
    all_labels <- raw_labels

    ## Two separate derivations from the same snapshot, so neither can drift:
    ##   labels_final / all_*  -> ambiguity checks and routing keys (all blocks)
    ##   tab                   -> the rows actually eligible for writing
    ok_lab <- !is.na(all_labels$label_final) & nzchar(all_labels$label_final)
    labels_final <- as.character(all_labels$label_final)
    labels_final[!ok_lab] <- NA_character_

    tab <- all_labels[ok_lab, , drop = FALSE]
    if (!is.null(opt$block) && "lineage_block" %in% names(tab)) {
      tab <- tab[tab$lineage_block == opt$block, , drop = FALSE]
    }
    if (!nrow(tab)) stop("no usable labels in ", opt$labels, opt$block,
                         if (!is.null(opt$block)) " for the requested block"
                         else "")

    seu <- readRDS(opt$input)

    ## ---- overwrite guard -------------------------------------------------
    ## Documented contract: never replace an existing metadata column unless the
    ## caller asks for it. Without this check a second run silently discarded the
    ## first annotation.
    if (opt$column %in% names(seu@meta.data) && !isTRUE(opt$overwrite)) {
      stop("metadata column '", opt$column, "' already exists in ", opt$input,
           ". Pass --overwrite to replace it, or choose another --column name.")
    }

    cl_col <- opt$cluster_col
    if (is.null(cl_col)) {
      cl_col <- if ("seurat_clusters" %in% names(seu@meta.data)) "seurat_clusters"
                else "ident"
    }
    cl <- if (cl_col == "ident") as.character(Seurat::Idents(seu))
          else as.character(seu@meta.data[[cl_col]])
    if (is.null(cl)) stop("cluster column '", cl_col, "' not found")

    ## ---- resolve the coarse-label column once ------------------------------
    ## Resolution happens here and the result is reused for both routing and
    ## the audit column; auto-detection previously stayed local to the routing
    ## branch, so the audit column was silently skipped on that path.
    coarse_col_used <- opt$coarse_col
    if (is.null(coarse_col_used)) {
      cand <- intersect(c(opt$block_col, "gptcelltype_block", "coarse",
                          "coarse_label", "lineage", "cell_class"),
                        names(seu@meta.data))
      coarse_col_used <- if (length(cand)) cand[1] else NA_character_
    }
    if (!is.na(coarse_col_used) && !coarse_col_used %in% names(seu@meta.data)) {
      stop("coarse-label column '", coarse_col_used, "' not found in ", opt$input)
    }
    coarse_vec <- if (is.na(coarse_col_used)) NULL
                  else as.character(seu@meta.data[[coarse_col_used]])

    has_blk <- "lineage_block" %in% names(all_labels) &&
               any(!is.na(all_labels$lineage_block) &
                   nzchar(as.character(all_labels$lineage_block)))

    ## ---- ambiguity is computed on the WHOLE label table --------------------
    ## A previous version filtered to --block first, which made a reused id look
    ## unique and then mapped it across the entire object. `all_labels` is the
    ## table as read from disk; `block_ambiguity()` is fed that table and nothing
    ## else. Its input size is reported below so the invariant is observable from
    ## the run log rather than only from reading the source.
    all_rows <- as.character(all_labels$row_label)
    all_blk  <- if ("lineage_block" %in% names(all_labels))
                  as.character(all_labels$lineage_block) else rep(NA_character_,
                                                                   length(all_rows))
    amb <- block_ambiguity(all_rows, all_blk)
    dup_ids <- amb$dup_ids
    cat(sprintf(paste0("duplicate check: %d (id, block) pair(s) across %d ",
                       "block(s) -> %d reused id(s)\n"),
                amb$n_pairs, amb$n_blocks, length(dup_ids)))

    ## ---- block -> coarse-label map ----------------------------------------
    ## Object labels and block names may differ ("T"/"NK" vs "T_NK"). The
    ## annotate step exports block_map.tsv beside the labels; --block-map can
    ## point somewhere else.
    bmap_f <- opt$block_map
    if (is.null(bmap_f)) {
      guess <- file.path(dirname(opt$labels), "block_map.tsv")
      if (file.exists(guess)) bmap_f <- guess
    }
    coarse_of_block <- NULL       # named list: block -> coarse labels
    if (!is.null(bmap_f) && file.exists(bmap_f)) {
      bm <- utils::read.table(bmap_f, sep = "\t", header = TRUE,
                              stringsAsFactors = FALSE, comment.char = "",
                              quote = "\"", fill = TRUE)
      if (all(c("lineage_block", "coarse_label") %in% names(bm))) {
        bm <- bm[!is.na(bm$coarse_label) & nzchar(bm$coarse_label), , drop = FALSE]
        bm$lineage_block <- as.character(bm$lineage_block)
        bm$coarse_label  <- as.character(bm$coarse_label)

        ## A coarse label must select exactly one block. If it selects two, the
        ## per-cell assignment below would silently let whichever block comes
        ## last win, and the cell would be labelled from the wrong lineage.
        shared <- unique(bm$coarse_label[duplicated(bm$coarse_label)])
        if (length(shared)) {
          detail <- vapply(shared, function(cv) {
            sprintf("%s -> %s", cv,
                    paste(unique(bm$lineage_block[bm$coarse_label == cv]),
                          collapse = ", "))
          }, character(1))
          ## The invariant is one-directional: a coarse label may select only one
          ## block, but several coarse labels may select the same block (T and NK
          ## both belong to T_NK). "One-to-one" would wrongly rule that out.
          stop("block map is ambiguous: ", length(shared),
               " coarse label(s) select more than one lineage block (",
               paste(detail, collapse = "; "), "). Each cell would be assigned ",
               "to whichever block is listed last. Each coarse label may map to ",
               "only one lineage block, though several coarse labels may map to ",
               "the same block. Fix ", bmap_f, " or drop the offending rows.")
        }

        coarse_of_block <- split(bm$coarse_label, bm$lineage_block)
        cat(sprintf("block map: %d blocks from %s\n", length(coarse_of_block),
                    bmap_f))
      } else {
        stop("block map needs columns 'lineage_block' and 'coarse_label': ",
             bmap_f)
      }
    }

    ## ---- which cells belong to which block ---------------------------------
    ## Returns a per-cell block id, or NA where it cannot be determined.
    cell_block <- rep(NA_character_, length(cl))
    used_map <- FALSE
    if (!is.null(coarse_vec)) {
      if (!is.null(coarse_of_block)) {
        used_map <- TRUE
        for (b in names(coarse_of_block)) {
          hit <- coarse_vec %in% coarse_of_block[[b]]
          cell_block[hit] <- b
        }
      } else {
        ## No map: fall back to identity, i.e. the object already uses the
        ## block names verbatim.
        known <- unique(all_blk[!is.na(all_blk) & nzchar(all_blk)])
        cell_block[coarse_vec %in% known] <- coarse_vec[coarse_vec %in% known]
      }
    }
    n_unmapped <- sum(is.na(cell_block))

    ## ---- restrict the target cell set --------------------------------------
    ## With --block only that block's cells may receive a label. Without this,
    ## a block run could write its labels onto every cell in the object.
    target <- rep(TRUE, length(cl))
    if (!is.null(opt$block)) {
      if (all(is.na(cell_block))) {
        ## Distinguish "no column" from "column present but nothing mapped",
        ## because the fix is different.
        if (is.na(coarse_col_used)) {
          stop("--block ", opt$block, " was given but no coarse-label column ",
               "could be resolved, so the block's cells cannot be identified. ",
               "Pass --coarse-col.")
        }
        stop("--block ", opt$block, ": column '", coarse_col_used, "' holds ",
             paste(utils::head(unique(coarse_vec), 6), collapse = ", "),
             ", none of which maps to a lineage block. ",
             if (used_map)
               paste0("The block map ", bmap_f, " covers (",
                      paste(names(coarse_of_block), collapse = ", "),
                      ") and expects coarse values (",
                      paste(utils::head(unique(unlist(coarse_of_block)), 8),
                            collapse = ", "), "). Point --block-map at the map ",
                      "from the same run, or check the map's coarse_label column.")
             else
               "Pass --block-map if the block names differ from these values.")
      }
      target <- !is.na(cell_block) & cell_block == opt$block
      if (!any(target)) {
        stop("--block ", opt$block, ": no cells map to that block via '",
             coarse_col_used, "' (values seen: ",
             paste(utils::head(unique(coarse_vec), 6), collapse = ", "),
             "). Check --block-map or --coarse-col.")
      }
      cat(sprintf("block '%s': targeting %d of %d cells\n", opt$block,
                  sum(target), length(target)))
    }

    ## ---- route -------------------------------------------------------------
    mapped <- rep(NA_character_, length(cl))
    routing <- "none"

    if (!all(is.na(cell_block))) {
      map <- stats::setNames(labels_final,
                             paste(all_labels$lineage_block, all_rows, sep = "\r"))
      map <- map[!duplicated(names(map))]
      key <- paste(cell_block, cl, sep = "\r")
      cand <- unname(map[key])
      cand[!target] <- NA_character_
      if (any(!is.na(cand))) {
        mapped <- cand
        routing <- "block"
        cat(sprintf("routing by (block, cluster) through '%s'\n",
                    coarse_col_used))
      }
    }

    if (routing == "none") {
      ## Plain ids are only safe when an id never appears under two blocks.
      ## This is checked against the whole table, so a --block run cannot mask
      ## a collision.
      if (length(dup_ids)) {
        stop("cluster ids are reused across lineage blocks (",
             paste(utils::head(dup_ids, 5), collapse = ", "),
             if (length(dup_ids) > 5) ", ..." else "",
             "). Mapping on the id alone would mix lineages. ",
             if (is.null(coarse_of_block))
               paste0("Provide a block map with --block-map, or pass ",
                      "--coarse-col so cells can be assigned to blocks.")
             else
               paste0("The block map in ", bmap_f,
                      " does not cover the object's values (",
                      paste(utils::head(unique(coarse_vec), 6), collapse = ", "),
                      "). Extend it or fix --coarse-col."))
      }
      map <- stats::setNames(labels_final, all_rows)
      map <- map[!duplicated(names(map))]
      cand <- unname(map[cl])
      cand[!target] <- NA_character_
      mapped <- cand
      routing <- "plain"
      cat("routing by plain cluster id (ids are unique across the label table)\n")
    }

    if (routing == "block" && n_unmapped > 0) {
      cat(sprintf("note: %d of %d cells have no block assignment and stay unlabelled\n",
                  n_unmapped, length(cell_block)))
    }

    n_cl <- length(unique(cl[!is.na(mapped)]))
    cat(sprintf("clusters in object: %d | matched to labels: %d\n",
                length(unique(cl)), n_cl))
    if (n_cl < opt$min_matched) {
      stop("matched ", n_cl, " clusters, below --min-matched ", opt$min_matched,
           ". Check that --cluster-col uses the same ids as the label file.")
    }

    ## ---- audit column ------------------------------------------------------
    ## Records which block produced each label, so the mapping stays auditable
    ## even when cluster ids are reused.
    if (has_blk && routing == "block") {
      bcol <- opt$block_col

      ## If the audit column is also the coarse-label source there are two
      ## cases, and they need different handling:
      ##   * the coarse values already ARE the block names (identity routing) --
      ##     the column is correct as it stands, so nothing needs writing;
      ##   * a block map was used, so the coarse values are spelled differently
      ##     (T/NK) -- writing block names would destroy the source column, and
      ##     skipping the write would leave coarse values where block names are
      ##     expected. Neither is acceptable, so stop.
      self_source <- !is.na(coarse_col_used) && identical(bcol, coarse_col_used)
      if (self_source && used_map) {
        stop("the audit column '", bcol, "' is also the coarse-label source ",
             "column, and its values (",
             paste(utils::head(unique(coarse_vec), 4), collapse = ", "),
             ") differ from the block names it would have to record. Writing ",
             "block names there would destroy the source column. Pass ",
             "--block-col <other name> to write the audit trail elsewhere, or ",
             "--coarse-col <column> if the coarse labels live in a different ",
             "column.")
      }
      if (self_source) {
        cat(sprintf(paste0("audit column: '%s' already holds the block names, ",
                           "nothing to write\n"), bcol))
      } else if (bcol %in% names(seu@meta.data) && !isTRUE(opt$overwrite)) {
        cat(sprintf("note: keeping existing metadata column '%s'\n", bcol))
      } else {
        blk_out <- cell_block
        blk_out[is.na(mapped)] <- NA_character_
        seu@meta.data[[bcol]] <- blk_out
        cat(sprintf("audit column '%s' records the producing block\n", bcol))
      }
    }

    seu@meta.data[[opt$column]] <- unname(mapped)
    saveRDS(seu, opt$output)
    cat("wrote:", opt$output, "\n")
    cat("column:", opt$column, " unlabelled cells:",
        sum(is.na(seu@meta.data[[opt$column]])), "\n")
    TRUE
  }, error = function(e) {
    cat("runtime error:", conditionMessage(e), "\n"); FALSE
  })
  quit(status = if (ok) 0L else 2L)
}

main()
