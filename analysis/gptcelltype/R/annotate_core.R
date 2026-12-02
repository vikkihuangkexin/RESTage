# =============================================================================
# annotate_core.R -- Annotation driver
#
# Responsibilities:
#   * split cells into lineage blocks (avoids one lineage dominating the PCs)
#   * optionally cluster each block
#   * compute per-cluster markers
#   * label clusters through the LLM, or through a fallback strategy
#   * harmonise labels against the configured vocabulary
#   * write results together with enough provenance to reproduce the run
#
# Input modes
#   input.mode = "markers"  -- a precomputed marker table. No Seurat needed.
#                              This is the mode used by the smoke test and is
#                              the recommended way to run without private data.
#   input.mode = "rds"      -- a Seurat object. Requires Seurat/Matrix.
#
# The two modes converge on the same internal representation, so the labelling
# code is identical either way.
# =============================================================================

#' Directory containing this package (the parent of `R/`).
#'
#' Works both when the files are `source()`d and when the package is loaded
#' from a checked-out tree: `source()` records the path in `ofile` on the frame
#' that owns it, so the shallowest frame with a non-empty `ofile` wins.
gpt_dir <- function() {
  for (i in seq_len(sys.nframe())) {
    of <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
    if (!is.null(of) && length(of) && nzchar(of)) {
      d <- dirname(normalizePath(of, mustWork = FALSE))
      ## sourced file lives in R/, so the package root is one level up
      return(if (basename(d) == "R") dirname(d) else d)
    }
  }
  getwd()
}

#' Module load order. `config.R` must come first because the other files use
#' the `%||%` operator it defines.
gpt_modules <- function() {
  c("config.R", "llm_api.R", "markers.R", "prompts.R",
    "parsers.R", "taxonomy.R", "fallback.R", "annotate_core.R")
}

#' Source every module of this package into the calling environment.
#'
#' Call this once after sourcing any single file, e.g.
#'   source("R/annotate_core.R"); load_gptcelltype()
#'
#' @param dir   package root; defaults to the directory of the sourced file
#' @param quiet suppress the per-file messages
#' @return invisible package root
load_gptcelltype <- function(dir = gpt_dir(), quiet = TRUE) {
  missing <- gpt_modules()[!file.exists(file.path(dir, "R", gpt_modules()))]
  if (length(missing)) {
    stop("cannot find module(s) under ", file.path(dir, "R"), ": ",
         paste(missing, collapse = ", "))
  }
  for (f in gpt_modules()) {
    source(file.path(dir, "R", f), local = FALSE)
    if (!quiet) message("sourced ", f)
  }
  invisible(dir)
}

# ---------------------------------------------------------------------------
# Marker acquisition
# ---------------------------------------------------------------------------

#' Read a precomputed marker table.
#'
#' Expected columns: a cluster column, a gene column, and optionally
#' `avg_log2FC`, `pct.1`, `pct.2`, `p_val_adj`.
read_marker_table <- function(path, cluster_col = "cluster", gene_col = "gene") {
  if (!file.exists(path)) stop("marker table not found: ", path)
  sep <- if (grepl("\\.csv$", path, ignore.case = TRUE)) "," else "\t"
  df <- utils::read.table(path, sep = sep, header = TRUE, stringsAsFactors = FALSE,
                          comment.char = "", quote = "\"", fill = TRUE)
  if (!cluster_col %in% names(df) && "cluster" %in% names(df)) cluster_col <- "cluster"
  if (!gene_col %in% names(df) && "gene" %in% names(df)) gene_col <- "gene"
  if (!all(c(cluster_col, gene_col) %in% names(df))) {
    stop("marker table needs '", cluster_col, "' and '", gene_col, "' columns")
  }
  if (cluster_col != "cluster") names(df)[names(df) == cluster_col] <- "cluster"
  if (gene_col != "gene")       names(df)[names(df) == gene_col] <- "gene"
  df
}

#' Compute markers for one block from a Seurat object.
#'
#' @param seu        Seurat object (already subset to the block)
#' @param ident      column used for grouping; if NULL the active identity is used
#' @param assay      assay name
#' @param layer      layer/slot passed to FindAllMarkers
#' @param min_expr   minimum detection fraction
#' @param only_pos   keep only positive markers
compute_block_markers <- function(seu, ident = NULL, assay = NULL,
                                  layer = "data", min_expr = 0.25,
                                  only_pos = TRUE) {
  if (!requireNamespace("Seurat", quietly = TRUE)) {
    stop("computing markers from an object needs the 'Seurat' package")
  }
  if (!is.null(ident)) Seurat::Idents(seu) <- ident
  Seurat::FindAllMarkers(seu, assay = assay %||% "RNA", slot = layer,
                         only.pos = only_pos, min.pct = min_expr,
                         logfc.threshold = 0.25, verbose = FALSE)
}

# ---------------------------------------------------------------------------
# Labelling one block
# ---------------------------------------------------------------------------

#' Label the clusters of one block.
#'
#' @param markers      named character vector (name = cluster, value = genes)
#' @param block        a validated lineage block from the config
#' @param cfg          full config
#' @param llm          llm_config()
#' @param expr         optional expression matrix, required for marker_rule
#' @param cell_cluster optional per-cell cluster vector, required for marker_rule
#' @param workdir      directory for provenance files
#' @return list(table=, prompts=, responses=, meta=)
label_block <- function(markers, block, cfg, llm, expr = NULL,
                        cell_cluster = NULL, workdir = NULL,
                        prompts_only = FALSE) {
  rows <- names(markers)
  if (!length(rows)) {
    return(list(table = NULL, prompts = character(0),
                responses = list(), meta = list(n_rows = 0L)))
  }

  mode <- cfg$fallback_mode
  if (mode == "llm" && !isTRUE(cfg$llm$enabled)) mode <- "none"

  vocab <- block$vocabulary
  hint <- if (length(block$marker_signatures)) {
    build_reference_hint(block$marker_signatures)
  } else ""

  prompts <- character(0)
  responses <- list()

  ## ---------------- non-LLM paths -----------------------------------------
  if (mode == "manual" || mode == "marker_rule" || mode == "none") {
    tb <- make_fallback_table(
      mode, rows = rows,
      path = cfg$manual_labels,
      expr = expr, clusters = cell_cluster,
      signatures = if (length(block$marker_signatures)) block$marker_signatures else NULL,
      ambiguous_label = block$ambiguous_label %||% "Unassigned",
      cluster_col = "cluster", label_col = "label"
    )
    return(list(table = tb, prompts = prompts, responses = responses,
                meta = list(n_rows = length(rows), mode = mode)))
  }

  ## ---------------- LLM path ----------------------------------------------
  chunk_size <- max(1L, cfg$llm$chunk_size)
  idx <- split(seq_along(rows), ceiling(seq_along(rows) / chunk_size))

  tables <- list()
  for (k in seq_along(idx)) {
    ii <- idx[[k]]
    sub_markers <- markers[ii]
    prompt <- build_prompt(
      sub_markers,
      tissue = cfg$tissue,
      vocab = if (length(vocab)) vocab else NULL,
      granularity = block$granularity,
      report_markers = TRUE,
      hint = hint
    )
    prompts <- c(prompts, prompt)

    ## --dry-run stops here: the prompts are the deliverable, no labels.
    if (isTRUE(prompts_only)) next

    ans <- NULL
    for (try_i in seq_len(max(1L, cfg$llm$retries))) {
      out <- llm_ask(prompt, cfg = llm, quiet = TRUE)
      if (!isTRUE(out$ok)) {
        if (try_i < cfg$llm$retries) Sys.sleep(min(2^try_i, 10))
        next
      }
      responses[[length(responses) + 1]] <- list(
        chunk = k, attempt = try_i, model = out$model,
        content = out$content
      )
      parsed <- parse_reply_table(out$content, rows[ii])
      if (sum(parsed$matched) >= max(1, ceiling(length(ii) * 0.5))) {
        ans <- parsed
        break
      }
      if (try_i < cfg$llm$retries) Sys.sleep(1)
    }
    if (is.null(ans)) {
      ans <- data.frame(row_label = rows[ii], label = NA_character_,
                        supporting_markers = NA_character_, raw = NA_character_,
                        matched = FALSE, parse_mode = "failed",
                        stringsAsFactors = FALSE)
    }
    tables[[length(tables) + 1]] <- ans
  }

  if (isTRUE(prompts_only)) {
    return(list(table = NULL, prompts = prompts, responses = responses,
                meta = list(n_rows = length(rows), mode = "prompts_only",
                            n_chunks = length(idx))))
  }

  tb <- do.call(rbind, tables)
  list(table = tb, prompts = prompts, responses = responses,
       meta = list(n_rows = length(rows), mode = "llm", n_chunks = length(idx)))
}

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

#' Run one annotation job described by a config object or config path.
#'
#' @param config     path to a JSON/YAML config, or a validated config list
#' @param dry_run    build prompts and write them, but do not call the model
#' @param verbose    print progress
#' @return invisible list with the assembled tables and the output directory
run_annotation <- function(config, dry_run = FALSE, verbose = TRUE,
                          config_path = NULL) {
  cfg <- if (is.character(config)) read_config(config) else validate_config(config)

  ## Input paths are looked up relative to the working directory first and then
  ## relative to the config file, so a shipped example config works no matter
  ## which directory the caller runs from. `config_path` is needed when the
  ## caller has already parsed the config, because then the original location is
  ## no longer recoverable from `config`.
  src_path <- if (is.character(config)) config else config_path
  cfg_dir <- if (!is.null(src_path)) {
    dirname(normalizePath(src_path, mustWork = FALSE))
  } else NULL
  resolve_input <- function(p) {
    if (is.null(p) || !nzchar(p) || is.null(cfg_dir)) return(p)
    if (file.exists(p) || grepl("^([A-Za-z]:|/|\\\\)", p)) return(p)
    alt <- file.path(cfg_dir, p)
    if (file.exists(alt)) return(alt)
    ## Also try one level up so example configs can refer to inputs beside the
    ## config file or at the module root.
    alt2 <- file.path(dirname(cfg_dir), p)
    if (file.exists(alt2)) return(alt2)
    p
  }
  if (!is.null(cfg$input)) {
    cfg$input$markers <- resolve_input(cfg$input$markers)
    cfg$input$rds     <- resolve_input(cfg$input$rds)
  }
  if (!is.null(cfg$manual_labels)) cfg$manual_labels <- resolve_input(cfg$manual_labels)

  outdir <- cfg$output_dir
  dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
  provdir <- file.path(outdir, "provenance")
  dir.create(provdir, recursive = TRUE, showWarnings = FALSE)

  log_line <- function(...) if (verbose) cat(..., "\n", sep = "")

  log_line("================================================================")
  log_line("  gptcelltype annotation")
  log_line("  organ       : ", cfg$organ %||% "<unset>")
  log_line("  output_dir  : ", outdir)
  log_line("  fallback    : ", cfg$fallback_mode)
  log_line("================================================================")

  ## ---------------- LLM config --------------------------------------------
  llm <- llm_config(
    model      = cfg$llm$model,
    timeout    = cfg$llm$timeout,
    retries    = cfg$llm$retries,
    chunk_size = cfg$llm$chunk_size,
    temperature = cfg$llm$temperature,
    max_tokens = cfg$llm$max_tokens,
    mock       = isTRUE(dry_run)
  )
  log_line("  llm         : ", llm_describe(llm))
  if (!isTRUE(dry_run) && cfg$fallback_mode == "llm" && !llm_is_ready(llm)) {
    missing <- c(
      if (!nzchar(Sys.getenv("OPENAI_API_KEY", ""))) "OPENAI_API_KEY is not set",
      if (is.null(cfg$llm$model) || !nzchar(cfg$llm$model)) "llm.model is not configured",
      if (is.na(http_backend())) {
        paste("no HTTP transport: install the 'curl' or 'httr' R package, or",
              "put the 'curl' command on PATH")
      }
    )
    stop("LLM mode selected but it cannot run: ",
         paste(missing, collapse = "; "),
         ". Fix that, or use --dry-run, --fallback manual or ",
         "--fallback marker_rule.")
  }

  ## ---------------- input --------------------------------------------------
  in_mode <- cfg$input$mode %||% "markers"
  log_line("  input mode  : ", in_mode)

  seu <- NULL
  cell_meta <- NULL
  if (in_mode == "rds") {
    if (!requireNamespace("Seurat", quietly = TRUE)) {
      stop("input.mode = 'rds' needs the 'Seurat' package")
    }
    seu <- readRDS(cfg$input$rds)
    if (!is.null(cfg$input$assay)) Seurat::DefaultAssay(seu) <- cfg$input$assay
    cell_meta <- seu@meta.data
  } else {
    mt <- read_marker_table(cfg$input$markers,
                            cluster_col = cfg$input$cluster_col %||% "cluster",
                            gene_col = cfg$input$gene_col %||% "gene")
    cell_meta <- NULL
    ## A marker table without a block column cannot be split per lineage, so
    ## every block would label the same clusters. Warn once instead of silently
    ## producing duplicated rows.
    blk_col_chk <- cfg$input$block_col %||% "lineage"
    if (length(cfg$lineage_blocks) > 1L && !blk_col_chk %in% names(mt)) {
      warning("config defines ", length(cfg$lineage_blocks),
              " lineage blocks but the marker table has no '", blk_col_chk,
              "' column; every block will label the same clusters. ",
              "Add that column or use a single block.", call. = FALSE)
    }
  }

  ## Per-block results accumulate here.
  block_tables <- list()
  block_meta <- list()

  for (b in cfg$lineage_blocks) {
    log_line("\n--- block: ", b$name, " ---")

    ## ----- select cells / marker rows -------------------------------------
    if (in_mode == "rds") {
      lab_col <- cfg$input$label_col
      if (is.null(lab_col) || !lab_col %in% names(cell_meta)) {
        stop("input.label_col '", lab_col, "' not found in the object metadata")
      }
      coarse <- normalise_label(cell_meta[[lab_col]])
      keep <- if (length(b$coarse_labels)) coarse %in% b$coarse_labels
              else !coarse %in% cfg$exclude_lineages
      if (!any(keep)) {
        log_line("  skipped: no cells match coarse_labels")
        next
      }
      if (sum(keep) < b$min_cells) {
        log_line("  skipped: ", sum(keep), " cells < min_cells ", b$min_cells)
        next
      }
      sub <- seu[, keep]
      log_line("  cells: ", ncol(sub))

      ## cluster if needed
      cl_col <- cfg$input$cluster_col
      if (is.null(cl_col) || !cl_col %in% names(sub@meta.data)) {
        log_line("  clustering at resolution ", b$resolution)
        sub <- Seurat::FindVariableFeatures(sub, verbose = FALSE)
        sub <- Seurat::ScaleData(sub, verbose = FALSE)
        n_pcs <- min(30, ncol(sub) - 1)
        sub <- Seurat::RunPCA(sub, npcs = n_pcs, verbose = FALSE)
        sub <- Seurat::FindNeighbors(sub, dims = seq_len(min(20, n_pcs)),
                                     verbose = FALSE)
        sub <- Seurat::FindClusters(sub, resolution = b$resolution, verbose = FALSE)
        cl_vec <- as.character(sub$seurat_clusters)
        cl_col <- "seurat_clusters"
      } else {
        cl_vec <- as.character(sub@meta.data[[cl_col]])
      }

      mk_raw <- NULL
      n_cl <- length(unique(cl_vec[!is.na(cl_vec)]))
      if (n_cl < 2L) {
        ## FindAllMarkers only compares identities present inside `sub`. With a
        ## single cluster there is no reference group, it returns zero genes,
        ## and the whole block used to be dropped without an explanation.
        ## Compare the block against the rest of the object instead.
        ids <- ifelse(colnames(seu) %in% colnames(sub), b$name, "__rest__")
        n_rest <- sum(ids == "__rest__")
        if (n_rest < 10) {
          log_line("  skipped: single cluster and only ", n_rest,
                   " reference cells to compare against")
          next
        }
        log_line("  single cluster: comparing '", b$name, "' against ",
                 n_rest, " other cells")
        cmp <- seu
        Seurat::Idents(cmp) <- ids
        mk_raw <- Seurat::FindMarkers(
          cmp, ident.1 = b$name, ident.2 = "__rest__",
          assay = cfg$input$assay %||% "RNA",
          slot = cfg$input$layer %||% "data",
          only.pos = TRUE, min.pct = b$min_expr,
          logfc.threshold = 0.25, verbose = FALSE)
        rm(cmp); gc(verbose = FALSE)
        if (!nrow(mk_raw)) {
          log_line("  skipped: no gene separates this block from the rest")
          next
        }
        mk_raw$gene    <- rownames(mk_raw)
        mk_raw$cluster <- b$name
        cl_vec <- rep(b$name, ncol(sub))
      } else {
        mk_raw <- compute_block_markers(sub, ident = cl_vec,
                                        assay = cfg$input$assay,
                                        layer = cfg$input$layer %||% "data",
                                        min_expr = b$min_expr)
      }
      mk_sel <- select_top_markers(mk_raw, topn = b$top_genes)
      markers <- markers_to_vector(mk_sel, topn = b$top_genes)

      ## drop clusters that are too small to label meaningfully
      tab <- table(cl_vec)
      small <- names(tab)[tab < b$min_cluster_cells]
      markers <- markers[!names(markers) %in% small]
      expr_for_rule <- if (identical(cfg$fallback_mode, "marker_rule")) {
        Seurat::GetAssayData(sub, assay = cfg$input$assay,
                             layer = cfg$input$layer %||% "data")
      } else NULL
      cell_cluster <- cl_vec

    } else {
      ## markers mode: the marker table may already be restricted to the block,
      ## or may carry a lineage/block column to split on. `coarse_labels` is the
      ## field documented as *selecting* rows, so it is tried first; `parents` is
      ## only the prompt-level hint and is used as a secondary key. Both are
      ## compared case-insensitively because annotation columns mix "T"/"t".
      mt2 <- mt
      blk_col <- cfg$input$block_col %||% "lineage"
      if (blk_col %in% names(mt2)) {
        keys <- unique(c(b$coarse_labels, b$parents))
        vals <- as.character(mt2[[blk_col]])
        labelled <- !is.na(vals) & nzchar(vals)
        if (length(keys) && any(labelled)) {
          hit <- match_any(vals, keys)
          if (any(hit)) {
            mt2 <- mt2[hit, , drop = FALSE]
            log_line("  rows selected by '", blk_col, "': ", nrow(mt2))
          } else {
            log_line("  skipped: '", blk_col, "' values (",
                     paste(unique(vals[labelled]), collapse = ", "),
                     ") match neither coarse_labels nor parents (",
                     paste(keys, collapse = ", "), ")")
            next
          }
        }
      }
      if (!nrow(mt2)) {
        log_line("  skipped: no marker rows for this block")
        next
      }
      mk_sel <- select_top_markers(mt2, topn = b$top_genes)
      markers <- markers_to_vector(mk_sel, topn = b$top_genes)
      expr_for_rule <- NULL
      cell_cluster <- NULL
    }

    if (!length(markers)) {
      log_line("  skipped: no usable markers after filtering")
      next
    }
    log_line("  clusters: ", length(markers))

    ## ----- label ----------------------------------------------------------
    ## In a dry run the prompts are the deliverable: build and save them, but do
    ## not ask the model for labels. Local fallbacks ignore this flag.
    res <- label_block(markers, b, cfg, llm, expr = expr_for_rule,
                       cell_cluster = cell_cluster, workdir = provdir,
                       prompts_only = isTRUE(dry_run))

    ## ----- provenance -----------------------------------------------------
    if (isTRUE(cfg$write_prompts) && length(res$prompts)) {
      pf <- file.path(provdir, sprintf("%s_prompts.txt", slugify(b$name)))
      writeLines(unlist(lapply(seq_along(res$prompts), function(i) {
        c(sprintf("### prompt %d", i), res$prompts[i], "")
      })), pf)
    }
    if (isTRUE(cfg$write_raw_response) && length(res$responses)) {
      rf <- file.path(provdir, sprintf("%s_responses.txt", slugify(b$name)))
      writeLines(unlist(lapply(res$responses, function(r) {
        c(sprintf("### chunk %d attempt %d model=%s", r$chunk, r$attempt, r$model),
          r$content, "")
      })), rf)
    }

    ## ----- harmonise ------------------------------------------------------
    tb <- res$table
    if (is.null(tb) || !nrow(tb)) next
    tb$lineage_block <- b$name
    if (length(b$vocabulary)) {
      h <- harmonise_labels(tb$label, b$vocabulary)
      tb$label_harmonised <- h$label
      tb$vocab_matched <- h$matched
    } else {
      tb$label_harmonised <- tb$label
      tb$vocab_matched <- !is.na(tb$label)
    }
    tb$label_final <- ifelse(is.na(tb$label_harmonised),
                             tb$label, tb$label_harmonised)

    block_tables[[length(block_tables) + 1]] <- tb
    block_meta[[b$name]] <- list(
      n_clusters = length(markers),
      n_labeled = sum(!is.na(tb$label_final)),
      n_vocab_matched = sum(tb$vocab_matched),
      parse_mode = paste(unique(tb$parse_mode), collapse = ",")
    )
    log_line("  labelled: ", sum(!is.na(tb$label_final)), "/", nrow(tb),
             "  vocab-matched: ", sum(tb$vocab_matched))
  }

  if (!length(block_tables)) {
    if (isTRUE(dry_run)) {
      log_line("\n  dry run: prompts written to ", provdir,
               " (no labels produced)")
      return(invisible(list(tables = NULL, outdir = outdir, dry_run = TRUE)))
    }
    warning("no lineage block produced labels")
    return(invisible(list(tables = NULL, outdir = outdir)))
  }

  all_tb <- do.call(rbind, block_tables)
  all_tb$organ <- cfg$organ %||% NA_character_
  rownames(all_tb) <- NULL

  ## ---------------- write ---------------------------------------------------
  f_labels <- file.path(outdir, "cluster_labels.tsv")
  utils::write.table(all_tb, f_labels, sep = "\t", quote = FALSE,
                     row.names = FALSE, na = "NA")

  ## Block -> coarse-label map.
  ## The object's coarse labels and the config's block names need not be spelled
  ## the same way (a block called "T_NK" may be selected by coarse labels "T"
  ## and "NK"). The write-back step needs that correspondence to route cells
  ## when cluster ids repeat across blocks, so it is exported next to the labels
  ## instead of being re-derived from the config by every consumer.
  bmap_rows <- list()
  for (b in cfg$lineage_blocks) {
    cl <- b$coarse_labels
    if (!length(cl) || all(is.na(cl)) || !any(nzchar(cl))) {
      cl <- b$parents
    }
    if (!length(cl)) cl <- NA_character_
    bmap_rows[[length(bmap_rows) + 1]] <- data.frame(
      lineage_block = b$name,
      coarse_label = as.character(cl),
      stringsAsFactors = FALSE)
  }
  bmap <- do.call(rbind, bmap_rows)
  f_bmap <- file.path(outdir, "block_map.tsv")
  utils::write.table(bmap, f_bmap, sep = "\t", quote = FALSE, row.names = FALSE,
                     na = "NA")

  ## Provenance bundle
  jsonlite::write_json(config_snapshot(cfg),
                       file.path(provdir, "config_snapshot.json"),
                       auto_unbox = TRUE, pretty = TRUE, null = "null")
  writeLines(capture.output(utils::sessionInfo()),
             file.path(provdir, "session_info.txt"))
  writeLines(c(
    sprintf("run_utc      : %s", format(Sys.time(), tz = "UTC", usetz = TRUE)),
    sprintf("organ        : %s", cfg$organ %||% "<unset>"),
    sprintf("input_mode   : %s", in_mode),
    sprintf("fallback     : %s", cfg$fallback_mode),
    sprintf("dry_run      : %s", isTRUE(dry_run)),
    sprintf("llm          : %s", llm_describe(llm)),
    sprintf("blocks       : %s", paste(names(block_meta), collapse = ",")),
    sprintf("n_rows       : %d", nrow(all_tb)),
    sprintf("block_map    : block_map.tsv (%d rows)", nrow(bmap))
  ), file.path(provdir, "run_manifest.txt"))

  log_line("\n================================================================")
  log_line("  wrote: ", f_labels)
  log_line("  provenance: ", provdir)
  log_line("================================================================")

  invisible(list(tables = all_tb, block_meta = block_meta, outdir = outdir))
}
