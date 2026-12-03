# ============================================================
#  subset_annotate.R - Annotate selected immune cells only
#
#  Unlike run_annotate.R, this workflow:
#    - accepts a selected cell list from annotation_plan/<organ>_cells_to_annotate.csv;
#    - reuses existing clusters and computes markers only for that subset; and
#    - can constrain output labels to align with retained annotation levels.
# ============================================================

# Default vocabulary: fine immune subgroups plus non-immune options, enabled only
# when use_vocab=TRUE. The upstream GPTCelltype uses an open vocabulary and lets
# markers determine resolution; a fixed vocabulary may force a non-immune label
# into an immune subgroup.
default_allowed_labels <- function() {
  s <- standard_subsets
  s[!s %in% c("CD4+ T cell", "CD8+ T cell", "T cell (unspecified)",
              "B cell (unspecified)", "Monocyte (unspecified)",
              "Macrophage (unspecified)", "Dendritic cell (unspecified)",
              "NK cell", "Immune cell (unspecified)",
              "Non-immune (other)", "Erythrocyte")]
}

# Check whether a matrix contains raw counts (non-negative integers); otherwise
# treat it as normalized data, such as imputed log values.
matrix_is_counts <- function(m) {
  v <- if (inherits(m, "dgCMatrix")) m@x else as.vector(m)
  if (length(v) == 0) return(FALSE)
  all(v >= 0) && all(abs(v - round(v)) < 1e-8)
}

#' Check whether a matrix is suitable for marker calculation:
#'  - raw integer counts: suitable;
#'  - sparse normalized data with structural zeros: suitable as the data layer;
#'  - dense imputed data with few zeros or negative values: unsuitable.
matrix_is_usable <- function(m, max_density = 0.7) {
  if (matrix_is_counts(m)) return(TRUE)
  if (inherits(m, "dgCMatrix")) {
    dens <- length(m@x) / prod(dim(m))
    return(dens <= max_density)
  }
  v <- as.vector(m)
  mean(v == 0) >= (1 - max_density)
}

#' Find a raw-count source for marker calculation.
#' A final Seurat object may contain dense imputed log values in its counts
#' layer, making marker statistics uninformative. In that case, use raw counts
#' from the QC stage.
#' @return list(counts=, source=, matched=n)
find_raw_counts <- function(search_dirs, cells,
                            candidates = c("seurat_QC_V2.rds", "seurat_QC.rds",
                                           "ori_seurat.rds", "change_barcode_orig_seurat.rds"),
                            min_match_frac = 0.5, verbose = TRUE) {
  cells_n <- normalize_cell_names(cells)
  for (d in search_dirs) {
    for (nm in candidates) {
      f <- file.path(d, nm)
      if (!file.exists(f)) next
      if (verbose) message("    Trying raw counts: ", f)
      o <- tryCatch(readRDS(f), error = function(e) NULL)
      if (is.null(o) || !inherits(o, "Seurat")) { rm(o); next }
      m <- tryCatch({
        mm <- SeuratObject::LayerData(o, assay = "RNA", layer = "counts")
        mm
      }, error = function(e) NULL)
      cn <- colnames(o)
      rm(o); gc(verbose = FALSE)
      if (is.null(m)) next
      hit <- intersect(cells_n, normalize_cell_names(cn))
      if (length(hit) < min_match_frac * length(cells)) {
        if (verbose) message("      Insufficient cell overlap (", length(hit), "/", length(cells), "); skipping.")
        next
      }
      idx <- match(hit, normalize_cell_names(cn))
      m <- m[, idx, drop = FALSE]
      colnames(m) <- cells[match(hit, cells_n)]
      if (!matrix_is_usable(m)) {
        if (verbose) message("      Matrix is too dense (likely imputed); skipping.")
        next
      }
      kind <- if (matrix_is_counts(m)) "raw counts" else "normalized sparse data"
      if (verbose) message("      Using matrix: ", basename(f), " (", kind, "); matched ",
                           length(hit), "/", length(cells))
      return(list(counts = m, source = f, matched = length(hit)))
    }
  }
  list(counts = NULL, source = NA_character_, matched = 0L)
}

#' Create a Seurat object from a matrix.
#' The input may already be normalized sparse data (counts and data layers are
#' identical). Normalizing it again distorts marker rankings, so normalize only
#' matrices confirmed to contain raw integer counts.
make_seurat <- function(m, project, meta.data = NULL, verbose = TRUE) {
  if (matrix_is_counts(m)) {
    so <- CreateSeuratObject(counts = m, project = project, meta.data = meta.data)
    so <- NormalizeData(so, normalization.method = "LogNormalize",
                        scale.factor = 10000, verbose = FALSE)
    if (verbose) message("  [matrix] Raw integer counts; applied NormalizeData.")
  } else {
    # Input is normalized; use it as both counts and data to avoid renormalizing.
    so <- CreateSeuratObject(counts = m, project = project, meta.data = meta.data)
    LayerData(so, assay = "RNA", layer = "data") <- m
    if (verbose) message("  [matrix] Already normalized (counts == data); skipped NormalizeData.")
  }
  so
}

#' Extract markers and annotate a selected cell subset.
#' @param obj Seurat object containing counts and an existing cluster column.
#' @param cells Cell names to annotate.
#' @param cluster_col Cluster column to reuse; NULL reclusters at the requested resolution.
#' @return List with cluster_ann, markers, cell annotations, and the Seurat object.
annotate_cells_subset <- function(obj, cells, organ, tissue,
                                  cluster_col = NULL,
                                  reuse_clusters = FALSE,
                                  resolution = 0.8,
                                  search_dirs = NULL,
                                  use_raw_counts = TRUE,
                                  min_cells = 50,
                                  min_cluster_cells = 20,
                                  max_cells_per_ident = 200,
                                  topgenenumber = 10,
                                  allowed_labels = NULL,
                                  use_vocab = FALSE,
                                  use_lineage_hint = TRUE,
                                  report_markers = TRUE,
                                  dry_run = FALSE, cfg = NULL,
                                  project_dir = ".", verbose = TRUE) {
  cells <- intersect(cells, colnames(obj))
  if (length(cells) < min_cells) {
    warning("Selected cell count (", length(cells), ") is below min_cells (", min_cells, "); skipping.")
    return(NULL)
  }
  if (is.null(cfg)) cfg <- get_api_config(project_dir)
  # Upstream GPTCelltype uses an open vocabulary; marker evidence determines label resolution.
  if (is.null(allowed_labels)) {
    allowed_labels <- if (isTRUE(use_vocab)) default_allowed_labels() else character(0)
  }

  counts <- tryCatch(SeuratObject::LayerData(obj, assay = "RNA", layer = "counts"),
                     error = function(e) NULL)
  if (is.null(counts)) counts <- GetAssayData(obj, assay = "RNA", slot = "counts")
  md <- obj@meta.data[cells, , drop = FALSE]

  # ---- Prefer reliable raw/sparse matrices; final RDS counts may be dense imputed values. ----
  counts_src <- NA_character_
  if (isTRUE(use_raw_counts)) {
    if (is.null(search_dirs)) search_dirs <- getOption("gptcelltype.rds_dir", ".")
    rc <- find_raw_counts(search_dirs, cells, verbose = verbose)
    if (!is.null(rc$counts)) {
      counts <- rc$counts
      counts_src <- rc$source
      # Keep only cells with raw counts.
      keep <- intersect(cells, colnames(counts))
      cells <- keep
      md <- obj@meta.data[cells, , drop = FALSE]
    }
  }
  counts <- counts[, cells, drop = FALSE]
  if (verbose) {
    message("  Marker matrix source: ",
            if (is.na(counts_src)) "final RDS (may contain imputed values)" else counts_src)
  }

  so <- make_seurat(counts, project = organ, meta.data = md, verbose = verbose)
  # ---- Reclustering: by default, recluster the selected subset. ----
  cl_col <- cluster_col
  if (isTRUE(reuse_clusters)) {
    if (is.null(cl_col) || !cl_col %in% colnames(md)) {
      cl_col <- intersect(c("seurat_clusters", "RNA_snn_res.0.8", "RNA_snn_res.1",
                            "RNA_snn_res.2", "RNA_snn_res.1.2"), colnames(md))[1]
    }
  } else {
    cl_col <- NULL
  }
  reused <- FALSE
  if (!is.null(cl_col) && !is.na(cl_col) && cl_col %in% colnames(md)) {
    ncl <- length(unique(as.character(md[[cl_col]])))
    if (ncl >= 3 && ncl <= 60) {
      so$cluster_use <- factor(as.character(md[[cl_col]]))
      reused <- TRUE
      if (verbose) message("  Reusing cluster column ", cl_col, " (", ncl, " clusters).")
    }
  }
  if (!reused) {
    hvg <- min(2000, nrow(so))
    so <- FindVariableFeatures(so, selection.method = "vst", nfeatures = hvg, verbose = FALSE)
    so <- ScaleData(so, features = VariableFeatures(so), verbose = FALSE)
    so <- RunPCA(so, features = VariableFeatures(so), npcs = min(30, ncol(so) - 1),
                 verbose = FALSE)
    so <- FindNeighbors(so, dims = 1:min(20, ncol(Embeddings(so, "pca"))), verbose = FALSE)
    so <- FindClusters(so, resolution = resolution, verbose = FALSE)
    so$cluster_use <- so$seurat_clusters
    if (verbose) message("  Reclustering produced ", length(levels(so$cluster_use)), " clusters.")
  }
  Idents(so) <- "cluster_use"

  # Mark clusters smaller than min_cluster_cells as undetermined because their markers are often noisy.
  tb <- table(so$cluster_use)
  tiny <- names(tb)[tb < min_cluster_cells]
  if (length(tiny) > 0 && length(tiny) < length(tb)) {
    if (verbose) message("  Marking ", length(tiny), " clusters with fewer than ",
                         min_cluster_cells, " cells as undetermined.")
    big_cells <- colnames(so)[!as.character(so$cluster_use) %in% tiny]
  } else if (length(tiny) == length(tb)) {
    big_cells <- colnames(so)
  } else {
    big_cells <- colnames(so)
  }
  so_mk <- if (length(big_cells) < ncol(so)) subset(so, cells = big_cells) else so
  Idents(so_mk) <- "cluster_use"

  # ---- marker ----
  mk_args <- list(object = so_mk, only.pos = TRUE, min.pct = 0.25,
                  logfc.threshold = 0.25, verbose = FALSE)
  if (!is.null(max_cells_per_ident)) mk_args$max.cells.per.ident <- max_cells_per_ident
  markers <- tryCatch(do.call(Seurat::FindAllMarkers, mk_args),
                      error = function(e) { warning(conditionMessage(e)); NULL })
  if (is.null(markers) || nrow(markers) == 0) {
    warning("FindAllMarkers returned no results.")
    return(NULL)
  }

  if (isTRUE(dry_run)) {
    lh <- if (isTRUE(use_lineage_hint)) {
      lg <- infer_lineages(markers$gene,
                           if ("ident" %in% colnames(md)) as.character(md$ident) else character(0))
      if (verbose && length(lg) > 0) message("  Inferred lineages: ", paste(lg, collapse = ", "))
      build_lineage_hint(lg)
    } else ""
    pr <- gptcelltype_immune(markers, tissuename = tissue,
                             topgenenumber = topgenenumber,
                             allowed_labels = allowed_labels,
                             lineage_hint = lh,
                             report_markers = report_markers,
                             project_dir = project_dir, return_prompt = TRUE)
    return(list(cluster_ann = NULL, markers = markers, cell = NULL,
                obj = so, prompt = pr, cluster_col = cl_col))
  }

  # Add lineage references describing supported subgroups and their markers.
  lineage_hint <- ""
  lineages <- character(0)
  if (isTRUE(use_lineage_hint)) {
    lineages <- infer_lineages(markers$gene,
                               if ("ident" %in% colnames(md)) as.character(md$ident) else character(0))
    lineage_hint <- build_lineage_hint(lineages)
    if (verbose && length(lineages) > 0) {
      message("  Inferred lineages: ", paste(lineages, collapse = ", "),
              " (subgroup marker references added).")
    }
  }

  ann <- gptcelltype_immune(markers, tissuename = tissue,
                            topgenenumber = topgenenumber,
                            allowed_labels = allowed_labels,
                            lineage_hint = lineage_hint,
                            report_markers = report_markers,
                            cfg = cfg, project_dir = project_dir,
                            verbose = verbose)
  raw_ann <- attr(ann, "raw_labels")
  all_cand <- attr(ann, "all_candidates")
  support_mk <- attr(ann, "supporting_markers")

  # For clusters without markers, fall back to their original coarse label.
  top_genes <- tapply(markers$gene, as.character(markers$cluster),
                      function(g) paste(head(g, 10), collapse = ","))
  all_cl <- levels(factor(so_mk$cluster_use))
  no_mk <- setdiff(all_cl, names(top_genes))
  if (length(no_mk) > 0 && "ident" %in% colnames(so_mk@meta.data)) {
    for (cl in no_mk) {
      ids <- as.character(so_mk$ident[so_mk$cluster_use == cl])
      ann[cl] <- names(sort(table(ids), decreasing = TRUE))[1]
    }
  }
  ann[is.na(ann)] <- "Immune cell (unspecified)"

  # In open-vocabulary mode, harmonize model labels for downstream use and record unmatched labels.
  hz <- harmonize_labels(ann)
  mapped <- setNames(as.character(hz$harmonized_subset), names(ann))
  res_of <- setNames(as.character(hz$resolution), names(ann))
  unmapped <- unique(hz$raw[!hz$matched])
  if (length(unmapped) > 0 && verbose) {
    message("  [notice] Labels not matched to the standard vocabulary: ", paste(unmapped, collapse = " | "))
  }

  cell_ann <- setNames(rep("Immune cell (unspecified)", ncol(so)), colnames(so))
  idx <- match(as.character(so$cluster_use), names(ann))
  cell_ann[!is.na(idx)] <- as.character(ann[idx[!is.na(idx)]])
  list(cluster_ann = ann, markers = markers, cell = cell_ann,
       obj = so, prompt = NULL, cluster_col = cl_col,
       raw_cluster_ann = raw_ann, all_candidates = all_cand,
       supporting_markers = support_mk,
       lineages = lineages,
       harmonized = setNames(mapped, names(ann)),
       unmapped_labels = unmapped,
       resolution_of = res_of)
}
