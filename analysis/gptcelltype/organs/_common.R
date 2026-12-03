# ============================================================
#  organs/_common.R - shared helpers for organ-level scripts
#
#  Organ scripts (organs/<organ>.R) define only organ-specific parameters.
#  Shared logic lives here so changes to common behavior do not alter profile settings.
# ============================================================

suppressPackageStartupMessages({ library(Seurat); library(Matrix) })

# Project root: reuse the caller's value when available; otherwise infer it from this file.
# This file is under <project>/organs/, so the project root is its parent directory.
if (!exists("PROJ_DIR", inherits = FALSE)) {
  .self <- local({
    a <- commandArgs(trailingOnly = FALSE)
    f <- sub("^--file=", "", a[grepl("^--file=", a)])
    if (length(f)) normalizePath(f[1], mustWork = FALSE) else NA_character_
  })
  PROJ_DIR <- if (!is.na(.self) && file.exists(file.path(dirname(.self), "_common.R")))
    dirname(dirname(.self)) else dirname(dirname(normalizePath("organs/_common.R", mustWork = FALSE)))
}

source(file.path(PROJ_DIR, "R", "llm_api.R"))
source(file.path(PROJ_DIR, "R", "subset_taxonomy.R"))
source(file.path(PROJ_DIR, "R", "lineage_markers.R"))
source(file.path(PROJ_DIR, "R", "gptcelltype_immune.R"))

# ---------- Matrix helpers ----------

#' Check whether a matrix contains raw integer counts.
matrix_is_counts <- function(m) {
  v <- if (inherits(m, "dgCMatrix")) m@x else as.vector(m)
  if (length(v) == 0) return(FALSE)
  all(v >= 0) && all(abs(v - round(v)) < 1e-8)
}

#' Check whether a matrix is on a raw scale and should be normalized.
#' Nonnegative values with a maximum well above the usual log-scale range (for example, >30)
#' are treated as raw-scale data even if a few values are fractional.
matrix_is_raw_scale <- function(m, log_max = 30) {
  v <- if (inherits(m, "dgCMatrix")) m@x else as.vector(m)
  if (length(v) == 0) return(FALSE)
  if (any(v < 0)) return(FALSE)          # Negative values indicate normalized or imputed data.
  max(v) > log_max
}

#' Check whether a matrix is suitable for marker detection (raw counts or sparse normalized data).
matrix_is_usable <- function(m, max_density = 0.7) {
  if (matrix_is_counts(m)) return(TRUE)
  if (inherits(m, "dgCMatrix")) return(length(m@x) / prod(dim(m)) <= max_density)
  mean(as.vector(m) == 0) >= (1 - max_density)
}

#' Normalize cell names.
#' This follows the naming conversion used by seurat2arrow:
#'   gsub("-", ".", rownames(meta_data))
#' Hyphens were replaced by periods when the final Seurat object was created.
normalize_cell_names <- function(x) gsub("-", ".", x)

#' Load a matrix for selected cells from an RDS file.
#' @param path       Path to the RDS file.
#' @param cells      Requested cell names, as named in the final RDS.
#' @param what       Assay layer to read: counts or data.
#' @return list(matrix=, matched=, n_found=)
load_matrix_for_cells <- function(path, cells, what = "counts", verbose = TRUE) {
  if (!file.exists(path)) stop("Matrix source does not exist: ", path)
  if (verbose) message("  Loading matrix: ", path)
  o <- readRDS(path)
  m <- tryCatch(SeuratObject::LayerData(o, assay = "RNA", layer = what),
                error = function(e) NULL)
  if (is.null(m)) m <- tryCatch(GetAssayData(o, assay = "RNA", slot = what),
                                error = function(e) NULL)
  cn <- colnames(o)
  rm(o); gc(verbose = FALSE)
  if (is.null(m)) stop("The RDS has no ", what, " layer: ", path)

  map <- match(normalize_cell_names(cells), normalize_cell_names(cn))
  found <- cells[!is.na(map)]
  idx <- map[!is.na(map)]
  m <- m[, idx, drop = FALSE]
  colnames(m) <- found
  if (verbose) {
    message("  Matched cells: ", length(found), "/", length(cells),
            " (", round(100 * length(found) / length(cells), 1), "%)")
  }
  list(matrix = m, matched = found, n_found = length(found))
}

#' Create a Seurat object from a matrix and normalize it when needed.
make_seurat <- function(m, project, meta.data = NULL, verbose = TRUE) {
  is_ct <- matrix_is_counts(m)
  is_raw <- matrix_is_raw_scale(m)
  so <- CreateSeuratObject(counts = m, project = project, meta.data = meta.data)
  if (is_ct || is_raw) {
    so <- NormalizeData(so, normalization.method = "LogNormalize",
                        scale.factor = 10000, verbose = FALSE)
    if (verbose) message("  [matrix] ", if (is_ct) "raw integer counts" else "raw-scale values",
                         " -> NormalizeData applied")
  } else {
    LayerData(so, assay = "RNA", layer = "data") <- m
    if (verbose) message("  [matrix] already normalized -> skipping NormalizeData")
  }
  so
}

# ---------- Marker filtering ----------

#' Genes to exclude from marker detection: TCR/BCR variable regions, clone/contig identifiers, and noncoding genes.
#'
#' These categories can dominate marker rankings without identifying cell types:
#' 1) TCR/BCR variable regions (TRAV/TRBV/IGHV/IGKV), which often reflect clonotypes.
#' 2) Clone or unplaced-contig identifiers (CTA-/KB-/CH507-/XXbac-/CTB-/CTD-/LA16c-/GS1-/LLNLR-/
#'    AF123456/AC123456/AP123456/AL123456/RP11-).
#' 3) Mitochondrial, ribosomal, hemoglobin, and lncRNA genes.
noise_gene_pattern <- paste0(
  "^(TRAV|TRAJ|TRBV|TRBJ|TRGV|TRGJ|TRDV|TRDJ)",           # TCR variable regions
  "|^(IGHV|IGHJ|IGHD|IGKV|IGKJ|IGLV|IGLJ)",               # BCR variable regions
  "|^(CTA|KB|CH507|CH17|XXbac|XXyac|CTB|CTC|CTD|LA16c|GS1|LLNLR|LL22NC|ABC7|AC|AL|AP|AF|Z)[0-9-]", # Clone identifiers
  "|^(RP[0-9]|RP11|RP13|RP4)",                              # RP-series clone identifiers
  "|^(LINC|LOC[0-9])",                                      # Noncoding genes
  "|-(AS|DT|IT)[0-9]*$",                                    # Antisense/intronic transcripts
  "|^(MTRNR|MT-|RPL|RPS|HB[ABDMGQZ])",                    # Mitochondrial/ribosomal/hemoglobin genes
  # Pseudogenes and poorly characterized gene families.
  "|^(MIR[0-9]|MIRLET7|PAGE[0-9]|PP7[0-9]|MGC[0-9])",      # miRNA hosts, pseudogenes, and uncharacterized genes
  "|^(FAM[0-9]|FLJ[0-9]|KIAA[0-9]|DKFZP|C[0-9]+orf)",     # Uncharacterized genes
  "|^(HIST1|HIST2|HIST3|HNRNPCL|TISP[0-9])",              # Histone genes and pseudogenes
  "|^(bP-|Z[0-9]{4,}|BX[0-9]|D[0-9]+S[0-9]+e)"           # Genomic clone or unplaced identifiers
)

#' Remove noise genes from a marker table.
filter_noise_genes <- function(df, gene_col = "gene") {
  g <- as.character(df[[gene_col]])
  df[!grepl(noise_gene_pattern, g), , drop = FALSE]
}

#' Filter noncoding/antisense transcripts and select informative markers per cluster.
#'
#' Do not fall back to all markers when strict filtering removes every row.
#' Returning no markers for a cluster is preferable to sending low-prevalence noise to the model.
#'
#' @param expr_mean Optional named vector of genes to global mean expression values.
#' @param min_expr  Minimum mean expression within a cluster.
#'
#' An absolute expression cutoff avoids selecting markers with high fold change but negligible expression.
#' Prefer cluster-level means when available, since some valid lineage markers are low-abundance globally.
select_top_markers <- function(df, topn = 10, min_pct1 = 0.30, min_fold = 1.0,
                               expr_mean = NULL, min_expr = 0.25) {
  df <- df[df$avg_log2FC > 0, , drop = FALSE]
  df <- df[!is.na(df$gene) & nzchar(as.character(df$gene)), , drop = FALSE]
  df <- filter_noise_genes(df)
  if (nrow(df) == 0) return(df)
  if (!is.null(df$p_val_adj)) df <- df[is.na(df$p_val_adj) | df$p_val_adj < 0.05, , drop = FALSE]
  if (nrow(df) == 0) return(df)

  # Require detection in a sufficient fraction of cells and a minimum fold change.
  ok <- df$pct.1 >= min_pct1 & (df$pct.1 - df$pct.2) > 0.05 & df$avg_log2FC >= min_fold
  df <- df[ok, , drop = FALSE]
  if (nrow(df) == 0) return(df)   # Do not fall back; return an empty table instead.

  # Apply an absolute expression threshold, preferring the cluster mean added by annotate_clusters().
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

# ---------- Annotation ----------

#' Score each cluster against core signatures for each lineage.
#'
#' This score is used to check whether a GPT label conflicts with expression data.
#' For each signature gene, calculate mean expression per cluster, standardize across
#' clusters to account for gene-level abundance, then average the available gene scores
#' for each lineage.
#'
#' @param mat     Gene-by-cell expression matrix (dense or dgCMatrix).
#' @param groups  Cluster assignment for each cell, aligned with colnames(mat).
#' @param sig     Named list of lineage gene vectors.
#' @return data.frame with cluster and lineage mean_expr/pct_pos columns.
#'
#' @param topk For each cell, average the top `topk` expressed genes in a lineage signature.
#'
#' Using the top genes prevents unexpressed signature genes from diluting a clear signal.
cluster_lineage_scores <- function(mat, groups, sig = lineage_core_signatures,
                                   topk = 3) {
  cl <- as.character(groups)
  ucl <- unique(cl)
  present <- lapply(sig, function(g) intersect(g, rownames(mat)))
  keep <- names(present)[vapply(present, length, integer(1)) >= 3]
  if (length(keep) == 0) return(NULL)

  mn <- matrix(NA_real_, nrow = length(ucl), ncol = length(keep),
               dimnames = list(ucl, keep))
  pc <- mn
  for (ln in keep) {
    g <- present[[ln]]
    sub <- mat[g, , drop = FALSE]
    kk <- min(topk, nrow(sub))
    for (k in ucl) {
      v <- sub[, cl == k, drop = FALSE]
      if (ncol(v) == 0) { mn[k, ln] <- 0; pc[k, ln] <- 0; next }
      # Average the top expressed genes per cell so zero-expression genes do not dilute the score.
      cellmax <- apply(v, 2, function(col) mean(sort(col, decreasing = TRUE)[1:kk]))
      mn[k, ln] <- mean(cellmax)
      pc[k, ln] <- mean(cellmax > 0.5)         # Fraction of cells with a detectable lineage score.
    }
  }
  list(mean = as.data.frame(mn, check.names = FALSE),
       pct  = as.data.frame(pc, check.names = FALSE),
       n_gene = vapply(present[keep], length, integer(1)))
}

#' Estimate each lineage's background expression as the median across clusters.
#'
#' This is used to calculate fold enrichment relative to each lineage's own background.
lineage_background <- function(mn, floor = 0.05) {
  bg <- apply(mn, 2, stats::median, na.rm = TRUE)
  # Avoid division by zero when a lineage is zero in every cluster.
  bg[!is.finite(bg) | bg < floor] <- floor
  bg
}

# Map lineages to readable coarse labels.
LINEAGE_COARSE <- c(T = "T cell", NK = "NK cell", B = "B cell",
                    Plasma = "Plasma cell", Monocyte = "Monocyte",
                    Macrophage = "Macrophage", DC = "Dendritic cell",
                    Neutrophil = "Neutrophil", Mast = "Mast cell",
                    Megakaryocyte = "Megakaryocyte/platelet",
                    Erythroid = "Erythroid cell", Epithelial = "Epithelial cell",
                    Endothelial = "Endothelial cell", Fibroblast = "Fibroblast",
                    Hepatocyte = "Hepatocyte", Cholangiocyte = "Cholangiocyte",
                    Pericyte = "Pericyte", Smooth_muscle = "Smooth muscle cell")

# Non-immune lineages are valid annotation outcomes and are labeled as non-immune.
NONIMMUNE_LINEAGES <- c("Epithelial", "Endothelial", "Fibroblast",
                        "Hepatocyte", "Cholangiocyte", "Pericyte",
                        "Smooth_muscle")

#' Recheck GPT labels using absolute detection and optional parent-compartment constraints.
#'
#' Rules, in priority order:
#' 1) Keep the GPT lineage if it is detected in the cluster.
#' 2) Otherwise, select the strongest detected lineage within allowed compartments when supplied.
#' 3) Otherwise, select another detected lineage if one is available.
#' 4) If none is detected, keep the GPT label and mark it as weak evidence.
#'
#' @param ann      Named vector mapping clusters to GPT subgroup labels.
#' @param mat      Expression matrix from the data layer.
#' @param groups   Cluster assignment for each cell.
#' @param allowed  Allowed lineages (for example, c("T", "NK")); NULL means unrestricted.
#' @param det_mean Minimum mean expression used for detection, together with det_pct.
#' @param det_pct  Minimum fraction of cells with detected expression.
#' @param fold_min Minimum enrichment over lineage background.
#' @param strong   Multiplier on det_mean for strong cross-compartment evidence.
#' @param override Whether to update ann when a conflicting lineage is detected.
#' @return List containing the possibly revised ann vector and a data.frame report.
sanity_check_lineage <- function(ann, mat, groups, allowed = NULL,
                                 det_mean = 0.6, det_pct = 0.7,
                                 fold_min = 1.5, strong = 1.5,
                                 bg_floor_fold = 0.10, override_margin = 2.0,
                                 fallback = NULL, override = TRUE) {
  sc <- cluster_lineage_scores(mat, groups)
  if (is.null(sc)) return(list(ann = ann, report = NULL))
  mn <- sc$mean; pc <- sc$pct
  bg <- lineage_background(mn)
  ln_cols <- colnames(mn)
  # Calculate fold enrichment over background.
  fold <- sweep(as.matrix(mn), 2, bg, "/")
  # A near-zero background can inflate fold values, so such lineages use the absolute-signal
  # criterion only.
  no_fold <- names(bg)[bg < bg_floor_fold]

  # Identify dense imputed matrices, which need different T/NK discrimination from sparse counts.
  imputed <- isTRUE(mean(mat == 0) < 0.05)
  # Use the CD3 complex (CD3D/CD3E/CD3G) to distinguish T cells from NK cells.
  # CD2, LCK, and CD247 are excluded because NK cells can express them too.
  t_core <- intersect(c("CD3D","CD3E","CD3G"), rownames(mat))
  t_level <- if (length(t_core) >= 2) {
    vapply(rownames(mn), function(k) {
      v <- mat[t_core, as.character(groups) == k, drop = FALSE]
      if (ncol(v) == 0) return(0)
      cm <- apply(v, 2, function(z) mean(sort(z, decreasing = TRUE)[1:min(2, length(z))]))
      mean(cm)
    }, numeric(1))
  } else NULL

  # Gamma-delta TCR genes (TRDC/TRDV/TRGV/TRGJ/TRDJ) support a gamma-delta T lineage,
  # even when CD3 transcript levels are low.
  gd_genes <- intersect(c("TRDC","TRDV1","TRDV2","TRDV3","TRGV2","TRGV3",
                          "TRGV8","TRGV9","TRGJ1","TRGJP","TRDJ1"), rownames(mat))
  gd_level <- if (length(gd_genes) >= 1) {
    vapply(rownames(mn), function(k) {
      v <- mat[gd_genes, as.character(groups) == k, drop = FALSE]
      if (ncol(v) == 0) return(0)
      mean(apply(v, 2, max))
    }, numeric(1))
  } else NULL
  # Require gamma-delta signal to be enriched over background; imputation can raise TRDC globally.
  gd_bg <- if (!is.null(gd_level)) max(0.05, stats::median(gd_level)) else NA_real_

  rep_df <- data.frame(cluster = rownames(mn),
                       gpt_subset = as.character(ann[rownames(mn)]),
                       gpt_lineage = NA_character_,
                       best_lineage = NA_character_,
                       best_mean = NA_real_, best_pct = NA_real_,
                       best_fold = NA_real_,
                       gpt_mean = NA_real_, gpt_pct = NA_real_,
                       action = "kept",
                       stringsAsFactors = FALSE)

  # A lineage is detected through either enrichment over background or a strong absolute signal.
  # The absolute-signal route is needed for a dominant lineage whose fold is close to 1.
  eligible <- function(k, ln) {
    if (is.null(ln) || !nzchar(ln) || !ln %in% ln_cols) return(FALSE)
    if (pc[k, ln] < det_pct) return(FALSE)
    enriched <- !(ln %in% no_fold) &&
      isTRUE(mn[k, ln] >= det_mean && fold[k, ln] >= fold_min)
    absolute <- isTRUE(mn[k, ln] >= det_mean * strong)
    enriched || absolute
  }
  absolute_strong <- function(k, ln) {
    if (is.null(ln) || !nzchar(ln) || !ln %in% ln_cols) return(FALSE)
    isTRUE(mn[k, ln] >= det_mean * strong && pc[k, ln] >= det_pct)
  }

  for (i in seq_len(nrow(rep_df))) {
    k <- rep_df$cluster[i]
    v_mn <- as.numeric(mn[k, ]); names(v_mn) <- ln_cols
    v_pc <- as.numeric(pc[k, ]); names(v_pc) <- ln_cols
    v_fd <- as.numeric(fold[k, ]); names(v_fd) <- ln_cols

    gl <- subset_to_lineage(rep_df$gpt_subset[i])
    gl <- if (length(gl)) gl[1] else NA_character_
    rep_df$gpt_lineage[i] <- gl
    if (!is.na(gl) && gl %in% ln_cols) {
      rep_df$gpt_mean[i] <- v_mn[[gl]]; rep_df$gpt_pct[i] <- v_pc[[gl]]
    }

    # Prefer the allowed compartments when constructing the candidate pool.
    pool <- if (!is.null(allowed)) intersect(allowed, ln_cols) else ln_cols
    if (length(pool) == 0) pool <- ln_cols

    elig <- pool[vapply(pool, function(x) eligible(k, x), logical(1))]

    # Gamma-delta T cells can express NK receptors, so T and NK signatures may both be detected.
    # For sparse matrices, CD3 expression helps distinguish T cells. Dense imputed matrices
    # need the T score to exceed its own background instead. Confirm a gamma-delta label only
    # when both the GPT label and gamma-delta-specific genes support it.
    gd_label <- grepl("gamma.?delta|γδ|gdT", rep_df$gpt_subset[i], ignore.case = TRUE)
    has_gd <- gd_label && !is.null(gd_level) && isTRUE(gd_level[[k]] >= 0.5)
    if (has_gd) elig <- unique(c(setdiff(elig, "NK"), "T"))
    if ("T" %in% elig && "NK" %in% elig) {
      drop_nk <- FALSE
      if (!is.null(t_level)) {
        # Use the same threshold for both sparse and imputed matrices.
        drop_nk <- if (imputed) isTRUE(v_fd[["T"]] >= 1.0) else isTRUE(t_level[[k]] >= 1.0)
      }
      if (drop_nk) elig <- setdiff(elig, "NK")
    }

    # 1) Keep a GPT label when it is supported across all lineages, even if it is outside
    #    the supplied parent compartment. Strong absolute evidence is sufficient; otherwise
    #    the detection fraction and enrichment criteria must also pass.
    if (!is.na(gl) && gl %in% ln_cols) {
      in_parent <- is.null(allowed) || gl %in% allowed
      strong_out <- absolute_strong(k, gl)
      if (in_parent || strong_out) {
        rep_df$best_lineage[i] <- gl
        rep_df$best_mean[i] <- v_mn[[gl]]; rep_df$best_pct[i] <- v_pc[[gl]]
        rep_df$best_fold[i] <- v_fd[[gl]]
        rep_df$action[i] <- if (in_parent) "kept" else "kept(strong,out-of-parent)"
        # Continue to compare labels within the parent compartment below.
        if (!in_parent) next
      }
    }
    # 2) Select the most enriched eligible lineage, but require a clear margin before
    #    replacing a GPT label.
    if (length(elig) > 0) {
      # Prefer the GPT label in a tie to avoid unstable changes.
      ord <- order(-v_fd[elig], elig != gl)
      b <- elig[ord[1]]
      gpt_ok <- !is.na(gl) && gl %in% elig
      if (gpt_ok && !identical(b, gl)) {
        gd <- v_fd[[gl]]; bd <- v_fd[[b]]
        # Near the fold cutoff, also consider the absolute difference.
        better <- (bd >= gd * override_margin) || (bd - gd >= override_margin)
        if (!better) b <- gl
      }
      rep_df$best_lineage[i] <- b
      rep_df$best_mean[i] <- v_mn[[b]]; rep_df$best_pct[i] <- v_pc[[b]]
      rep_df$best_fold[i] <- v_fd[[b]]
      rep_df$action[i] <- if (identical(b, gl)) "kept"
                          else paste0("override->", LINEAGE_COARSE[[b]])
      if (isTRUE(override) && !identical(b, gl)) ann[k] <- unname(LINEAGE_COARSE[[b]])
      next
    }
    # 4) If no lineage qualifies, fall back to the parent label or mark the evidence as weak.
    fb <- if (!is.null(fallback) && k %in% names(fallback)) fallback[[k]] else NULL
    rep_df$action[i] <- if (is.null(fb)) "weak->unspecified" else "weak->parent"
    if (isTRUE(override))
      ann[k] <- if (is.null(fb)) "Immune cell (unspecified)" else fb
  }
  list(ann = ann, report = rep_df)
}

#' Check label-marker agreement and correct common within-lineage classification errors.
#'
#' Lineage-level checks may not detect every subtype-level conflict. This function
#' uses markers to refine gamma-delta T, NK, T, and plasma-cell labels.
#'
#' @param ann     Named vector mapping clusters to labels.
#' @param markers FindAllMarkers output.
#' @param verbose Whether to print corrections.
#' @return Revised ann vector.
validate_label_markers <- function(ann, markers, verbose = TRUE) {
  mk <- split(markers$gene, as.character(markers$cluster))
  fixes <- character(0)
  for (k in names(ann)) {
    lb <- as.character(ann[k])
    g <- mk[[k]]; if (is.null(g)) next
    # Gamma-delta-specific genes include TRDC, TRDV*, TRGV*, TRGJ*, and TRDJ*.
    # TRGC1/TRGC2 alone are insufficient because TRGC2 can also occur in alpha-beta T cells.
    # TRAC/TRBC* support alpha-beta T-cell identity.
    gd_specific <- any(c("TRDC","TRDC_1") %in% g) ||
      any(grepl("^TR[GD][VJ]", g))
    # Use TRAC to exclude alpha-beta identity; TRBC transcripts can also occur in gamma-delta cells.
    ab_specific <- any(grepl("^TRA[CV]", g))
    # 1) A gamma-delta T label requires gamma-delta-specific genes and no alpha-beta-specific genes.
    if (grepl("gamma.?delta|γδ|gdT", lb, ignore.case = TRUE) &&
        (!gd_specific || ab_specific)) {
      ann[k] <- "T cell"
      fixes <- c(fixes, sprintf(
        "cl%s: %s -> T cell (gamma-delta-specific=%s, alpha-beta-specific=%s, genes=%s)",
        k, lb, gd_specific, ab_specific,
        paste(intersect(c("TRDC","TRDV1","TRDV2","TRGV9","TRGC1","TRGC2",
                          "TRAC","TRBC1","TRBC2"), g), collapse = "+")))
      next
    }
    # 2a) NK labels should not contain the mature T-cell CD3 complex.
    if (grepl("^NK cell|natural killer|CD56", lb, ignore.case = TRUE) &&
        any(c("CD3D","CD3E","CD3G") %in% g)) {
      ann[k] <- "T cell"
      fixes <- c(fixes, sprintf("cl%s: %s -> T cell (markers include CD3D/E/G)", k, lb))
      next
    }
    # 2b) A complete CD3 complex supports T-cell identity when the marker profile lacks
    # multiple myeloid identity genes. This helps correct cross-lineage label conflicts.
    cd3_hit <- sum(c("CD3D","CD3E","CD3G") %in% g)
    mye_id <- sum(c("CD68","CD163","MRC1","MSR1","MARCO","F13A1","CD14",
                    "CSF1R","LYZ","S100A8","S100A9") %in% g)
    # Use the lineage parser rather than a prefix regex because valid T-cell subtype labels
    # can begin with marker or state names rather than the words "T cell".
    ln_lb <- subset_to_lineage(lb)
    is_t_or_nk <- length(ln_lb) > 0 && !is.na(ln_lb[1]) && ln_lb[1] %in% c("T", "NK")
    if (!is_t_or_nk && cd3_hit >= 2 && mye_id < 2) {
      ann[k] <- "T cell"
      fixes <- c(fixes, sprintf(
        "cl%s: %s -> T cell (markers include %d CD3-complex genes: %s)",
        k, lb, cd3_hit,
        paste(intersect(c("CD3D","CD3E","CD3G"), g), collapse = "+")))
      next
    }
    # 3) Plasma-cell/plasmablast labels require at least one plasma-cell marker.
    #    Exclude "plasmacytoid": pDCs are dendritic cells despite the name.
    is_plasma_lbl <- grepl("plasmablast|plasma cell", lb, ignore.case = TRUE) &&
      !grepl("plasmacytoid", lb, ignore.case = TRUE)
    if (is_plasma_lbl &&
        !any(c("MZB1","JCHAIN","IGJ","IGHG1","IGHG2","IGHG3","IGHG4","IGKC",
               "IGLC1","IGLC2","SDC1","XBP1") %in% g)) {
      ann[k] <- "B cell"
      fixes <- c(fixes, sprintf("cl%s: %s -> B cell (plasma-cell markers absent)", k, lb))
      next
    }
  }
  if (verbose && length(fixes)) {
    message("  [label check] Corrected ", length(fixes), " clusters whose labels conflicted with markers:")
    for (f in fixes) message("    ", f)
  }
  ann
}

#' Annotate clustered cells with GPTCelltype.
#' @param so        Seurat object with Idents or so$cluster_use set.
#' @param organ     Organ identifier used in output filenames.
#' @param tissue    English tissue description used in the prompt.
#' @param outdir    Output directory.
#' @param ...       Additional arguments passed through to helper functions.
annotate_clusters <- function(so, organ, tissue, outdir,
                              topgenenumber = 12,
                              max_cells_per_ident = 300,
                              min_cluster_cells = 20,
                              min_expr = 0.25,
                              use_lineage_hint = TRUE,
                              use_vocab = FALSE,
                              use_sanity = TRUE,
                              use_label_check = TRUE,
                              sanity_det_mean = 0.6,
                              sanity_det_pct = 0.7,
                              sanity_fold_min = 1.5,
                              parent_compartments = NULL,
                              dry_run = FALSE,
                              verbose = TRUE) {
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  if (is.null(so$cluster_use)) {
    if ("cluster_use" %in% colnames(so@meta.data)) {
      so$cluster_use <- so$cluster_use
    } else {
      so$cluster_use <- Idents(so)
    }
  }
  so$cluster_use <- factor(as.character(so$cluster_use))
  Idents(so) <- "cluster_use"

  # Exclude clusters that are too small for marker detection.
  tb <- table(so$cluster_use)
  tiny <- names(tb)[tb < min_cluster_cells]
  big <- colnames(so)[!as.character(so$cluster_use) %in% tiny]
  if (length(big) == 0) big <- colnames(so)
  so_mk <- if (length(big) < ncol(so)) subset(so, cells = big) else so
  Idents(so_mk) <- "cluster_use"
  if (verbose) {
    message("  Clusters used for marker detection: ", length(levels(droplevels(so_mk$cluster_use))),
            if (length(tiny)) paste0(" (skipped ", length(tiny), " small clusters)") else "")
  }

  mk_args <- list(object = so_mk, only.pos = TRUE, min.pct = 0.25,
                  logfc.threshold = 0.25, verbose = FALSE)
  if (!is.null(max_cells_per_ident)) mk_args$max.cells.per.ident <- max_cells_per_ident
  # Exclude TCR/BCR variable regions and noncoding genes to avoid treating clonotype variation as cell-type signal.
  feat <- rownames(so_mk)[!grepl(noise_gene_pattern, rownames(so_mk))]
  if (length(feat) > 100) mk_args$features <- feat
  markers <- do.call(Seurat::FindAllMarkers, mk_args)
  if (is.null(markers) || nrow(markers) == 0) stop("FindAllMarkers returned no markers")
  markers <- filter_noise_genes(markers)
  write.csv(markers, file.path(outdir, paste0(organ, "_cluster_markers.csv")))

  # ---- Calculate mean expression for each (cluster, gene) pair ----
  # FindAllMarkers reports detection fractions and log-fold changes, not absolute expression.
  # Cluster means provide an additional filter when normalized or imputed matrices are used.
  expr_mean <- NULL
  md <- tryCatch(SeuratObject::LayerData(so_mk,
                  assay = SeuratObject::DefaultAssay(so_mk), layer = "data"),
                 error = function(e) NULL)
  if (!is.null(md) && nrow(md) > 0) {
    expr_mean <- Matrix::rowMeans(md)
    ucl <- unique(as.character(markers$cluster))
    cl_all <- as.character(so_mk$cluster_use); names(cl_all) <- colnames(so_mk)
    gm <- vapply(ucl, function(k) {
      cells <- names(cl_all)[cl_all == k]
      if (length(cells) < 2) return(rep(0, nrow(md)))
      Matrix::rowMeans(md[, cells, drop = FALSE])
    }, numeric(nrow(md)))
    colnames(gm) <- ucl
    gi <- match(as.character(markers$gene), rownames(md))
    ci <- match(as.character(markers$cluster), ucl)
    markers$mean_in_cluster <- ifelse(is.na(gi) | is.na(ci), NA_real_,
                                      gm[cbind(gi, ci)])
    if (verbose) {
      cat(sprintf("  Cluster mean: median %.3f; markers below %.2f: %.1f%%\n",
                  stats::median(markers$mean_in_cluster, na.rm = TRUE),
                  min_expr,
                  100 * mean(markers$mean_in_cluster < min_expr, na.rm = TRUE)))
    }
  }

  # Lineage reference panel.
  #
  # Prefer parent compartments supplied by the caller. If absent, infer lineages from
  # marker genes and existing labels.
  lineage_hint <- ""; lineages <- character(0)
  if (isTRUE(use_lineage_hint)) {
    lineages <- if (!is.null(parent_compartments) && length(parent_compartments) > 0) {
      as.character(parent_compartments)
    } else {
      infer_lineages(markers$gene,
                     if ("ident" %in% colnames(so@meta.data))
                       as.character(so$ident) else character(0))
    }
    # Map supported parent-compartment labels to keys available in lineage_marker_reference.
    hint_keys <- unique(unlist(lapply(lineages, function(x) switch(
      x,
      Plasma = "B", Neutrophil = "Granulocyte", Mast = "Granulocyte",
      Megakaryocyte = character(0), Erythroid = character(0),
      Epithelial = character(0), Endothelial = character(0),
      Fibroblast = character(0),
      x))))
    lineage_hint <- build_lineage_hint(hint_keys)
    if (verbose && length(lineages))
      message("  Lineage reference: ", paste(lineages, collapse = ", "),
              if (!is.null(parent_compartments)) " (from parent compartments)" else " (inferred from markers)")
  }

  allowed_labels <- if (isTRUE(use_vocab)) {
    v <- c("Naive CD4+ T cell","Memory CD4+ T cell","Th1 cell","Th2 cell","Th17 cell",
           "Tfh cell","Treg","Naive CD8+ T cell","Effector memory CD8+ T cell",
           "Cytotoxic CD8+ T cell","Exhausted CD8+ T cell","MAIT cell",
           "Gamma-delta T cell","Proliferating T cell","Double-negative T cell",
           "CD56bright NK cell","CD56dim NK cell","NKT cell","ILC",
           "Naive B cell","Memory B cell","Germinal center B cell","Plasmablast",
           "Plasma cell","Classical monocyte","Non-classical monocyte",
           "Intermediate monocyte","M1 macrophage","M2 macrophage",
           "Tumor-associated macrophage","Kupffer cell","Alveolar macrophage",
           "Microglia","cDC1","cDC2","Conventional dendritic cell",
           "Plasmacytoid dendritic cell","Langerhans cell","Neutrophil",
           "Eosinophil","Basophil","Mast cell","M-MDSC","G-MDSC (PMN-MDSC)",
           "Proliferating myeloid cell","Proliferating lymphocyte",
           "Epithelial cell","Endothelial cell","Fibroblast","Tumor cell")
    v
  } else character(0)

  if (isTRUE(dry_run)) {
    pr <- gptcelltype_immune(markers, tissuename = tissue,
                             topgenenumber = topgenenumber,
                             allowed_labels = allowed_labels,
                             lineage_hint = lineage_hint,
                             report_markers = TRUE,
                             expr_mean = expr_mean, min_expr = min_expr,
                             project_dir = PROJ_DIR, return_prompt = TRUE)
    writeLines(pr, file.path(outdir, paste0(organ, "_annotate_prompt.txt")))
    message("  dry-run: prompt saved")
    return(invisible(NULL))
  }

  cfg <- get_api_config(PROJ_DIR)
  ann <- gptcelltype_immune(markers, tissuename = tissue,
                            topgenenumber = topgenenumber,
                            allowed_labels = allowed_labels,
                            lineage_hint = lineage_hint,
                            report_markers = TRUE,
                            expr_mean = expr_mean, min_expr = min_expr,
                            cfg = cfg, project_dir = PROJ_DIR, verbose = verbose)
  raw_ann  <- attr(ann, "raw_labels")
  support  <- attr(ann, "supporting_markers")

  # Use the original ident as a fallback for clusters without markers.
  top_genes <- tapply(markers$gene, as.character(markers$cluster),
                      function(g) paste(head(g, 10), collapse = ","))
  for (cl in setdiff(levels(factor(so_mk$cluster_use)), names(top_genes))) {
    if ("ident" %in% colnames(so_mk@meta.data)) {
      ids <- as.character(so_mk$ident[so_mk$cluster_use == cl])
      ann[cl] <- names(sort(table(ids), decreasing = TRUE))[1]
    }
  }
  ann[is.na(ann)] <- "Immune cell (unspecified)"

  # ---- Check label/marker consistency and correct within-lineage conflicts ----
  if (isTRUE(use_label_check))
    ann <- validate_label_markers(ann, markers, verbose = verbose)

  # ---- Check lineage consistency using absolute detection ----
  # Use absolute expression and detection fraction rather than between-cluster z-scores.
  sc_report <- NULL
  if (isTRUE(use_sanity)) {
    mat_data <- tryCatch({
      m <- SeuratObject::LayerData(so, assay = SeuratObject::DefaultAssay(so),
                                   layer = "data")
      if (is.null(m) || nrow(m) == 0) stop("no data layer")
      m
    }, error = function(e) {
      if (verbose) message("  [check] Data layer unavailable; skipping lineage validation: ", conditionMessage(e))
      NULL
    })
    if (!is.null(mat_data)) {
      sig_genes <- unique(unlist(lineage_core_signatures))
      keep_g <- intersect(sig_genes, rownames(mat_data))
      if (length(keep_g) >= 10) {
        # Use the majority original ident as a fallback when no lineage is detected.
        fb <- NULL
        if ("ident" %in% colnames(so@meta.data)) {
          ids <- as.character(so$ident); names(ids) <- colnames(so)
          cl_all <- as.character(so$cluster_use)
          fb <- vapply(sort(unique(cl_all)), function(k) {
            x <- ids[cl_all == k]
            if (!length(x)) return(NA_character_)
            names(sort(table(x), decreasing = TRUE))[1]
          }, character(1))
          fb <- fb[!is.na(fb)]
        }
        sc <- sanity_check_lineage(ann, mat_data[keep_g, , drop = FALSE],
                                   so$cluster_use,
                                   allowed = parent_compartments,
                                   det_mean = sanity_det_mean,
                                   det_pct = sanity_det_pct,
                                   fold_min = sanity_fold_min,
                                   fallback = fb)
        ann <- sc$ann
        sc_report <- sc$report
        if (!is.null(sc_report)) {
          write.csv(sc_report,
                    file.path(outdir, paste0(organ, "_lineage_check.csv")),
                    row.names = FALSE)
          n_ov <- sum(sc_report$action != "kept")
          if (verbose) {
            message("  [check] Lineage review complete; revised ", n_ov, " clusters")
            if (n_ov) {
              ov <- sc_report[sc_report$action != "kept", ]
              for (i in seq_len(nrow(ov)))
                message("    cluster ", ov$cluster[i], ": ",
                        ov$gpt_subset[i], " -> ", ov$action[i],
                        " (best evidence=", ov$best_lineage[i],
                        " mean ", round(ov$best_mean[i], 2),
                        " pct ", round(ov$best_pct[i], 2), ")")
            }
          }
        }
      }
    }
  }

  hz <- harmonize_labels(ann)
  # harmonize_labels returns an unnamed vector; restore names in input order so mapped[names(ann)] works.
  mapped <- setNames(as.character(hz$harmonized_subset), names(ann))
  lev_of <- setNames(as.character(hz$resolution), names(ann))
  unmapped <- unique(hz$raw[!hz$matched])
  if (length(unmapped) && verbose)
    message("  [notice] Labels not matched to the standard vocabulary: ", paste(unmapped, collapse = " | "))

  # Cluster-level output.
  cl_df <- data.frame(
    cluster = names(ann),
    gpt_subset = as.character(ann),
    harmonized = as.character(mapped[names(ann)]),
    level = as.character(lev_of[names(ann)]),
    supporting_markers = as.character(support[names(ann)]),
    raw_gpt_output = as.character(raw_ann[names(ann)]),
    n_cells = as.integer(table(as.character(so_mk$cluster_use))[names(ann)]),
    stringsAsFactors = FALSE)
  write.csv(cl_df, file.path(outdir, paste0(organ, "_cluster_annotation.csv")),
            row.names = FALSE)

  # Cell-level output.
  idx <- match(as.character(so$cluster_use), names(ann))
  cell_ann <- rep("Immune cell (unspecified)", ncol(so)); names(cell_ann) <- colnames(so)
  cell_ann[!is.na(idx)] <- as.character(ann[idx[!is.na(idx)]])
  write.csv(data.frame(cell = names(cell_ann), gpt_subset = unname(cell_ann),
                       stringsAsFactors = FALSE),
            file.path(outdir, paste0(organ, "_gpt_annotation.csv")), row.names = FALSE)

  # Use harmonized labels in the RDS/final table so fallback idents do not create duplicate categories.
  cell_ann_h <- rep("Immune cell (unspecified)", ncol(so)); names(cell_ann_h) <- colnames(so)
  hz_map <- setNames(as.character(mapped), names(ann))
  ok <- !is.na(idx)
  cell_ann_h[ok] <- hz_map[as.character(so$cluster_use)[ok]]
  cell_ann_h[is.na(cell_ann_h)] <- "Immune cell (unspecified)"

  message("  Annotation complete: ", length(unique(ann)), " subgroups")
  list(cluster_table = cl_df, cell_annotation = cell_ann_h,
       cell_annotation_raw = cell_ann,
       lineages = lineages, unmapped = unmapped)
}

# ---------- Merge retained subgroups with new annotations ----------

#' Create a complete subgroup table that can be written back to a Seurat object.
#' @param plan_file Annotation plan CSV containing cell, immune_subset_harmonized,
#'                  need_annotate, and is_immune columns.
#' @param cell_ann  New cell-level annotations.
#' @param organ     Organ identifier.
#' @param outdir    Output directory.
merge_with_plan <- function(plan_file, cell_ann, organ, outdir,
                            verbose = TRUE) {
  plan <- read.csv(plan_file, stringsAsFactors = FALSE)
  plan$immune_subset_final <- plan$immune_subset_harmonized
  idx <- match(plan$cell, names(cell_ann))
  hit <- !is.na(idx)
  plan$immune_subset_final[hit] <- as.character(cell_ann[idx[hit]])
  miss <- is.na(plan$immune_subset_final)
  plan$immune_subset_final[miss & !plan$is_immune] <- "Non-immune (other)"
  plan$immune_subset_final[miss] <- "Immune cell (unspecified)"
  out <- plan[, c("cell", "immune_subset_final", "current_label",
                  "current_resolution", "need_annotate", "is_immune")]
  write.csv(out, file.path(outdir, paste0(organ, "_immune_subset_final.csv")),
            row.names = FALSE)
  if (verbose) {
    tb <- sort(table(out$immune_subset_final), decreasing = TRUE)
    message("  Final subgroup distribution:")
    for (i in seq_along(tb)) message(sprintf("    %-34s %6d", names(tb)[i], tb[i]))
  }
  out
}

#' Write subgroup annotations to a new copy of the final RDS.
write_annotated_rds <- function(final_rds, subset_final, organ,
                                out_dir_name = "GPTCelltype", verbose = TRUE) {
  obj <- readRDS(final_rds)
  ann <- setNames(subset_final$immune_subset_final, subset_final$cell)
  obj$immune_subset <- as.character(ann[colnames(obj)])
  obj$celltype_gpt <- obj$immune_subset
  obj$annotation_source <- ifelse(colnames(obj) %in% subset_final$cell,
                                  "gpt_subset_annotation", "none")
  d <- file.path(dirname(final_rds), out_dir_name)
  dir.create(d, showWarnings = FALSE, recursive = TRUE)
  out <- file.path(d, paste0(tools::file_path_sans_ext(basename(final_rds)),
                             "_immuneAnno.rds"))
  saveRDS(obj, out, compress = "gzip")
  if (verbose) message("  Wrote RDS copy: ", out,
                       " (", round(file.size(out) / 1024^3, 2), " GB)")
  invisible(out)
}

# ============================================================
# Support for reading full upstream Seurat objects.
# Load raw counts and metadata once, then reuse them for lineage annotation.
# ============================================================

#' Load counts and metadata from an upstream RDS, optionally selecting cells and metadata columns.
#' @param rds       Path to the upstream RDS.
#' @param cells     Optional cell names to retain; NULL keeps all cells.
#' @param meta_cols Optional metadata columns to retain; NULL keeps all columns.
#' @param assay     Assay name.
#' @param layer     Assay layer to load (default: counts).
#' @param verbose   Whether to print progress messages.
read_upstream <- function(rds, cells = NULL, meta_cols = NULL,
                          assay = "RNA", layer = "counts", verbose = TRUE) {
  if (!file.exists(rds)) stop("Upstream RDS does not exist: ", rds)
  if (verbose) message("  Reading upstream object: ", basename(rds))
  o <- readRDS(rds)
  n_total <- ncol(o)
  an <- tryCatch(Assays(o), error = function(e) character(0))
  if (!assay %in% an) {
    if ("RNA" %in% an) assay <- "RNA" else assay <- an[1]
  }
  m <- tryCatch(SeuratObject::LayerData(o, assay = assay, layer = layer),
                error = function(e) NULL)
  if (is.null(m) || nrow(m) == 0)
    m <- tryCatch(SeuratObject::LayerData(o, assay = assay, layer = "data"),
                  error = function(e) NULL)
  if (is.null(m) || nrow(m) == 0) stop("Upstream object has no usable expression matrix: ", rds)
  md <- o@meta.data
  cn <- colnames(o)
  rm(o); gc(verbose = FALSE)

  if (!is.null(cells)) {
    idx <- match(cells, cn)
    ok <- !is.na(idx)
    if (sum(ok) == 0) {
      # Fall back to matching normalized cell names.
      idx <- match(normalize_cell_names(cells), normalize_cell_names(cn))
      ok <- !is.na(idx)
    }
    if (sum(ok) == 0) stop("No target cells were found in the upstream object")
    m <- m[, idx[ok], drop = FALSE]
    cn <- cn[idx[ok]]
    md <- md[idx[ok], , drop = FALSE]
    if (verbose) message("  Selected cells: ", sum(ok), "/", length(cells))
  }
  if (!is.null(meta_cols))
    md <- md[, intersect(meta_cols, colnames(md)), drop = FALSE]

  if (verbose) {
    v <- if (inherits(m, "dgCMatrix")) m@x else as.vector(m)
    message("  Matrix: ", nrow(m), " x ", ncol(m),
            "  Integer fraction ", round(mean(abs(v - round(v)) < 1e-8), 3),
            "  max ", round(max(v), 1))
  }
  list(counts = m, meta = md, n_total = n_total)
}

#' Cluster a cell subset and return a Seurat object with cluster_use.
#'
#' @param counts   Raw count matrix (genes x cells).
#' @param meta     Metadata aligned with the columns of counts.
#' @param resolution Clustering resolution.
#' @param npcs/dims Number of PCA dimensions.
#' @param harmony  Whether to apply Harmony batch correction using batch_col.
#' @param batch_col Batch column in metadata.
#' @param verbose  Whether to print progress messages.
cluster_subset <- function(counts, meta, resolution = 0.8, npcs = 30,
                           dims = 1:20, harmony = FALSE, batch_col = NULL,
                           project = "subset", seed = 42, verbose = TRUE) {
  # Set the random seed explicitly because variable-feature selection, PCA,
  # and clustering include stochastic steps. A fixed seed makes results
  # reproducible across repeated runs.
  set.seed(seed)
  so <- make_seurat(counts, project = project,
                    meta.data = meta[colnames(counts), , drop = FALSE],
                    verbose = verbose)
  so <- Seurat::FindVariableFeatures(so, nfeatures = 2000, verbose = FALSE)
  # Scale only highly variable genes to avoid creating a dense all-gene matrix;
  # PCA also uses only the selected variable genes.
  so <- Seurat::ScaleData(so, features = Seurat::VariableFeatures(so),
                          verbose = FALSE)
  so <- Seurat::RunPCA(so, npcs = npcs, verbose = FALSE)
  use_dims <- dims
  if (isTRUE(harmony)) {
    if (is.null(batch_col) || !batch_col %in% colnames(so@meta.data))
      stop("Harmony requires a valid batch_col")
    if (!requireNamespace("harmony", quietly = TRUE)) {
      if (verbose) message("  [Warning] harmony is not installed; proceeding without correction")
    } else {
      so <- harmony::RunHarmony(so, group.by.vars = batch_col,
                                reduction.use = "pca", verbose = FALSE)
      use_dims <- dims
      so <- Seurat::FindNeighbors(so, reduction = "harmony", dims = use_dims,
                                  verbose = FALSE)
      so <- Seurat::FindClusters(so, resolution = resolution, verbose = FALSE)
      so$cluster_use <- as.character(so$seurat_clusters)
      if (verbose) message("  Clustering complete (Harmony): ",
                           length(unique(so$cluster_use)), " clusters")
      return(so)
    }
  }
  so <- Seurat::FindNeighbors(so, dims = use_dims, verbose = FALSE)
  so <- Seurat::FindClusters(so, resolution = resolution, verbose = FALSE)
  so$cluster_use <- as.character(so$seurat_clusters)
  if (verbose) message("  Clustering complete: ", length(unique(so$cluster_use)), " clusters")
  so
}

#' Annotate GPT subgroups by lineage, clustering and prompting each lineage separately.
#'
#' Separate lineage-specific clustering reduces the effect of broad expression
#' differences between lineages and limits cross-lineage marker interference.
#' Each prompt then contains cells from a single lineage.
#'
#' @param counts    Raw count matrix (genes x cells).
#' @param meta      Cell metadata.
#' @param lineage_of Named vector mapping cells to lineage labels.
#' @param lineages  Lineages to process, in order.
#' @param tissue    Tissue name included in the prompt.
#' @param organ     Organ name used as an output prefix.
#' @param outdir    Output directory.
#' @param parent_compartments Named list mapping each lineage to allowed compartments.
#' @param ...       Additional arguments passed to cluster_subset / annotate_clusters.
#' @return data.frame(cell, lineage_block, subtype, cluster)
annotate_by_lineage <- function(counts, meta, lineage_of, lineages, tissue, organ,
                                outdir, res_by_lineage = NULL, min_cells = 50,
                                parent_compartments = NULL, batch_col = NULL,
                                use_harmony = FALSE, seed = 42,
                                verbose = TRUE, ...) {
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  # dry_run is passed through ... to annotate_clusters(); this function also
  # needs to know about it to avoid building a data frame without annotations.
  .dry_run <- isTRUE(list(...)$dry_run)
  # as.character() drops names, so save and restore them before selecting cells
  # by lineage.
  .nm <- names(lineage_of)
  lineage_of <- as.character(lineage_of)
  names(lineage_of) <- .nm
  out <- list()
  al <- character(0)
  for (ln in lineages) {
    cells <- names(lineage_of)[!is.na(lineage_of) & lineage_of == ln]
    cells <- intersect(cells, colnames(counts))
    if (length(cells) < min_cells) {
      if (verbose) message("\n[", ln, "] only ", length(cells),
                           " cells; skipping (minimum ", min_cells, ")")
      next
    }
    if (verbose) message("\n========== Lineage ", ln, " (", length(cells),
                         " cells) ==========")
    res <- if (!is.null(res_by_lineage) && ln %in% names(res_by_lineage))
      res_by_lineage[[ln]] else 0.8
    so <- cluster_subset(counts[, cells, drop = FALSE],
                         meta[cells, , drop = FALSE],
                         resolution = res, harmony = use_harmony,
                         batch_col = batch_col, seed = seed,
                         project = paste0(organ, "_", gsub("[^A-Za-z0-9]", "", ln)),
                         verbose = verbose)
    pc <- if (!is.null(parent_compartments) && ln %in% names(parent_compartments))
      parent_compartments[[ln]] else NULL
    an <- annotate_clusters(so, organ = paste0(organ, "_", gsub("[^A-Za-z0-9]", "", ln)),
                            tissue = tissue, outdir = outdir,
                            parent_compartments = pc, ...
                            )
    # In dry-run mode, annotate_clusters() writes the prompt and returns NULL
    # without cell annotations. Skip data-frame construction and continue so
    # each lineage prompt is written before the caller exits.
    if (.dry_run) next
    df <- data.frame(cell = colnames(so),
                     lineage_block = ln,
                     subtype = as.character(an$cell_annotation[colnames(so)]),
                     cluster = as.character(so$cluster_use),
                     stringsAsFactors = FALSE)
    out[[ln]] <- df
    al <- c(al, an$cell_annotation[colnames(so)])
  }
  if (length(out) == 0) return(NULL)
  res <- do.call(rbind, out)

  # Reconcile input lineage blocks with the final annotations. Coarse input
  # labels can contain cells from other lineages, so infer the lineage from
  # the final subtype and update the block when the two disagree.
  res$lineage_input <- res$lineage_block
  ln_true <- subset_to_lineage(res$subtype)
  blk <- rep(NA_character_, length(ln_true))
  blk[ln_true %in% c("T", "NK")] <- "T_NK"
  blk[ln_true %in% c("Monocyte", "Macrophage", "DC", "Neutrophil", "Mast",
                     "Megakaryocyte", "Erythroid")] <- "Myeloid"
  blk[ln_true %in% c("B", "Plasma")] <- "B_Plasma"
  blk[ln_true %in% c("Epithelial", "Endothelial", "Fibroblast")] <- "Non_immune"
  changed <- !is.na(blk) & blk != res$lineage_block
  res$lineage_block[changed] <- blk[changed]
  n_chg <- sum(changed)
  if (verbose && n_chg > 0) {
    message("\n  [Lineage correction] ", n_chg,
            " cells had annotations inconsistent with their input lineage; updated from annotations")
    tb <- table(res$lineage_input[changed], res$lineage_block[changed])
    print(tb)
  }
  res
}

#' Assign a coarse lineage to each cell from signatures without an original cell_type.
#'
#' This is useful when counts and cell annotations come from separate objects
#' and cell barcodes are not unique across samples. It avoids an unreliable
#' cross-object join by assigning coarse lineages directly from signatures.
#'
#' @param counts Raw count matrix (genes x cells).
#' @param sig    List mapping lineage names to gene vectors.
#' @param topk   Number of top genes averaged per cell.
#' @param min_level Scores below this threshold are assigned to Unassigned.
#' @return Named vector mapping cells to lineage labels.
assign_coarse_lineage <- function(counts, sig = lineage_core_signatures,
                                  topk = 3, min_level = 0.5,
                                  margin = 1.2, verbose = TRUE) {
  present <- lapply(sig, function(g) intersect(g, rownames(counts)))
  keep <- names(present)[vapply(present, length, integer(1)) >= 3]
  if (length(keep) == 0) stop("No usable lineage signatures were found")
  sc <- matrix(0, nrow = ncol(counts), ncol = length(keep),
               dimnames = list(colnames(counts), keep))
  for (ln in keep) {
    g <- present[[ln]]
    v <- as.matrix(counts[g, , drop = FALSE])
    kk <- min(topk, nrow(v))
    sc[, ln] <- apply(v, 2, function(z) mean(sort(z, decreasing = TRUE)[1:kk]))
  }
  ord1 <- max.col(sc, ties.method = "first")
  best <- keep[ord1]
  lvl <- sc[cbind(seq_len(nrow(sc)), ord1)]
  # Score of the second-best lineage, used for the margin threshold.
  sc2 <- sc
  sc2[cbind(seq_len(nrow(sc)), ord1)] <- -Inf
  second <- apply(sc2, 1, max)

  # Apply a score-margin threshold to reduce ambiguous assignments when
  # lineage signatures share genes or background expression elevates scores.
  weak <- lvl < min_level | (lvl < second * margin)
  best[weak] <- "Unassigned"
  names(best) <- rownames(sc)
  if (verbose) {
    message("  Per-cell coarse lineage (margin=", margin, "):")
    print(table(best))
    message("  Assigned to Unassigned due to insufficient margin: ", sum(weak), " (",
            round(100 * mean(weak), 1), "%)")
  }
  best
}

#' Write lineage-block annotations to a copy of the upstream object.
write_upstream_annotated <- function(upstream_rds, ann_df, organ,
                                     col_name = "immune_subset_gpt",
                                     label_col = NULL,
                                     out_dir_name = "GPTCelltype",
                                     verbose = TRUE) {
  obj <- readRDS(upstream_rds)
  # Annotation tables may use different label-column names, so identify the
  # available label column automatically before updating metadata.
  if (is.null(label_col)) {
    cand <- c("immune_subset", "subtype", "immune_subset_final", "label")
    label_col <- cand[cand %in% colnames(ann_df)][1]
  }
  if (is.na(label_col) || is.null(label_col))
    stop("No label column found in ann_df. Available columns: ", paste(colnames(ann_df), collapse = ", "))
  lbl <- as.character(ann_df[[label_col]])
  cell_col <- if ("cell" %in% colnames(ann_df)) "cell" else colnames(ann_df)[1]
  cells <- as.character(ann_df[[cell_col]])
  if (verbose) message("  Label column: ", label_col, "; cell column: ", cell_col)

  v <- rep(NA_character_, ncol(obj))
  names(v) <- colnames(obj)
  idx <- match(cells, names(v))
  ok <- !is.na(idx)
  if (verbose) message("  Matched in RDS: ", sum(ok), "/", length(cells),
                       " (", round(100 * sum(ok) / max(1, length(cells)), 2), "%)")
  if (sum(ok) > 0) v[idx[ok]] <- lbl[ok]
  obj@meta.data[[col_name]] <- unname(v)
  d <- file.path(dirname(upstream_rds), out_dir_name)
  dir.create(d, showWarnings = FALSE, recursive = TRUE)
  out <- file.path(d, paste0(tools::file_path_sans_ext(basename(upstream_rds)),
                             "_", col_name, ".rds"))
  saveRDS(obj, out, compress = "gzip")
  if (verbose) message("  Wrote RDS copy: ", out,
                       " (", round(file.size(out) / 1024^3, 2), " GB)")
  invisible(out)
}
