# ============================================================
#  subset_screen.R - Immune-subgroup screening, transfer, and annotation planning
#
#  Three decisions:
#    migrate  - existing subgroup labels are harmonized and exported for RDS transfer;
#    partial  - some labels are fine-grained while others need refinement; and
#    annotate - only coarse labels are available, so all selected cells need annotation.
#
#  Harmonized labels use standard_subsets from subset_taxonomy.R.
# ============================================================

suppressPackageStartupMessages({ library(Seurat); library(Matrix) })

# ---------- Basic utilities ----------

#' Normalize cell names using the convention from seurat2arrow.
#'   meta_data$new_barcode <- gsub("-", ".", rownames(meta_data))
#'   pbmc <- RenameCells(pbmc, new.names = meta_data$new_barcode)
#' Cell names have hyphens replaced with periods when the final Seurat object is
#' created, so a QC-stage name such as "AAACCTGCACAGTCGC-1_sample" maps to
#' "AAACCTGCACAGTCGC.1_sample" in the final object.
normalize_cell_names <- function(x) gsub("-", ".", x)

#' Exclude columns that are not cell annotations (sample, group, QC, or cluster fields).
exclude_cols <- function(md) {
  cols <- colnames(md)
  low <- tolower(cols)
  exact <- c("orig.ident", "sample", "sample_origin", "barcode", "cell",
             "id", "patient", "group", "age", "phase", "site", "stage",
             "virus", "seurat_clusters", "cluster_id_2", "old.ident",
             "site_cluster", "sex", "gender", "race", "split", "split_last",
             "ori.group", "treatment", "response", "time", "status",
             "row", "row.names", "x", "v1", "x1")
  prefix <- c("res.", "rna_snn_res", "ncount_", "nfeature_", "percent",
              "s.score", "g2m.score", "sen_")
  # Exclude names that indicate sample, batch, structural, score, module, or cluster fields.
  name_pat <- paste0(
    "score|marker|module|infomap|embed|snn_res|^integrated|^clusters?$|",
    "^donor|^batch|^library|^experiment|^specimen|^condition|^region|",
    "^location|^laterality|^tissue_type|^race|^assay|^state|^structure$|^id$"
  )
  drop <- low %in% exact |
    Reduce(`|`, lapply(prefix, function(p) startsWith(low, p))) |
    grepl(name_pat, low)
  cols[!drop]
}

#' Identify immune cells from labels.
#' Prefer harmonize_labels(), which handles forms such as mono/marco and
#' T_CD4_fh; use the regex only as a fallback.
immune_mask_from_labels <- function(md, col) {
  if (!col %in% colnames(md)) return(rep(TRUE, nrow(md)))
  hz <- harmonize_labels(md[[col]])
  keep <- hz$matched & !is.na(hz$harmonized_subset) &
          is_immune_subset(hz$harmonized_subset)
  keep[is.na(keep)] <- FALSE
  if (mean(keep) < 0.01) return(rep(TRUE, nrow(md)))
  keep
}

#' Determine immune status from coarse labels when harmonization is unavailable.
immune_label_pattern <- paste0(
  "^(t|t/nk|t cell|t cells|nk|nk cell|nk cells|nkt|",
  "mono|monos|monocyte|monocytes|mono/macro|mono/marco|macro|marco|macrophage|macrophages|",
  "den|dc|dcs|dendritic|dendritic cell|dendritic cells|",
  "b|b cell|b cells|plasma|plasma cell|plasma cells|",
  "mast|mast cell|mast cells|neutrophil|neutrophils|",
  "basophil|basophils|eosinophil|eosinophils|",
  "immune|immune cell|immune cells|lymphocyte|lymphocytes|leukocyte|leukocytes)$"
)
is_immune_label <- function(x) grepl(immune_label_pattern, tolower(trimws(as.character(x))))

detect_immune_cells <- function(md, ident_col = "ident") {
  if (!ident_col %in% colnames(md)) return(rep(TRUE, nrow(md)))
  x <- as.character(md[[ident_col]])
  # 1) Labels recognized by the standard vocabulary.
  hz <- harmonize_labels(x)
  m1 <- hz$matched & !is.na(hz$harmonized_subset) &
        is_immune_subset(hz$harmonized_subset)
  m1[is.na(m1)] <- FALSE
  # 2) Regex fallback, including mono/marco and mono/macro forms.
  m2 <- is_immune_label(x)
  m2[is.na(m2)] <- FALSE
  m <- m1 | m2
  if (sum(m) == 0) rep(TRUE, nrow(md)) else m
}


# ---------- Column scoring ----------

#' Score one candidate annotation column.
score_column <- function(md, col, immune_mask,
                         min_coverage = 0.6, min_fine = 4, min_fine_frac = 0.6) {
  x <- md[[col]]
  if (!(is.character(x) || is.factor(x))) return(NULL)
  hz <- harmonize_labels(x)
  s <- score_vectors(hz$harmonized_subset, hz$resolution, x, immune_mask)
  if (is.null(s)) return(NULL)
  cbind(data.frame(column = col, stringsAsFactors = FALSE), s)
}

#' Calculate scores from harmonized-subset, resolution, and raw-label vectors.
score_vectors <- function(lab, res, raw, immune_mask,
                          min_coverage = 0.6, min_fine = 4, min_fine_frac = 0.6) {
  imm <- immune_mask
  if (sum(imm) == 0) imm <- rep(TRUE, length(lab))
  labeled <- !is.na(lab) & res != "missing"
  if (sum(labeled) == 0) return(NULL)
  cov <- mean(labeled[imm])
  fine <- labeled & res == "fine"
  fine_frac <- if (sum(labeled[imm]) > 0) mean(fine[imm]) else 0
  n_fine <- length(unique(lab[fine]))
  n_distinct <- length(unique(lab[labeled]))
  has_myeloid_fine <- any(fine & lab %in% myeloid_fine_subsets)
  mye_pat <- "macro|mono|dendritic|\\bdc\\b|den\\b|neutrophil|granulocyt|mdsc|mast|basophil|eosinophil|kupffer|microglia"
  has_myeloid <- any(grepl(mye_pat, tolower(as.character(raw))), na.rm = TRUE)
  unmatched <- sum(!labeled) / length(lab)
  data.frame(
    coverage = round(cov, 3),
    n_distinct = n_distinct,
    n_fine = n_fine,
    fine_fraction = round(fine_frac, 3),
    has_myeloid_cells = has_myeloid,
    has_myeloid_fine = has_myeloid_fine,
    needs_myeloid_topup = has_myeloid && !has_myeloid_fine,
    unmatched_fraction = round(unmatched, 3),
    qualified = cov >= min_coverage && n_fine >= min_fine && fine_frac >= min_fine_frac,
    partial = (n_fine >= 2 && fine_frac >= 0.10),
    stringsAsFactors = FALSE
  )
}

# Resolution ranking (lower values are more specific).
res_rank <- c(fine = 0, intermediate = 1, nonimmune = 2, coarse = 3, missing = 4)

#' Stack complementary annotation columns.
#' Process columns from finer to coarser; specific labels replace coarser labels.
#' @return list(label=, resolution=, source=, cols=, metrics=, conflicts=)
stack_annotation_columns <- function(md, cols, immune_mask) {
  cols <- cols[vapply(cols, function(cc) {
    x <- md[[cc]]; (is.character(x) || is.factor(x)) && length(unique(x)) > 1
  }, logical(1))]
  if (length(cols) == 0) return(NULL)
  hz <- lapply(cols, function(cc) harmonize_labels(md[[cc]]))
  names(hz) <- cols

  # Score each column and sort by fine-label coverage.
  sc <- lapply(seq_along(cols), function(i) {
    s <- score_vectors(hz[[i]]$harmonized_subset, hz[[i]]$resolution,
                       md[[cols[i]]], immune_mask)
    if (is.null(s)) return(NULL)
    cbind(data.frame(column = cols[i], stringsAsFactors = FALSE), s)
  })
  sc <- do.call(rbind, sc)
  if (is.null(sc) || nrow(sc) == 0) return(NULL)
  sc <- sc[order(-sc$n_fine * sc$fine_fraction, -sc$coverage, -sc$n_fine), , drop = FALSE]

  n <- nrow(md)
  lab <- rep(NA_character_, n); res <- rep("missing", n); src <- rep(NA_character_, n)
  for (cc in sc$column) {
    h <- hz[[cc]]
    r_new <- res_rank[h$resolution]
    r_old <- res_rank[res]
    take <- is.na(lab) | (r_new < r_old)
    take[is.na(take)] <- FALSE
    lab[take] <- h$harmonized_subset[take]
    res[take] <- h$resolution[take]
    src[take] <- cc
  }
  met <- score_vectors(lab, res, lab, immune_mask)
  if (is.null(met)) return(NULL)
  list(label = lab, resolution = res, source = src,
       cols = sc$column, metrics = met, per_col = sc)
}

#' Scan meta.data and return scores for all annotation columns in priority order.
screen_meta <- function(md, immune_mask, extra_exclude = character(0)) {
  cols <- exclude_cols(md)
  cols <- setdiff(cols, extra_exclude)
  cols <- cols[vapply(cols, function(cc) {
    x <- md[[cc]]; (is.character(x) || is.factor(x)) && length(unique(x)) > 1
  }, logical(1))]
  if (length(cols) == 0) return(data.frame())
  tabs <- lapply(cols, function(cc) tryCatch(score_column(md, cc, immune_mask),
                                             error = function(e) NULL))
  tabs <- do.call(rbind, tabs)
  if (is.null(tabs) || nrow(tabs) == 0) return(data.frame())
  tabs <- tabs[order(-tabs$qualified, -tabs$partial, -tabs$fine_fraction,
                     -tabs$n_fine, -tabs$coverage), , drop = FALSE]
  rownames(tabs) <- NULL
  tabs
}

# ---------- Dataset column ----------

detect_dataset_col <- function(md) {
  cand <- c("orig.ident", "sample", "Sample", "sample_id", "dataset", "Dataset",
            "batch", "ID", "patient_id", "donor")
  hit <- intersect(cand, colnames(md))
  if (length(hit) == 0) return(NA_character_)
  hit[1]
}

# ---------- Decision ----------

decide_organ <- function(scores, md, immune_mask) {
  if (nrow(scores) == 0) {
    return(list(decision = "annotate", best_col = NA_character_,
                reason = "No usable annotation column is available."))
  }
  best <- scores[1, ]
  if (isTRUE(best$qualified)) {
    return(list(decision = "migrate", best_col = best$column,
                reason = sprintf("Fine-grained subgroup annotation in %s: %d subgroups, %.0f%% coverage",
                                 best$column, best$n_fine, 100 * best$coverage)))
  }
  if (isTRUE(best$partial)) {
    return(list(decision = "partial", best_col = best$column,
                reason = sprintf("%s contains %d fine-grained subgroups but covers only %.0f%%%s",
                                 best$column, best$n_fine, 100 * best$coverage,
                                 if (isTRUE(best$needs_myeloid_topup))
                                   "; missing fine-grained myeloid subgroups (M1/M2/MDSC)" else "")))
  }
  list(decision = "annotate", best_col = best$column,
       reason = sprintf("Best annotation column %s contains only coarse labels (%d classes; %.0f%% fine-grained)%s",
                        best$column, best$n_distinct, 100 * best$fine_fraction,
                        if (isTRUE(best$needs_myeloid_topup))
                         "; fine-grained myeloid subgroups (M1/M2/MDSC) need completion" else ""))
}

# ---------- Transfer table ----------

#' Build a table of harmonized labels for transfer back to an RDS object.
#' @return data.frame(cell, sample, orig_label, harmonized_subset, resolution, ...)
build_migration_table <- function(md, col, source_file, source_column,
                                  ident_col = "ident", only_immune = FALSE) {
  hz <- harmonize_labels(md[[col]])
  build_migration_table_vec(md, hz$harmonized_subset, hz$resolution, hz$raw,
                            source_file, source_column, ident_col, only_immune)
}

#' Build a transfer table from label, resolution, and raw-label vectors (supports stacked columns).
build_migration_table_vec <- function(md, lab, res, raw, source_file,
                                      source_column, ident_col = "ident",
                                      only_immune = FALSE) {
  ds_col <- detect_dataset_col(md)
  out <- data.frame(
    cell = rownames(md),
    sample = if (!is.na(ds_col)) as.character(md[[ds_col]]) else NA_character_,
    coarse_ident = if (ident_col %in% colnames(md)) as.character(md[[ident_col]]) else NA_character_,
    orig_label = as.character(raw),
    harmonized_subset = as.character(lab),
    resolution = as.character(res),
    is_immune = is_immune_subset(as.character(lab)) |
                as.character(lab) %in% c("Immune cell (unspecified)", "NK/T cell (ambiguous)"),
    source_file = source_file,
    source_column = as.character(source_column),
    stringsAsFactors = FALSE
  )
  if (only_immune) out <- out[out$is_immune, , drop = FALSE]
  out
}

# ---------- Annotation plan ----------

#' Build a plan for selected cells and target annotation resolution.
#' @param col Existing metadata column or NA; lab/res vectors can also be supplied directly.
#' @return data.frame(cell, sample, current_label, current_resolution,
#'                    immune_subset_harmonized, need_annotate, target_level, action)
build_annotation_plan <- function(md, col = NULL, ident_col = "ident",
                                  organ = "", tissue = "",
                                  lab = NULL, res = NULL, raw = NULL) {
  ds_col <- detect_dataset_col(md)
  if (is.null(lab)) {
    if (is.null(col) || is.na(col)) {
      hz <- data.frame(raw = as.character(md[[ident_col]]),
                       harmonized_subset = NA_character_,
                       resolution = "missing", matched = FALSE,
                       stringsAsFactors = FALSE)
    } else {
      hz <- harmonize_labels(md[[col]])
    }
    lab <- hz$harmonized_subset; res <- hz$resolution; raw <- hz$raw
  }
  need <- is.na(lab) | res %in% c("coarse", "intermediate", "missing")
  out <- data.frame(
    organ = organ,
    tissue = tissue,
    cell = rownames(md),
    sample = if (!is.na(ds_col)) as.character(md[[ds_col]]) else NA_character_,
    current_label = as.character(raw),
    current_harmonized = as.character(lab),
    current_resolution = as.character(res),
    immune_subset_harmonized = ifelse(need, NA_character_, as.character(lab)),
    need_annotate = need,
    target_level = ifelse(need, "fine", "keep"),
    action = ifelse(need, "gpt_annotate", paste0("keep:", lab)),
    stringsAsFactors = FALSE
  )
  out
}

#' Summarize annotation resolution by dataset for cross-organ alignment.
dataset_level_table <- function(md, col, ident_col = "ident") {
  ds_col <- detect_dataset_col(md)
  hz <- harmonize_labels(md[[col]])
  ds <- if (!is.na(ds_col)) as.character(md[[ds_col]]) else "all"
  tab <- as.data.frame(table(dataset = ds, raw_label = hz$raw,
                             harmonized = hz$harmonized_subset,
                             resolution = hz$resolution),
                       stringsAsFactors = FALSE)
  tab <- tab[tab$Freq > 0, , drop = FALSE]
  tab <- tab[order(tab$dataset, -tab$Freq), , drop = FALSE]
  rownames(tab) <- NULL
  tab
}

#' Read the organ manifest (config/organs.csv).
#'
#' Keep organ names, tissue descriptions, and dataset tags in a configuration
#' file because they vary between projects and deployments.
#'
#' Required columns: organ and tissue. Optional columns: final_tag and cand_tags.
#'   organ      Organ/dataset key used in cache filenames and output folders.
#'   tissue     English tissue description included in the prompt.
#'   final_tag  Metadata-cache label for the final RDS; blank if none exists.
#'   cand_tags  Semicolon-separated metadata-cache labels for candidate RDS files.
#'
#' Each <cache_dir>/<tag>.rds file stores a list with at least meta (data.frame)
#' and n_cells. These cache files are generated by a collection script.
#'
#' @param path Manifest path.
#' @return List of entries, each with organ, tissue, final, and cands.
read_organ_manifest <- function(path) {
  if (!file.exists(path)) {
    stop("Organ manifest not found: ", path, "\n",
         "  Copy config/organs.csv.example and fill in the required columns.", call. = FALSE)
  }
  d <- utils::read.csv(path, stringsAsFactors = FALSE,
                       strip.white = TRUE, na.strings = c("", "NA"),
                       comment.char = "#")
  miss <- setdiff(c("organ", "tissue"), names(d))
  if (length(miss)) {
    stop("Organ manifest is missing columns: ", paste(miss, collapse = ", "),
         " (required: organ, tissue; optional: final_tag, cand_tags)", call. = FALSE)
  }
  if (!nrow(d)) {
    stop("Organ manifest is empty: ", path, call. = FALSE)
  }
  if (anyNA(d$organ) || any(!nzchar(d$organ))) {
    stop("Organ manifest has an empty organ value; check: ", path, call. = FALSE)
  }
  if (anyDuplicated(d$organ)) {
    stop("Organ manifest contains duplicate organ names: ",
         paste(unique(d$organ[duplicated(d$organ)]), collapse = ", "),
         call. = FALSE)
  }
  lapply(seq_len(nrow(d)), function(i) {
    cands <- if ("cand_tags" %in% names(d) && !is.na(d$cand_tags[i])) {
      v <- trimws(strsplit(d$cand_tags[i], ";")[[1]])
      v[nzchar(v)]
    } else character(0)
    list(organ  = d$organ[i],
         tissue = d$tissue[i],
         final  = if ("final_tag" %in% names(d) && !is.na(d$final_tag[i]))
           d$final_tag[i] else NA_character_,
         cands  = cands)
  })
}
