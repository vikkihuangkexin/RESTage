# ============================================================
# run_screen.R — score labels, transfer annotations, and create annotation plans
#
# Usage:
#   Rscript run_screen.R [--organ <name> ...] [--out <results-root>]
#
# Outputs include screening summaries, transferable label tables, and per-organ
# annotation plans. This step reads metadata caches and does not load counts.
# ============================================================

suppressPackageStartupMessages({ library(Seurat); library(Matrix) })

proj_dir <- normalizePath(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE)[1])))
if (is.na(proj_dir) || !nzchar(proj_dir)) proj_dir <- getwd()
setwd(proj_dir)
source(file.path(proj_dir, "R", "subset_taxonomy.R"))
source(file.path(proj_dir, "R", "subset_screen.R"))

argv <- commandArgs(trailingOnly = TRUE)
get_many <- function(flag) {
  i <- which(argv == flag)
  if (length(i) == 0) return(NULL)
  vapply(i, function(k) argv[k + 1L], character(1))
}
only_organs <- get_many("--organ")
get_one <- function(flag, default) {
  i <- which(argv == flag); if (length(i) == 0) default else argv[i[1] + 1L]
}
cache_dir <- get_one("--cache", file.path(proj_dir, "inspect", "meta_cache"))
res_root <- get_one("--out", file.path(proj_dir, "results"))
dir.create(file.path(res_root, "screening"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(res_root, "migration"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(res_root, "annotation_plan"), showWarnings = FALSE, recursive = TRUE)

# ---------- Organ manifest ----------
# Keep project-specific organ and dataset labels in config/organs.csv.
# Parsing and validation are implemented in read_organ_manifest().
manifest_path <- get_one("--manifest", file.path(proj_dir, "config", "organs.csv"))
manifest <- read_organ_manifest(manifest_path)
if (!is.null(only_organs)) {
  manifest <- Filter(function(z) z$organ %in% only_organs, manifest)
}

load_meta <- function(tag) {
  f <- file.path(cache_dir, paste0(tag, ".rds"))
  if (!file.exists(f)) return(NULL)
  obj <- tryCatch(readRDS(f), error = function(e) {
    warning("Skipping invalid cache ", tag, ": ", conditionMessage(e), call. = FALSE)
    NULL
  })
  obj
}

summ_rows <- list(); plan_rows <- list(); mig_rows <- list()

# Use a shared summary-row constructor to keep rbind columns consistent.
make_summ_row <- function(organ, final_rds = "", n_cells = NA_integer_,
                          n_immune = NA_integer_, decision = NA_character_,
                          source = NA_character_, n_fine = NA_integer_,
                          fine_fraction = NA_real_, coverage = NA_real_,
                          n_need_annotate = NA_integer_, reason = "") {
  data.frame(organ = organ, final_rds = final_rds, n_cells = n_cells,
             n_immune = n_immune, decision = decision, source = source,
             n_fine = n_fine, fine_fraction = fine_fraction,
             coverage = coverage, n_need_annotate = n_need_annotate,
             reason = reason, stringsAsFactors = FALSE)
}
make_plan_row <- function(organ, decision, final_tag, source, n_cells, n_immune,
                          n_need_annotate, n_keep_fine, n_datasets, out_dir) {
  data.frame(organ = organ, decision = decision, final_tag = final_tag,
             source = source, n_cells = n_cells, n_immune = n_immune,
             n_need_annotate = n_need_annotate, n_keep_fine = n_keep_fine,
             n_datasets = n_datasets, out_dir = out_dir, stringsAsFactors = FALSE)
}

for (z in manifest) {
  organ <- z$organ
  cat("\n====================================================\n##", organ, "\n")
  fin <- if (!is.na(z$final)) load_meta(z$final) else NULL
  if (is.null(fin)) {
    cat("  !! No final RDS cache\n")
    if (is.na(z$final)) {
      summ_rows[[organ]] <- make_summ_row(
        organ, decision = "no_final_rds",
        reason = "Final Seurat object is missing; create it first")
    }
    next
  }

  md <- fin$meta
  ident_col <- if ("ident" %in% colnames(md)) "ident" else
    if ("celltype" %in% colnames(md)) "celltype" else
    if ("cell_type" %in% colnames(md)) "cell_type" else NA_character_
  if (!is.na(ident_col)) {
    immune_mask <- detect_immune_cells(md, ident_col)
  } else {
    immune_mask <- rep(TRUE, nrow(md))
  }
  cat("  cells:", nrow(md), " immune:", sum(immune_mask), " ident_col:", ident_col, "\n")

  scores <- screen_meta(md, immune_mask)
  if (nrow(scores) > 0) {
    write.csv(scores, file.path(res_root, "screening", paste0(organ, "_column_scores.csv")),
              row.names = FALSE)
    print(scores[, c("column", "coverage", "n_distinct", "n_fine", "fine_fraction",
                     "has_myeloid_fine", "qualified", "partial")])
  }
  dec <- decide_organ(scores, md, immune_mask)
  cat("  Decision: ", dec$decision, " | ", dec$reason, "\n", sep = "")

  # ---- Find transferable labels in candidate RDS files and record the results ----
  best <- NULL; best_md <- NULL
  cand_rows <- list()
  for (tag in z$cands) {
    cd <- load_meta(tag)
    if (is.null(cd)) next
    fin_n <- normalize_cell_names(fin$cells)
    cd_n  <- normalize_cell_names(cd$cells)
    ov_n <- intersect(fin_n, cd_n)
    if (length(ov_n) < 100) {
      cat("  [candidate] ", tag, ": cell-name overlap ", length(ov_n),
          " < 100; skipping\n", sep = ""); next
    }
    # Map normalized cell names to row positions in each object.
    m_fin <- match(ov_n, fin_n)
    m_cd  <- match(ov_n, cd_n)
    m2 <- cd$meta[m_cd, , drop = FALSE]
    cat("  [cand]", tag, " overlap:", length(ov_n), "\n")
    ic <- if (!is.na(ident_col) && ident_col %in% colnames(m2)) ident_col else
      intersect(c("ident", "celltype", "cell_type", "celltype_minor"), colnames(m2))[1]
    im2 <- if (!is.na(ic)) detect_immune_cells(m2, ic) else rep(TRUE, nrow(m2))
    sc <- screen_meta(m2, im2)
    if (nrow(sc) == 0) next
    sc$source_tag <- tag
    sc$overlap <- length(ov_n)
    cand_rows[[tag]] <- sc
    cat("  [cand]", tag,
        " best:", sc$column[1], " fine:", sc$n_fine[1],
        " qualified:", sc$qualified[1], "\n")
  }
  if (length(cand_rows) > 0) {
    cand_all <- do.call(rbind, cand_rows)
    write.csv(cand_all, file.path(res_root, "screening",
                                  paste0(organ, "_candidate_scores.csv")), row.names = FALSE)
    q <- cand_all[cand_all$qualified, , drop = FALSE]
    if (nrow(q) > 0) {
      q <- q[order(-q$overlap, -q$n_fine, -q$fine_fraction), , drop = FALSE]
      best <- q[1, ]
      best$tag <- best$source_tag
      best_md <- load_meta(best$tag)$meta
      cat("  Using candidate: ", best$tag, ":", best$column,
          " fine=", best$n_fine, "\n", sep = "")
    }
  }

  # ---- Try combining columns after harmonizing annotation levels ----
  stk <- NULL
  cand_cols <- scores$column[scores$coverage > 0.15]
  if (length(cand_cols) >= 2) {
    stk <- stack_annotation_columns(md, head(cand_cols, 6), immune_mask)
    if (!is.null(stk)) {
      cat("  Combined columns: ", paste(stk$cols, collapse = " + "),
          "| fine:", stk$metrics$n_fine,
          " fine_frac:", stk$metrics$fine_fraction, "\n")
    }
  }
  use_stk <- FALSE
  if (!is.null(stk)) {
    best_single <- if (nrow(scores) > 0) scores[1, ] else NULL
    if (isTRUE(stk$metrics$qualified)) use_stk <- TRUE
    else if (!is.null(best_single) &&
             (stk$metrics$n_fine > best_single$n_fine ||
              stk$metrics$fine_fraction > best_single$fine_fraction + 0.05)) use_stk <- TRUE
  }

  # ---- Build label, resolution, raw-label, and source vectors for final-RDS cells ----
  n_cell <- length(fin$cells)
  lab <- setNames(rep(NA_character_, n_cell), fin$cells)
  res <- setNames(rep("missing", n_cell), fin$cells)
  raw <- setNames(rep(NA_character_, n_cell), fin$cells)
  src <- setNames(rep(NA_character_, n_cell), fin$cells)
  source_desc <- NA_character_

  # Choose between the best single annotation column and a combined annotation
  # using the option with more fine-grained labels.
  base_ok <- !is.na(dec$best_col) && dec$best_col %in% colnames(md)
  use_stk_final <- FALSE
  if (base_ok && !is.null(stk)) {
    hz_b <- harmonize_labels(md[[dec$best_col]])
    m_b <- score_vectors(hz_b$harmonized_subset, hz_b$resolution,
                         md[[dec$best_col]], immune_mask)
    if (!is.null(m_b) && stk$metrics$n_fine > m_b$n_fine) use_stk_final <- TRUE
    if (!is.null(m_b) && stk$metrics$n_fine == m_b$n_fine &&
        stk$metrics$fine_fraction > m_b$fine_fraction) use_stk_final <- TRUE
  } else if (!base_ok && !is.null(stk)) {
    use_stk_final <- TRUE
  }

  if (use_stk_final) {
    lab[] <- stk$label; res[] <- stk$resolution; raw[] <- stk$label
    src[] <- stk$source
    source_desc <- paste0(z$final, ":", paste(stk$cols, collapse = "+"))
  } else if (base_ok) {
    hz <- harmonize_labels(md[[dec$best_col]])
    lab[] <- hz$harmonized_subset; res[] <- hz$resolution; raw[] <- hz$raw
    src[] <- dec$best_col
    source_desc <- paste0(z$final, ":", dec$best_col)
  } else if (!is.na(ident_col)) {
    hz <- harmonize_labels(md[[ident_col]])
    lab[] <- hz$harmonized_subset; res[] <- hz$resolution; raw[] <- hz$raw
    src[] <- ident_col
    source_desc <- paste0(z$final, ":", ident_col)
  }

  # Prefer a qualified annotation from another RDS if it is more fine-grained.
  if (!is.null(best) && !is.null(best_md)) {
    hz_c <- harmonize_labels(best_md[[best$column]])
    cm_n <- normalize_cell_names(rownames(best_md))
    fin_n <- normalize_cell_names(fin$cells)
    ov_n <- intersect(fin_n, cm_n)
    idx_cm <- match(ov_n, cm_n)
    idx_fin <- match(ov_n, fin_n)
    lab[fin$cells[idx_fin]] <- hz_c$harmonized_subset[idx_cm]
    res[fin$cells[idx_fin]] <- hz_c$resolution[idx_cm]
    raw[fin$cells[idx_fin]] <- hz_c$raw[idx_cm]
    src[fin$cells[idx_fin]] <- best$column
    source_desc <- paste0(best$tag, ":", best$column)
    cat("  Using qualified labels from another RDS: ", best$tag, ":", best$column,
        " (", length(ov_n), " cells)\n", sep = "")
  }

  met <- score_vectors(lab, res, raw, immune_mask)
  if (is.null(met)) met <- list(qualified = FALSE, partial = FALSE, n_fine = 0L,
                                fine_fraction = 0, coverage = 0)
  if (isTRUE(met$qualified)) decide_final <- "migrate"
  else if (isTRUE(met$partial)) decide_final <- "partial"
  else decide_final <- "annotate"
  cat("  Final decision: ", decide_final, " | fine subtypes: ", met$n_fine,
      " fraction: ", met$fine_fraction, " coverage: ", met$coverage,
      " | source: ", source_desc, "\n", sep = "")

  # ---- Export transferable labels for optional RDS updates ----
  n_mig <- 0L
  if (decide_final == "migrate") {
    mig <- build_migration_table_vec(md, lab, res, raw, source_file = z$final,
                                     source_column = src, ident_col = ident_col)
    mig$in_final_rds <- TRUE
    outdir <- file.path(res_root, "migration", organ)
    dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
    write.csv(mig, file.path(outdir, paste0(organ, "_immune_subset_migration.csv")),
              row.names = FALSE)
    # Compact table for updating the RDS.
    slim <- data.frame(cell = mig$cell, immune_subset = mig$harmonized_subset,
                       stringsAsFactors = FALSE)
    names(slim)[2] <- paste0(organ, "_immune_subset")
    write.csv(slim, file.path(outdir, paste0(organ, "_replace_column.csv")), row.names = FALSE)
    # Label mapping table.
    lmap <- as.data.frame(table(raw_label = mig$orig_label,
                                harmonized_subset = mig$harmonized_subset,
                                resolution = mig$resolution),
                          stringsAsFactors = FALSE)
    lmap <- lmap[lmap$Freq > 0, , drop = FALSE]
    write.csv(lmap, file.path(outdir, paste0(organ, "_label_mapping.csv")), row.names = FALSE)
    n_mig <- sum(!is.na(mig$harmonized_subset))
    mig_rows[[organ]] <- data.frame(
      organ = organ, decision = "migrate", source = source_desc,
      n_cells_final = nrow(md), n_migrated = n_mig,
      coverage = round(n_mig / max(1, nrow(md)), 3),
      n_fine_subsets = length(unique(mig$harmonized_subset[mig$resolution == "fine"])),
      out_dir = outdir, stringsAsFactors = FALSE)
    cat("  Transfer complete: ", n_mig, " cells, fine subtypes ",
        length(unique(mig$harmonized_subset[mig$resolution == "fine"])), "\n")
  }

  # ---- Keep fine labels and queue coarse/intermediate labels for annotation ----
  plan <- build_annotation_plan(md, ident_col = ident_col, organ = organ,
                                tissue = z$tissue, lab = lab, res = res, raw = raw)
  if (!is.na(ident_col)) {
    imf <- detect_immune_cells(md, ident_col)
    plan$is_immune <- imf
  } else plan$is_immune <- TRUE
  plan$need_annotate <- plan$need_annotate & plan$is_immune
  plan$immune_subset_harmonized[plan$need_annotate] <- NA_character_

  pdir <- file.path(res_root, "annotation_plan", organ)
  dir.create(pdir, showWarnings = FALSE, recursive = TRUE)
  write.csv(plan, file.path(pdir, paste0(organ, "_annotation_plan.csv")), row.names = FALSE)
  to_ann <- plan[plan$need_annotate, , drop = FALSE]
  write.csv(to_ann, file.path(pdir, paste0(organ, "_cells_to_annotate.csv")), row.names = FALSE)
  lmap2 <- as.data.frame(table(current_label = plan$current_label,
                               current_harmonized = plan$current_harmonized,
                               current_resolution = plan$current_resolution,
                               need_annotate = plan$need_annotate),
                         stringsAsFactors = FALSE)
  lmap2 <- lmap2[lmap2$Freq > 0, , drop = FALSE]
  write.csv(lmap2, file.path(pdir, paste0(organ, "_label_mapping.csv")), row.names = FALSE)

  # Keep fine labels in the template and leave cells to annotate blank.
  imp <- data.frame(
    cell = plan$cell,
    immune_subset = plan$immune_subset_harmonized,
    need_annotate = plan$need_annotate,
    is_immune = plan$is_immune,
    current_label = plan$current_label,
    stringsAsFactors = FALSE
  )
  write.csv(imp, file.path(pdir, paste0(organ, "_import_template.csv")), row.names = FALSE)

  # Build an organ-level table of annotation levels across datasets.
  ds_tab <- as.data.frame(table(dataset = plan$sample,
                                raw_label = plan$current_label,
                                harmonized = plan$current_harmonized,
                                resolution = plan$current_resolution),
                          stringsAsFactors = FALSE)
  ds_tab <- ds_tab[ds_tab$Freq > 0, , drop = FALSE]
  write.csv(ds_tab, file.path(pdir, paste0(organ, "_dataset_level_table.csv")),
            row.names = FALSE)

  plan_rows[[organ]] <- make_plan_row(
    organ = organ, decision = decide_final, final_tag = z$final,
    source = source_desc, n_cells = nrow(md), n_immune = sum(immune_mask),
    n_need_annotate = nrow(to_ann),
    n_keep_fine = sum(!plan$need_annotate & plan$is_immune),
    n_datasets = length(unique(ds_tab$dataset)), out_dir = pdir)

  summ_rows[[organ]] <- make_summ_row(
    organ = organ, final_rds = fin$file, n_cells = nrow(md),
    n_immune = sum(immune_mask), decision = decide_final,
    source = source_desc, n_fine = met$n_fine,
    fine_fraction = met$fine_fraction, coverage = met$coverage,
    n_need_annotate = nrow(to_ann), reason = dec$reason)
}

# ---------- Summarize results ----------
dir.create(res_root, showWarnings = FALSE, recursive = TRUE)
if (length(summ_rows)) {
  s <- do.call(rbind, summ_rows)
  write.csv(s, file.path(res_root, "screening", "screening_summary.csv"), row.names = FALSE)
  cat("\n\n==== Screening summary ====\n"); print(s[, intersect(c("organ", "n_cells", "n_immune",
                                                            "decision", "source", "n_fine",
                                                            "n_need_annotate"), colnames(s))])
}
if (length(mig_rows)) {
  m <- do.call(rbind, mig_rows)
  write.csv(m, file.path(res_root, "migration", "migration_index.csv"), row.names = FALSE)
  cat("\n==== Transfer index ====\n"); print(m)
}
if (length(plan_rows)) {
  p <- do.call(rbind, plan_rows)
  write.csv(p, file.path(res_root, "annotation_plan", "annotation_plan_summary.csv"),
            row.names = FALSE)
  cat("\n==== Annotation plan ====\n"); print(p)
}
cat("\nComplete\n")
