# ============================================================
# run_annotate.R — primary annotation driver
#
# Usage:
#   Rscript run_annotate.R
#   Rscript run_annotate.R --organ <organ> [--organ <organ> ...]
#   Rscript run_annotate.R --dry-run
#   Rscript run_annotate.R --mode gpt
#   Rscript run_annotate.R --all-dirs
#
# Options:
#   --organ       Organ identifier; may be repeated
#   --mode        auto (default), gpt, or existing
#   --dry-run     Validate inputs and write prompts without API calls or RDS output
#   --no-save     Do not write an annotated RDS copy
#   --harmony     Use Harmony to correct for orig.ident batches
#   --resolution  Clustering resolution (default 0.8)
# ============================================================

suppressPackageStartupMessages({
  library(Seurat)
  library(dplyr)
})

proj_dir <- normalizePath(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE)[1])))
if (is.na(proj_dir) || !nzchar(proj_dir)) proj_dir <- getwd()
setwd(proj_dir)
options(gptcelltype.dir = proj_dir)

# Resolve upstream objects under <DATA_ROOT>/<organ>/; no host path is embedded.
DATA_ROOT <- Sys.getenv("GPTCELLTYPE_DATA_ROOT",
                        unset = file.path(proj_dir, "data"))

source(file.path(proj_dir, "R", "llm_api.R"))
source(file.path(proj_dir, "R", "gptcelltype_immune.R"))
source(file.path(proj_dir, "R", "immune_pipeline.R"))

# Read tissue names from the organ manifest instead of embedding dataset names.
# If the manifest is unavailable, downstream code uses the organ identifier.
tissue_name_map <- load_tissue_map(
  Sys.getenv("GPTCELLTYPE_ORGANS_CSV",
             unset = file.path(proj_dir, "config", "organs.csv")))

# ---------- Parse command-line arguments ----------
argv <- commandArgs(trailingOnly = TRUE)
has_flag <- function(flag) flag %in% argv
get_one <- function(flag, default = NULL) {
  i <- which(argv == flag)
  if (length(i) == 0) return(default)
  argv[i[1] + 1L]
}
get_many <- function(flag) {
  i <- which(argv == flag)
  if (length(i) == 0) return(NULL)
  vapply(i, function(k) argv[k + 1L], character(1))
}

organs_arg <- get_many("--organ")
mode <- get_one("--mode", "auto")
dry <- has_flag("--dry-run")
saveRDS_flag <- !has_flag("--no-save")
harmony_flag <- has_flag("--harmony")
reuse_flag <- !has_flag("--no-reuse-clusters")
all_dirs <- has_flag("--all-dirs")
resolution <- as.numeric(get_one("--resolution", "0.8"))
umap_max_cells <- as.integer(get_one("--umap-max-cells", "60000"))
data_info_dir <- get_one("--data-info",
                         Sys.getenv("GPTCELLTYPE_DATA_INFO",
                                    file.path(DATA_ROOT, "data_info")))
data_root <- get_one("--data-root", DATA_ROOT)
out_root <- get_one("--out", file.path(proj_dir, "results"))
ident_col <- get_one("--ident-col", "ident")

if (!mode %in% c("auto", "gpt", "existing")) stop("--mode must be auto, gpt, or existing")

cfg <- get_api_config(proj_dir)
cat("==== Configuration ====\n")
cat("base_url : ", cfg$base_url, "\n")
cat("model    : ", cfg$model, " (fallback: ", cfg$fallback, ")\n")
cat("api_key  : ", if (nzchar(cfg$api_key)) "<configured>" else "<not configured>", "\n")
cat("dry_run  : ", dry, "\n")
cat("mode     : ", mode, "\n\n")

# ---------- Parse data_info files with variable field counts ----------
parse_data_info <- function(path) {
  res <- list(data_path = NA_character_, cell_types = character(0))
  if (!file.exists(path)) return(res)
  ln <- readLines(path, warn = FALSE, encoding = "UTF-8")
  if (length(ln) < 2) return(res)
  # data_path: first field containing an absolute path
  for (l in ln) {
    f <- strsplit(l, ",")[[1]]
    hit <- f[grepl("^/", f)]
    if (length(hit)) { res$data_path <- hit[1]; break }
  }
  dt <- tryCatch(read.table(path, sep = ",", header = TRUE, fill = TRUE,
                            stringsAsFactors = FALSE, comment.char = "",
                            check.names = FALSE),
                 error = function(e) NULL)
  if (!is.null(dt) && "cell_type" %in% colnames(dt)) {
    ct <- as.character(dt$cell_type)
    res$cell_types <- unique(ct[!is.na(ct) & nzchar(ct) & ct != "TRUE"])
  }
  res
}

# ---------- Resolve the organ list ----------
files <- list.files(data_info_dir, pattern = "\\.csv$")
organs <- tools::file_path_sans_ext(files)
if (all_dirs) {
  dirs <- list.dirs(data_root, recursive = FALSE, full.names = FALSE)
  organs <- unique(c(organs, dirs))
}
# Explicitly selected organs take precedence and may be absent from data_info.
if (!is.null(organs_arg)) organs <- unique(organs_arg)
cat("Organs to process: ", paste(organs, collapse = ", "), "\n\n")

summary_list <- list()

for (organ in organs) {
  cat("\n############################################\n")
  cat("##  ", organ, "\n")
  cat("############################################\n")

  # Search <data_info>/<organ>.csv, then <data_info>/test/<organ>.csv.
  info <- list(data_path = NA_character_, cell_types = character(0))
  for (cand_csv in c(file.path(data_info_dir, paste0(organ, ".csv")),
                     file.path(data_info_dir, "test", paste0(organ, ".csv")))) {
    if (file.exists(cand_csv)) {
      info <- parse_data_info(cand_csv)
      if (!is.na(info$data_path)) break
    }
  }
  data_path <- info$data_path
  if (is.na(data_path) || !nzchar(data_path)) {
    guess <- file.path(data_root, organ)
    if (dir.exists(guess)) {
      cand <- list.files(guess, pattern = "seurat_cccFullGene_P\\.rds$",
                         recursive = TRUE, full.names = TRUE)
      if (length(cand)) data_path <- dirname(cand[1])
    }
  }
  if (is.na(data_path)) {
    cat("!! Skipping ", organ, ": data_path is missing from data_info\n", sep = "")
    summary_list[[organ]] <- data.frame(organ = organ, status = "no_data_path",
                                        stringsAsFactors = FALSE)
    next
  }

  final_rds <- file.path(data_path, "seurat_cccFullGene_P.rds")
  if (!file.exists(final_rds)) {
    cat("!! Skipping ", organ, ": final RDS not found: ", final_rds, "\n", sep = "")
    summary_list[[organ]] <- data.frame(organ = organ, status = "missing_final_rds",
                                        stringsAsFactors = FALSE)
    next
  }

  res <- tryCatch(
    annotate_organ(
      organ = organ,
      data_path = data_path,
      final_rds = final_rds,
      ident_col = ident_col,
      resolution = resolution,
      harmony = harmony_flag,
      reuse_clusters = reuse_flag,
      umap_max_cells = umap_max_cells,
      mode = mode,
      outdir = file.path(out_root, organ),
      copy_dir = file.path(data_path, "GPTCelltype"),
      save_rds = saveRDS_flag && !dry,
      dry_run = dry,
      verbose = TRUE
    ),
    error = function(e) {
      cat("!! Processing failed for ", organ, ": ", conditionMessage(e), "\n", sep = "")
      list(organ = organ, final_rds = final_rds, err = conditionMessage(e))
    }
  )

  if (!is.null(res$err)) {
    summary_list[[organ]] <- data.frame(organ = organ, final_rds = final_rds,
                                        status = paste0("error: ", res$err),
                                        stringsAsFactors = FALSE)
  } else if (is.null(res$annotation)) {
    summary_list[[organ]] <- data.frame(
      organ = organ, final_rds = final_rds, out_rds = "",
      annotation_source = res$annotation_source,
      annotation_column = NA_character_,
      n_cells = NA_integer_, n_annotated = NA_integer_, n_subtypes = NA_integer_,
      status = "dry_run", stringsAsFactors = FALSE)
  } else {
    md <- res$annotation
    summary_list[[organ]] <- data.frame(
      organ = organ,
      final_rds = final_rds,
      out_rds = if (is.null(res$out_rds)) "" else res$out_rds,
      annotation_source = res$annotation_source,
      annotation_column = as.character(res$annotation_column),
      n_cells = length(md),
      n_annotated = sum(!is.na(md)),
      n_subtypes = length(unique(md[!is.na(md)])),
      status = "ok",
      stringsAsFactors = FALSE
    )
    tb <- as.data.frame(table(subtype = md), stringsAsFactors = FALSE)
    colnames(tb) <- c("subtype", "n_cells")
    write.csv(tb, file.path(out_root, organ, paste0(organ, "_subtype_counts.csv")),
              row.names = FALSE)
  }
  gc(verbose = FALSE)
}

# ---------- Summarize ----------
dir.create(out_root, showWarnings = FALSE, recursive = TRUE)
if (length(summary_list) > 0) {
  allsum <- do.call(rbind, summary_list)
  write.csv(allsum, file.path(out_root, "annotation_summary.csv"), row.names = FALSE)
  cat("\n==== Summary ====\n")
  print(allsum[, intersect(c("organ", "status", "annotation_source",
                             "annotation_column", "n_cells", "n_subtypes"),
                           colnames(allsum))])
}
cat("\nComplete. Results: ", out_root, "\n", sep = "")
