# 03_merge_interaction_scores.R - max-min normalisation and strong-communication selection
#
# Input
#   <data-root>/senescence/<organ>/cell_interaction/sample/*.txt
#     Per-sample SASP x T score matrices written by 02_score_ligand_receptor.py.
#
# Processing
#   1. Max-min normalise each sample matrix:
#      (a - min(a)) / (max(a) - min(a)) -> cell_interaction/max_min/<sample>.txt
#   2. Keep T-cell columns whose normalised maximum exceeds the cutoff
#      (RESTAGE_INTER_CUTOFF, default 0.15).
#   3. Take the union across samples and write the selected barcode list.
#      RESTAGE_INTER_THRESHOLD supplies the filename label (default "15").
#
# Output
#   <data-root>/senescence/<organ>/cell_interaction/max_min_merge_<label>.txt
#       Selected T-cell barcodes; this is the STEP 2 CCC population.
#   <data-root>/senescence/<organ>/cell_interaction/max_min/<sample>.txt
#       Normalised score matrices.
# Resolve paths from this script so execution does not depend on the caller's
# current working directory.
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
if (!length(script_arg)) {
  stop("Run this script with Rscript so its repository-relative paths can be resolved.")
}
script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg[[1]])))
repo_root <- normalizePath(file.path(script_dir, "../.."))
data_root <- Sys.getenv("RESTAGE_DATA_ROOT", unset = file.path(repo_root, "data_demo"))
if (!nzchar(data_root)) {
  data_root <- file.path(repo_root, "data_demo")
}
if (!grepl("^(/|[A-Za-z]:)", data_root)) {
  data_root <- file.path(repo_root, data_root)
}
data_root <- normalizePath(path.expand(data_root), mustWork = FALSE)
organ <- Sys.getenv("RESTAGE_ORGAN", unset = "")
if (!nzchar(organ)) {
  stop("Set RESTAGE_ORGAN to the input organ/cohort name before running this script.")
}

# Normalised communication cutoff and the label used in output filenames.
# RESTAGE_INTER_CUTOFF is the numeric threshold; RESTAGE_INTER_THRESHOLD is the
# filename label shared with `04` and with the STEP 2 inputs.
inter_threshold <- as.numeric(Sys.getenv("RESTAGE_INTER_CUTOFF", "0.15"))
threshold_label <- Sys.getenv("RESTAGE_INTER_THRESHOLD", "")
if (!nzchar(threshold_label)) {
  threshold_label <- as.character(inter_threshold * 100)
}
interaction_dir <- file.path(data_root, "senescence", organ, "cell_interaction")
sample_dir <- file.path(interaction_dir, "sample")
max_min_dir <- file.path(interaction_dir, "max_min")
dir.create(max_min_dir, recursive = TRUE, showWarnings = FALSE)

files <- list.files(sample_dir, pattern = "\\.txt$", full.names = FALSE)
if (!length(files)) {
  stop("No per-sample interaction files were found in: ", sample_dir)
}

for (file in files) {
  score_matrix <- read.table(file.path(sample_dir, file), sep = "\t", header = TRUE,
                             row.names = 1, check.names = FALSE)

###max-min normalization
  normalized <- (score_matrix - min(score_matrix)) / (max(score_matrix) - min(score_matrix))
  write.table(normalized, file.path(max_min_dir, file), sep = "\t", quote = FALSE)
}

selected_cells <- character()
for (file in files) {
  score_matrix <- read.table(file.path(max_min_dir, file), sep = "\t", header = TRUE,
                             row.names = 1, check.names = FALSE)
  selected_cells <- c(selected_cells,
                      colnames(score_matrix)[apply(score_matrix, 2, max) > inter_threshold])
}

selected_cells <- unique(selected_cells)
if (!length(selected_cells)) {
  stop("No cells exceeded the interaction threshold of ", inter_threshold, ".")
}
result <- base::matrix(selected_cells, nrow = 1)
colnames(result) <- selected_cells
write.table(result,
            file.path(interaction_dir, paste0("max_min_merge_", threshold_label, ".txt")),
            sep = "\t", quote = FALSE)