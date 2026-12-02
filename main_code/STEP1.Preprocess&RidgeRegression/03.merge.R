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

inter_threshold <- 0.15
threshold_label <- as.character(inter_threshold * 100)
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