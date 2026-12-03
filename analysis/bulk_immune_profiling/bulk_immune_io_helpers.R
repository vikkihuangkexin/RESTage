# Shared argument and table helpers. Sourced by the step scripts.
# No cohort names, absolute paths, or credentials belong here.

parse_args <- function(args = commandArgs(trailingOnly = TRUE)) {
  out <- list()
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--")) stop("Unexpected argument: ", key)
    name <- sub("^--", "", key)
    nxt <- if (i < length(args)) args[[i + 1L]] else NA_character_
    if (is.na(nxt) || startsWith(nxt, "--")) {
      out[[name]] <- "TRUE"
      i <- i + 1L
    } else {
      out[[name]] <- nxt
      i <- i + 2L
    }
  }
  out
}

need <- function(opt, name) {
  value <- opt[[name]]
  if (is.null(value) || !nzchar(value)) {
    stop("Missing required argument --", name, call. = FALSE)
  }
  value
}

flag <- function(opt, name, default = FALSE) {
  if (is.null(opt[[name]])) return(default)
  tolower(opt[[name]]) %in% c("true", "t", "1", "yes")
}

num_opt <- function(opt, name, default) {
  if (is.null(opt[[name]])) return(default)
  as.numeric(opt[[name]])
}

pick_col <- function(df, candidates) {
  hit <- intersect(candidates, colnames(df))
  if (!length(hit)) {
    stop("Missing one of: ", paste(candidates, collapse = ", "), call. = FALSE)
  }
  hit[[1]]
}

split_opt <- function(opt, name, default = character()) {
  if (is.null(opt[[name]]) || !nzchar(opt[[name]])) return(default)
  trimws(strsplit(opt[[name]], ",", fixed = TRUE)[[1]])
}

read_table <- function(path) {
  sep <- if (grepl("\\.csv$", path, ignore.case = TRUE)) "," else "\t"
  utils::read.delim(path, sep = sep, check.names = FALSE,
                    stringsAsFactors = FALSE, quote = "\"")
}

write_table <- function(df, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  sep <- if (grepl("\\.csv$", path, ignore.case = TRUE)) "," else "\t"
  utils::write.table(df, path, sep = sep, row.names = FALSE,
                     quote = TRUE, na = "")
}

read_expr <- function(path) {
  if (grepl("\\.rds$", path, ignore.case = TRUE)) {
    x <- readRDS(path)
    if (is.data.frame(x)) x <- as.matrix(x)
  } else {
    df <- read_table(path)
    if (ncol(df) < 2L) stop("Expression table needs a gene column plus sample columns")
    genes <- as.character(df[[1]])
    x <- as.matrix(df[, -1, drop = FALSE])
    rownames(x) <- genes
  }
  storage.mode(x) <- "double"
  if (anyDuplicated(rownames(x))) {
    stop("Expression matrix has duplicated gene identifiers")
  }
  x
}

log2_to_linear <- function(x) {
  y <- 2^x - 1
  y[y < 0] <- 0
  y
}

script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (!length(file_arg)) return(getwd())
  path <- sub("^--file=", "", file_arg[[1]])
  # Rscript rewrites spaces in --file as ~+~ before the script sees the argument.
  path <- gsub("~\\+~", " ", path, fixed = TRUE)
  dirname(normalizePath(path))
}
