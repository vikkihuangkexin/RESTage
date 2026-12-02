# =============================================================================
# config.R -- Configuration loading and validation
#
# One configuration file describes one annotation run: which object to read,
# which column holds the coarse labels, how those labels group into lineage
# blocks, and which vocabulary each block may use. Organ, tissue, vocabulary
# and thresholds are all inputs; nothing is defaulted to a particular dataset.
#
# JSON and YAML are both accepted (jsonlite / yaml).
# =============================================================================

#' Read a JSON or YAML configuration file.
read_config <- function(path) {
  if (!file.exists(path)) stop("config file not found: ", path)
  ext <- tolower(tools::file_ext(path))
  cfg <- if (ext %in% c("yaml", "yml")) {
    if (!requireNamespace("yaml", quietly = TRUE)) {
      stop("reading YAML needs the 'yaml' package; use JSON instead")
    }
    yaml::read_yaml(path)
  } else {
    if (!requireNamespace("jsonlite", quietly = TRUE)) {
      stop("reading JSON needs the 'jsonlite' package")
    }
    jsonlite::fromJSON(path, simplifyVector = FALSE)
  }
  validate_config(cfg)
}

#' Defaults for the optional knobs.
config_defaults <- function() {
  list(
    organ              = NULL,
    tissue             = NULL,
    output_dir         = NULL,
    exclude_lineages   = list(),
    fallback_mode      = "none",
    write_prompts      = TRUE,
    write_raw_response = TRUE,
    label_vocabulary   = NULL,
    lineage_rules      = NULL
  )
}

#' Merge user values over defaults and check the required fields.
validate_config <- function(cfg) {
  if (!is.list(cfg)) stop("config must be a mapping/object")

  d <- config_defaults()
  for (nm in names(d)) {
    if (is.null(cfg[[nm]])) cfg[[nm]] <- d[[nm]]
  }

  if (is.null(cfg$output_dir) || !nzchar(as.character(cfg$output_dir))) {
    stop("config needs 'output_dir'")
  }

  blocks <- cfg$lineage_blocks
  if (is.null(blocks) || !length(blocks)) {
    stop("config needs at least one entry in 'lineage_blocks'")
  }
  ## Normalise the single-block case: a plain object becomes a one-element list.
  if (!is.null(blocks$name)) blocks <- list(blocks)

  seen <- character(0)
  for (i in seq_along(blocks)) {
    b <- blocks[[i]]
    if (is.null(b$name) || !nzchar(as.character(b$name))) {
      stop("lineage_blocks[[", i, "]] needs a 'name'")
    }
    b$name <- as.character(b$name)
    if (b$name %in% seen) stop("duplicate lineage block name: ", b$name)
    seen <- c(seen, b$name)

    ## `coarse_labels` selects cells; `parents` is the prompt-level hint.
    if (is.null(b$coarse_labels)) b$coarse_labels <- list()
    if (is.null(b$parents))       b$parents <- list()
    b$coarse_labels <- as.character(unlist(b$coarse_labels))
    b$parents       <- as.character(unlist(b$parents))

    if (is.null(b$vocabulary))       b$vocabulary <- list()
    if (is.null(b$marker_signatures)) b$marker_signatures <- list()
    ## Normalise each signature to a plain character vector. JSON/YAML readers
    ## hand back a list of lists, and R >= 4.2 makes intersect()/setdiff() keep
    ## the container type, so a list here silently survives into matrix
    ## subsetting and fails with "invalid subscript type 'list'". Flattening at
    ## load time makes the value identical on every R version.
    if (length(b$marker_signatures)) {
      b$marker_signatures <- lapply(b$marker_signatures, function(v) {
        v <- as.character(unlist(v, use.names = FALSE))
        v[!is.na(v) & nzchar(v)]
      })
    }
    b$vocabulary <- as.character(unlist(b$vocabulary))

    ## Numeric knobs with sane, dataset-independent defaults.
    b$resolution       <- if (is.null(b$resolution))       1.0 else as.numeric(b$resolution)
    b$min_cells        <- if (is.null(b$min_cells))       200L  else as.integer(b$min_cells)
    b$min_cluster_cells <- if (is.null(b$min_cluster_cells)) 20L else as.integer(b$min_cluster_cells)
    b$top_genes        <- if (is.null(b$top_genes))        10L   else as.integer(b$top_genes)
    b$min_expr         <- if (is.null(b$min_expr))         0.25  else as.numeric(b$min_expr)
    b$max_cells_per_cluster <- if (is.null(b$max_cells_per_cluster)) 300L
                               else as.integer(b$max_cells_per_cluster)
    b$granularity      <- if (is.null(b$granularity)) "subtype" else as.character(b$granularity)
    blocks[[i]] <- b
  }
  cfg$lineage_blocks <- blocks

  ## LLM block
  if (is.null(cfg$llm)) cfg$llm <- list()
  cfg$llm$model      <- if (is.null(cfg$llm$model)) NULL else as.character(cfg$llm$model)
  cfg$llm$enabled    <- if (is.null(cfg$llm$enabled)) TRUE else isTRUE(cfg$llm$enabled)
  cfg$llm$chunk_size <- if (is.null(cfg$llm$chunk_size)) 20L else as.integer(cfg$llm$chunk_size)
  cfg$llm$temperature <- if (is.null(cfg$llm$temperature)) 0 else as.numeric(cfg$llm$temperature)
  cfg$llm$timeout    <- if (is.null(cfg$llm$timeout)) 300 else as.numeric(cfg$llm$timeout)
  cfg$llm$retries    <- if (is.null(cfg$llm$retries)) 3L else as.integer(cfg$llm$retries)
  cfg$llm$max_tokens <- if (is.null(cfg$llm$max_tokens)) 4096L else as.integer(cfg$llm$max_tokens)

  cfg$fallback_mode <- match.arg(as.character(cfg$fallback_mode),
                                 c("none", "manual", "marker_rule", "llm"))
  cfg$exclude_lineages <- as.character(unlist(cfg$exclude_lineages))

  cfg
}

#' Turn the `lineage_rules` config entry into the data.frame `assign_lineage()`
#' expects.
#'
#' Accepts either a list of `{pattern, lineage}` objects or a two-column table.
as_lineage_rules <- function(x) {
  if (is.null(x) || !length(x)) return(NULL)
  if (is.data.frame(x)) {
    return(data.frame(pattern = as.character(x[[1]]),
                      lineage = as.character(x[[2]]),
                      stringsAsFactors = FALSE))
  }
  pat <- vapply(x, function(z) as.character(z$pattern %||% NA_character_), character(1))
  lin <- vapply(x, function(z) as.character(z$lineage %||% NA_character_), character(1))
  ok <- !is.na(pat) & !is.na(lin)
  if (!any(ok)) return(NULL)
  data.frame(pattern = pat[ok], lineage = lin[ok], stringsAsFactors = FALSE)
}

#' Minimal null-coalescing operator.
`%||%` <- function(a, b) if (is.null(a)) b else a

#' Snapshot of everything that affects the result, minus secrets.
#'
#' Written next to the results so a run can be reproduced and audited later.
config_snapshot <- function(cfg) {
  snap <- cfg
  if (!is.null(snap$llm)) {
    snap$llm$api_key <- NULL      # never stored
  }
  snap
}
