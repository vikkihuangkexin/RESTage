#!/usr/bin/env Rscript
# =============================================================================
# annotate_immune_subgroups.R -- CLI entry point
#
# Usage
#   Rscript annotate_immune_subgroups.R --config <file> [options]
#
# Options
#   --config <file>     JSON or YAML run configuration (required)
#   --outdir <dir>      Override config output_dir
#   --fallback <mode>   none | manual | marker_rule | llm
#   --manual-labels <f> Cluster -> label table used by --fallback manual
#   --model <id>        Override config llm.model
#   --dry-run           Build prompts and write them; make no network calls
#   --help              Show this message
#
# Exit codes
#   0  success
#   1  configuration or input error
#   2  runtime error
# =============================================================================

## ---- locate module helpers -----------------------------------------------
script_path <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (length(f)) normalizePath(f[1], mustWork = FALSE) else NA_character_
}
SELF <- script_path()

PKG_DIR <- if (is.na(SELF)) getwd() else dirname(SELF)
if (!file.exists(file.path(PKG_DIR, "R", "config.R"))) {
  stop("module helper files are missing under: ", PKG_DIR)
}

for (f in c("config.R", "llm_api.R", "markers.R", "prompts.R", "parsers.R",
            "taxonomy.R", "fallback.R", "annotate_core.R")) {
  fp <- file.path(PKG_DIR, "R", f)
  if (!file.exists(fp)) {
    stop("missing module: ", fp)
  }
  source(fp)
}

## ---- argument parsing -----------------------------------------------------
parse_args <- function(argv) {
  out <- list(config = NULL, outdir = NULL, fallback = NULL,
              manual_labels = NULL, model = NULL,
              dry_run = FALSE, help = FALSE)
  i <- 1L
  while (i <= length(argv)) {
    a <- argv[[i]]
    nxt <- function() {
      if (i + 1L > length(argv)) stop("option ", a, " needs a value")
      argv[[i + 1L]]
    }
    if (a %in% c("-h", "--help")) {
      out$help <- TRUE; i <- i + 1L
    } else if (a == "--config") {
      out$config <- nxt(); i <- i + 2L
    } else if (a == "--outdir") {
      out$outdir <- nxt(); i <- i + 2L
    } else if (a == "--fallback") {
      out$fallback <- nxt(); i <- i + 2L
    } else if (a == "--manual-labels") {
      out$manual_labels <- nxt(); i <- i + 2L
    } else if (a == "--model") {
      out$model <- nxt(); i <- i + 2L
    } else if (a == "--dry-run") {
      out$dry_run <- TRUE; i <- i + 1L
    } else {
      stop("unknown option: ", a, " (use --help)")
    }
  }
  out
}

usage <- function() {
  cat(
"gptcelltype annotation

Usage:
  Rscript annotate_immune_subgroups.R --config <file> [options]

Options:
  --config <file>       JSON or YAML run configuration (required)
  --outdir <dir>        Override the configured output directory
  --fallback <mode>     none | manual | marker_rule | llm
  --manual-labels <f>   Cluster -> label table for --fallback manual
  --model <id>          Override the configured model id
  --dry-run             Build prompts only; no network calls
  -h, --help            Show this message

Environment:
  OPENAI_API_KEY        Required for --fallback llm (never read from a file)
  OPENAI_BASE_URL       Optional OpenAI-compatible endpoint

Example:
  OPENAI_API_KEY=... Rscript annotate_immune_subgroups.R \\
      --config examples/annotation_example.json
", sep = "")
}

main <- function() {
  argv <- commandArgs(trailingOnly = TRUE)
  opt <- tryCatch(parse_args(argv), error = function(e) {
    cat("error:", conditionMessage(e), "\n\n"); usage(); quit(status = 1L)
  })
  if (isTRUE(opt$help) || is.null(opt$config)) { usage(); quit(status = if (isTRUE(opt$help)) 0L else 1L) }

  cfg <- tryCatch(read_config(opt$config), error = function(e) {
    cat("configuration error:", conditionMessage(e), "\n"); quit(status = 1L)
  })

  if (!is.null(opt$outdir))        cfg$output_dir <- opt$outdir
  if (!is.null(opt$fallback))      cfg$fallback_mode <- opt$fallback
  if (!is.null(opt$manual_labels)) cfg$manual_labels <- opt$manual_labels
  if (!is.null(opt$model))         cfg$llm$model <- opt$model

  ok <- tryCatch({
    run_annotation(cfg, dry_run = isTRUE(opt$dry_run), verbose = TRUE,
                   config_path = opt$config)
    TRUE
  }, error = function(e) {
    cat("runtime error:", conditionMessage(e), "\n")
    FALSE
  })
  quit(status = if (ok) 0L else 2L)
}

main()
