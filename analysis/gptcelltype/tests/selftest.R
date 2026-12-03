# ============================================================
# selftest.R — offline module checks
# Checks configuration, prompt construction, reasoning-model detection,
# the optional openai compatibility patch, and response parsing.
# Usage: Rscript tests/selftest.R
# ============================================================

proj_dir <- normalizePath(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE)[1])))
if (is.na(proj_dir) || !nzchar(proj_dir)) proj_dir <- getwd()
# Search parent directories for the project root containing R/llm_api.R.
find_root <- function(d) {
  for (i in 1:4) {
    if (file.exists(file.path(d, "R", "llm_api.R"))) return(d)
    d <- dirname(d)
  }
  d
}
proj_dir <- find_root(proj_dir)
setwd(proj_dir)
options(gptcelltype.dir = proj_dir)
source(file.path(proj_dir, "R", "llm_api.R"))
source(file.path(proj_dir, "R", "gptcelltype_immune.R"))
source(file.path(proj_dir, "R", "vendor_gptcelltype.R"))

ok <- 0; fail <- 0
check <- function(name, cond) {
  if (isTRUE(cond)) { cat("  PASS  ", name, "\n", sep = ""); ok <<- ok + 1 }
  else { cat("  FAIL  ", name, "\n", sep = ""); fail <<- fail + 1 }
}

cat("== 1. Configuration ==\n")
cfg <- get_api_config(proj_dir)
check("model setting is scalar", length(cfg$model) == 1L)
cfg_no_model <- cfg
cfg_no_model$model <- ""
cfg_no_model$fallback <- ""
model_error <- tryCatch({
  llm_chat(list(list(role = "user", content = "test")), cfg = cfg_no_model)
  ""
}, error = function(e) conditionMessage(e))
check("missing model setting has a clear error",
      grepl("GPTCelltype_MODEL", model_error, fixed = TRUE))
check("retries>=1", cfg$retries >= 1)

# Do not embed a provider URL as the base_url default. When it is unset, check
# that the error names OPENAI_BASE_URL rather than passing on an unrelated error.
if (!nzchar(cfg$base_url)) {
  old_env <- Sys.getenv("OPENAI_API_KEY", unset = NA)
  Sys.setenv(OPENAI_API_KEY = "dummy-key-for-test")
  cfg2 <- get_api_config(proj_dir)
  r <- try(llm_chat_once(list(list(role = "user", content = "x")),
                         cfg2$model, cfg2), silent = TRUE)
  if (is.na(old_env)) Sys.unsetenv("OPENAI_API_KEY") else
    Sys.setenv(OPENAI_API_KEY = old_env)
  check("missing base_url error names OPENAI_BASE_URL",
        inherits(r, "try-error") &&
          grepl("OPENAI_BASE_URL", as.character(r), fixed = TRUE))
} else {
  check("base_url is configured; skip the missing-value check", TRUE)
}
check("chunk_size>=1", cfg$chunk_size >= 1)
cat("       base_url=", cfg$base_url, " model=", cfg$model, " fallback=", cfg$fallback, "\n", sep = "")

cat("== 2. Reasoning-model detection ==\n")
check("gpt-4o is not a reasoning model", !is_reasoning_model("gpt-4o"))
check("gpt-5 models are reasoning models", is_reasoning_model("gpt-5-example"))
check("o-series models are reasoning models", is_reasoning_model("o3-example"))

cat("== 3. Prompt construction ==\n")
fake_markers <- data.frame(
  p_val = c(1e-9, 1e-8, 1e-7, 1e-9, 1e-8, 1e-7),
  avg_log2FC = c(2.1, 1.8, 1.5, 1.9, 2.2, 1.4),
  pct.1 = c(0.8, 0.7, 0.6, 0.75, 0.85, 0.65),
  pct.2 = c(0.1, 0.12, 0.15, 0.2, 0.11, 0.14),
  p_val_adj = c(1e-8, 1e-7, 1e-6, 1e-8, 1e-7, 1e-6),
  cluster = c("0", "0", "0", "1", "1", "1"),
  gene = c("CD3D", "CD3E", "CD2", "CD79A", "MS4A1", "CD19"),
  stringsAsFactors = FALSE
)
pr <- show_immune_prompt(fake_markers, tissuename = "human PBMC", topgenenumber = 2)
pr_lines <- strsplit(pr, "\n", fixed = TRUE)[[1]]
check("prompt contains a cluster row", any(grepl("^0:CD3D,CD3E", pr_lines)))
check("prompt contains the tissue name", grepl("human PBMC", pr, fixed = TRUE))
# Responses include each row label so annotations can be mapped back to clusters.
check("prompt requests one response per labeled row",
      grepl("Copy the row label verbatim", pr, fixed = TRUE))
cat("  ---- Prompt example ----\n")
cat(paste0("  ", strsplit(pr, "\n")[[1]], collapse = "\n"), "\n")

cat("== 4. Response parsing ==\n")
r1 <- parse_celltype_response("CD4+ naive T cell\nB cell\n", 2)
check("two valid response lines", identical(r1, c("CD4+ naive T cell", "B cell")))
r2 <- parse_celltype_response("1. CD4+ naive T cell\n2. Memory B cell\n", 2)
check("remove numbering", identical(r2, c("CD4+ naive T cell", "Memory B cell")))
r3 <- parse_celltype_response("only one line", 2)
check("return NULL when response lines are missing", is.null(r3))

cat("== 5. openai compatibility patch ==\n")
if (requireNamespace("openai", quietly = TRUE)) {
  check("patch succeeds", isTRUE(patch_openai_base_url(cfg)))
  f <- get("create_chat_completion", envir = asNamespace("openai"))
  check("compatibility implementation is installed",
        !any(grepl("api.openai.com", deparse(body(f)), fixed = TRUE)))
} else {
  cat("  SKIP  openai package is not installed\n")
}

cat("== 6. Optional GPTCelltype package ==\n")
if (requireNamespace("GPTCelltype", quietly = TRUE)) {
  pr2 <- GPTCelltype::gptcelltype(
    list(c0 = c("CD3D", "CD3E"), c1 = c("CD79A", "MS4A1")),
    tissuename = "human PBMC", model = "test-model"
  )
  check("return prompt when OPENAI_API_KEY is unset",
        grepl("Identify cell types", pr2, fixed = TRUE))
} else {
  cat("  SKIP  GPTCelltype package is not installed\n")
}

cat("\n==== Self-test: ", ok, " passed, ", fail, " failed ====\n", sep = "")
if (fail > 0) quit(status = 1)
