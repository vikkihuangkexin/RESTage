# ============================================================
#  llm_api.R - Lightweight client for custom OpenAI-compatible APIs
#
#  Design goals:
#    1) Avoid the openai R package, whose base_url is fixed to api.openai.com.
#    2) Support any OpenAI-compatible base_url.
#    3) Adapt request parameters for GPT-5/GPT-6 and o-series reasoning models.
#    4) Let the upstream GPTCelltype::gptcelltype() use a custom endpoint through
#       patch_openai_base_url().
# ============================================================

# ---------- Configuration ----------

#' Read an environment file in key=value format.
read_env_file <- function(path) {
  if (!file.exists(path)) return(list())
  ln <- readLines(path, warn = FALSE, encoding = "UTF-8")
  ln <- trimws(ln)
  ln <- ln[nzchar(ln) & !grepl("^#", ln)]
  out <- list()
  for (l in ln) {
    kv <- strsplit(l, "=", fixed = TRUE)[[1]]
    if (length(kv) >= 2) {
      k <- trimws(kv[1]); v <- trimws(paste(kv[-1], collapse = "="))
      v <- sub('^["\']', "", v); v <- sub('["\']$', "", v)
      out[[k]] <- v
    }
  }
  out
}

#' Get API configuration (environment variables, config/api.env, then defaults).
#' @param project_dir GPTCelltype project root.
get_api_config <- function(project_dir = ".") {
  envf <- read_env_file(file.path(project_dir, "config", "api.env"))
  getv <- function(name, default = NULL) {
    v <- Sys.getenv(name, unset = "")
    if (nzchar(v)) return(v)
    if (!is.null(envf[[name]])) return(envf[[name]])
    default
  }
    base_url <- sub("/+$", "", getv("OPENAI_BASE_URL", ""))
    api_key  <- trimws(getv("OPENAI_API_KEY", ""))
    # Do not hard-code a base_url because endpoints vary by deployment. An empty
    # value is reported by chat_completion(). Do not infer a provider from the
    # API-key prefix; use the configured endpoint.
  list(
    base_url   = base_url,
    api_key    = api_key,
    model      = getv("GPTCelltype_MODEL", ""),
    fallback   = getv("GPTCelltype_MODEL_FALLBACK", ""),
    timeout    = as.numeric(getv("GPTCelltype_TIMEOUT", "300")),
    retries    = as.integer(getv("GPTCelltype_RETRIES", "3")),
    chunk_size = as.integer(getv("GPTCelltype_CHUNK_SIZE", "20")),
    send_temperature = tolower(getv("GPTCelltype_SEND_TEMPERATURE", "false")) %in% c("true", "1", "yes"),
    mock = tolower(getv("GPTCelltype_MOCK", "false")) %in% c("true", "1", "yes")
  )
}

# ---------- HTTP client ----------

#' Check whether a model is a reasoning model (GPT-5/6 or an o-series model).
is_reasoning_model <- function(model) {
  grepl("^(gpt-?[5-9]|gpt-?[0-9]{2}|o[0-9])", tolower(model))
}

#' Send one chat/completions request.
#' @param messages list(list(role=, content=))
#' @return list(content=, raw=, model=)
llm_chat_once <- function(messages, model, cfg,
                          max_tokens = 4096,
                          temperature = 0,
                          extra_body = list()) {
  if (!nzchar(cfg$api_key)) {
    stop("OPENAI_API_KEY is not configured; set it in config/api.env or the environment.", call. = FALSE)
  }
    if (!nzchar(cfg$base_url)) {
      stop("OPENAI_BASE_URL is not configured; set it to an OpenAI-compatible endpoint, e.g. ",
           "https://<service-host>/v1.", call. = FALSE)
    }
  if (is_reasoning_model(model)) {
    body$max_completion_tokens <- max_tokens
  } else {
    body$max_tokens <- max_tokens
    if (isTRUE(cfg$send_temperature)) body$temperature <- temperature
  }
  for (nm in names(extra_body)) body[[nm]] <- extra_body[[nm]]

  h <- curl::new_handle()
  curl::handle_setheaders(h,
    "Authorization" = paste("Bearer", cfg$api_key),
    "Content-Type"  = "application/json"
  )
  curl::handle_setopt(h,
    post        = TRUE,
    postfields  = charToRaw(jsonlite::toJSON(body, auto_unbox = TRUE)),
    timeout     = cfg$timeout,
    connecttimeout = 30
  )

  res <- tryCatch(curl::curl_fetch_memory(url, handle = h),
                  error = function(e) stop("HTTP request failed: ", conditionMessage(e), call. = FALSE))
  txt <- rawToChar(res$content)
  Encoding(txt) <- "UTF-8"

  if (res$status_code >= 400) {
    msg <- txt
    parsed0 <- tryCatch(jsonlite::fromJSON(txt, simplifyVector = FALSE), error = function(e) NULL)
    if (!is.null(parsed0$error$message)) msg <- parsed0$error$message
    stop(sprintf("API returned %s: %s", res$status_code, msg), call. = FALSE)
  }

  parsed <- jsonlite::fromJSON(txt, simplifyVector = FALSE)
  if (!is.null(parsed$error)) stop("API error: ", parsed$error$message, call. = FALSE)

  choice <- parsed$choices[[1]]
  content <- choice$message$content
  if (is.null(content) && !is.null(choice$text)) content <- choice$text
  if (is.list(content)) {
    # Handle content returned as an array of parts.
    content <- paste(vapply(content, function(x) {
      if (!is.null(x$text)) x$text else as.character(unlist(x))
    }, character(1)), collapse = "\n")
  }
  if (is.null(content)) content <- ""
  list(content = content, raw = parsed, model = model,
       usage = parsed$usage)
}

#' Call chat with retries and model fallback.
llm_chat <- function(messages, cfg = NULL, model = NULL,
                     max_tokens = 4096, temperature = 0,
                     extra_body = list(), quiet = FALSE) {
  if (is.null(cfg)) cfg <- get_api_config()
  models <- unique(c(model %||% cfg$model, cfg$fallback, cfg$model))
  models <- models[!is.na(models) & nzchar(models)]
  if (length(models) == 0) {
    stop("No model is configured; set GPTCelltype_MODEL in config/api.env or the environment.",
         call. = FALSE)
  }
  last_err <- NULL
  for (m in models) {
    for (i in seq_len(max(1L, cfg$retries))) {
      out <- tryCatch(
        llm_chat_once(messages, m, cfg, max_tokens, temperature, extra_body),
        error = function(e) { last_err <<- e; NULL }
      )
      if (!is.null(out) && nzchar(out$content)) {
        if (!quiet) message(sprintf("[llm_chat] model=%s attempt=%d succeeded", m, i))
        return(out)
      }
      if (!is.null(last_err) && !quiet) {
        message(sprintf("[llm_chat] model=%s attempt=%d failed: %s", m, i, conditionMessage(last_err)))
      }
      Sys.sleep(min(2^i, 15))
    }
  }
  stop("All models and retries failed: ", conditionMessage(last_err), call. = FALSE)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

# ---------- Enable custom base_url for upstream openai / GPTCelltype ----------

#' Route upstream openai::create_chat_completion through a custom endpoint.
#' Replace the same-named function in the openai namespace with llm_chat() and
#' return the structure expected by the package. This lets the upstream
#' GPTCelltype::gptcelltype() use custom endpoints and GPT-5/6 without code changes.
patch_openai_base_url <- function(cfg = NULL, max_tokens = 4096) {
  if (!requireNamespace("openai", quietly = TRUE)) {
    message("The openai package is not installed; skipping the patch.")
    return(invisible(FALSE))
  }
  if (is.null(cfg)) cfg <- get_api_config()
  relay_fun <- function(model, messages = NULL, message = NULL, temperature = 1,
                        top_p = 1, n = 1, stream = FALSE, stop = NULL,
                        max_tokens_arg = NULL, presence_penalty = 0,
                        frequency_penalty = 0, logit_bias = NULL, user = NULL,
                        openai_api_key = Sys.getenv("OPENAI_API_KEY"),
                        openai_organization = NULL, ...) {
    if (is.null(messages)) messages <- message
    cfg2 <- cfg
    if (nzchar(openai_api_key)) cfg2$api_key <- openai_api_key
    mt <- if (!is.null(max_tokens_arg)) max_tokens_arg else max_tokens
    out <- llm_chat(messages = messages, cfg = cfg2, model = model,
                    max_tokens = mt, temperature = temperature)
    list(
      choices = data.frame(message.content = out$content, role = "assistant",
                           stringsAsFactors = FALSE),
      usage = out$usage, model = model, raw = out$raw
    )
  }
  assignInNamespace("create_chat_completion", relay_fun, ns = "openai")
  message("Patched openai::create_chat_completion: base_url=", cfg$base_url,
          ", model=", cfg$model)
  invisible(TRUE)
}
