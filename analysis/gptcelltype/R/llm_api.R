# =============================================================================
# llm_api.R -- Minimal OpenAI-compatible chat client
#
# License: MIT (compatible with the RESTage project license)
#
# Design rules (see DELIVERY.md):
#   * Credentials are read from environment variables ONLY. Nothing secret is
#     ever read from a file, written to disk, or included in logs.
#   * No default provider, endpoint, or model is baked in. The caller must
#     supply a model; the endpoint must come from config or the environment.
#   * No machine-specific paths. No organ/cancer assumptions.
#   * A deterministic "mock" mode exists so the pipeline can be exercised
#     end to end without network access.
#
# Environment variables consumed:
#   OPENAI_API_KEY   (required unless mock/manual mode)
#   OPENAI_BASE_URL  (optional; if unset, https://api.openai.com/v1 is used)
# =============================================================================

# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

#' Which HTTP backend is available, best first.
#'
#' Base R cannot send a POST body: `url()` only opens a read connection, so the
#' earlier "base R fallback" could never have worked. The three supported routes
#' are the `curl` package, the `httr` package, and the `curl` command-line binary.
#'
#' The choice can be forced with `options(gptcelltype.http_backend = "...")`,
#' which is useful when one route is present but misbehaving, and lets the test
#' suite exercise every branch on one machine.
http_backend <- function() {
  forced <- getOption("gptcelltype.http_backend", NULL)
  if (!is.null(forced) && nzchar(forced)) {
    if (forced == "none") return(NA_character_)
    if (forced == "curl-package" && requireNamespace("curl", quietly = TRUE)) {
      return("curl-package")
    }
    if (forced == "httr-package" && requireNamespace("httr", quietly = TRUE)) {
      return("httr-package")
    }
    if (forced == "curl-binary" && nzchar(Sys.which("curl"))) {
      return("curl-binary")
    }
    ## An unavailable forced backend falls through to auto-detection rather than
    ## failing, so a stale option cannot break a working installation.
  }
  if (requireNamespace("curl", quietly = TRUE)) return("curl-package")
  if (requireNamespace("httr", quietly = TRUE)) return("httr-package")
  if (nzchar(Sys.which("curl")))                return("curl-binary")
  NA_character_
}

#' Human-readable description of the HTTP layer in use.
http_backend_summary <- function() {
  b <- http_backend()
  if (is.na(b)) return("none (LLM mode unavailable)")
  switch(b,
    "curl-package" = "curl package",
    "httr-package" = "httr package",
    "curl-binary"  = sprintf("curl binary (%s)", Sys.which("curl"))
  )
}

#' POST a JSON body and return the response.
#'
#' Tries, in order: the `curl` package, the `httr` package, the `curl` binary.
#' Returns a list with
#'   status  integer HTTP status (NA if the transport itself failed)
#'   body    character raw response body
#'   error   character transport error message, or NA
http_post_json <- function(url, headers, body_json, timeout = 300) {
  out <- list(status = NA_integer_, body = NA_character_, error = NA_character_)
  backend <- http_backend()

  if (is.na(backend)) {
    out$error <- paste("no HTTP backend available: install the 'curl' or 'httr'",
                       "package, or put the 'curl' command on PATH")
    return(out)
  }

  if (backend == "curl-package") {
    h <- curl::new_handle()
    curl::handle_setheaders(h, .list = headers)
    curl::handle_setopt(h, post = TRUE, postfields = body_json,
                        timeout = timeout, connecttimeout = 30)
    r <- try(curl::curl_fetch_memory(url, handle = h), silent = TRUE)
    if (inherits(r, "try-error")) {
      out$error <- conditionMessage(attr(r, "condition"))
      return(out)
    }
    out$status <- r$status_code
    out$body   <- rawToChar(r$content)
    return(out)
  }

  if (backend == "httr-package") {
    r <- try(httr::POST(url, do.call(httr::add_headers, headers),
                        body = body_json, encode = "raw",
                        httr::timeout(timeout)), silent = TRUE)
    if (inherits(r, "try-error")) {
      out$error <- conditionMessage(attr(r, "condition"))
      return(out)
    }
    out$status <- httr::status_code(r)
    out$body   <- httr::content(r, "text", encoding = "UTF-8")
    return(out)
  }

  ## curl binary. The payload and the headers go to temporary files and are
  ## referenced with @, so no character in the body or the credential can be
  ## interpreted as shell syntax.
  tmp_body <- tempfile("gptcelltype_body_")
  tmp_head <- tempfile("gptcelltype_head_")
  tmp_resp <- tempfile("gptcelltype_resp_")
  on.exit(unlink(c(tmp_body, tmp_head, tmp_resp)), add = TRUE)

  writeLines(body_json, tmp_body, useBytes = TRUE)
  writeLines(vapply(names(headers), function(k) {
    sprintf("%s: %s", k, as.character(headers[[k]]))
  }, character(1)), tmp_head, useBytes = TRUE)

  res <- suppressWarnings(system2(
    "curl",
    c("--silent", "--show-error", "--max-time", format(timeout),
      "-X", "POST",
      "-H", paste0("@", shQuote(tmp_head)),
      "--data-binary", paste0("@", shQuote(tmp_body)),
      "-o", shQuote(tmp_resp),
      "-w", shQuote("%{http_code}"),
      shQuote(url)),
    stdout = TRUE, stderr = TRUE))

  code_txt <- if (length(res)) utils::tail(res, 1) else NA_character_
  n <- suppressWarnings(as.integer(code_txt))
  if (is.na(n) || n == 0L) {
    out$error <- paste("curl invocation failed:",
                       paste(utils::head(res, 3), collapse = " "))
    return(out)
  }
  out$status <- n
  out$body <- if (file.exists(tmp_resp)) {
    paste(readLines(tmp_resp, warn = FALSE), collapse = "\n")
  } else NA_character_
  out
}

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

#' Resolve the LLM configuration.
#'
#' Credentials come from environment variables only. Everything else may be
#' overridden by the caller. Values that are absent are left as `NULL` except
#' `base_url`, which falls back to the public OpenAI endpoint.
#'
#' @param model        Model id. Required for real (non-mock) calls.
#' @param base_url     OpenAI-compatible endpoint.
#' @param timeout      Per-request timeout in seconds.
#' @param retries      Number of retries on transport/parse failure.
#' @param chunk_size   Rows per request.
#' @param temperature  Sampling temperature (0 recommended for labelling).
#' @param mock         If TRUE, no network calls are made.
#' @param max_tokens   Upper bound for the completion.
llm_config <- function(model = NULL,
                       base_url = NULL,
                       timeout = 300,
                       retries = 3,
                       chunk_size = 20,
                       temperature = 0,
                       mock = FALSE,
                       max_tokens = 4096) {
  key <- Sys.getenv("OPENAI_API_KEY", unset = "")
  bu  <- base_url
  if (is.null(bu) || !nzchar(bu)) {
    bu <- Sys.getenv("OPENAI_BASE_URL", unset = "")
  }
  if (!nzchar(bu)) bu <- "https://api.openai.com/v1"

  list(
    base_url    = sub("/+$", "", bu),
    api_key     = key,
    model       = model,
    timeout     = as.numeric(timeout),
    retries     = as.integer(retries),
    chunk_size  = as.integer(chunk_size),
    temperature = as.numeric(temperature),
    max_tokens  = as.integer(max_tokens),
    mock        = isTRUE(mock)
  )
}

#' TRUE if the configuration can perform a real request.
llm_is_ready <- function(cfg) {
  if (isTRUE(cfg$mock)) return(TRUE)
  nzchar(cfg$api_key) && !is.null(cfg$model) && nzchar(cfg$model) &&
    !is.na(http_backend())
}

#' A short, secret-free description of the configuration, safe to log.
llm_describe <- function(cfg) {
  sprintf("endpoint=%s model=%s mock=%s transport=%s timeout=%ss retries=%d chunk_size=%d",
          cfg$base_url,
          if (is.null(cfg$model)) "<unset>" else cfg$model,
          isTRUE(cfg$mock), http_backend_summary(), cfg$timeout, cfg$retries,
          cfg$chunk_size)
}

# ---------------------------------------------------------------------------
# Chat call
# ---------------------------------------------------------------------------

#' Whether a model id looks like a reasoning model.
#'
#' Reasoning models reject `temperature` and use a different token-limit field
#' on some gateways. We keep this heuristic small and overridable.
is_reasoning_model <- function(model) {
  grepl("^(gpt-?[5-9]|gpt-?[0-9]{2}|o[0-9])", tolower(as.character(model)))
}

#' Perform one chat completion.
#'
#' @param messages list of list(role=, content=)
#' @param cfg      result of llm_config()
#' @param quiet    suppress progress messages
#' @return list(content=, raw=, model=, ok=, error=)
llm_chat <- function(messages, cfg, quiet = FALSE) {
  if (isTRUE(cfg$mock)) {
    return(list(content = "", raw = "", model = cfg$model, ok = TRUE,
                error = NA_character_, mock = TRUE))
  }
  if (!nzchar(cfg$api_key)) {
    return(list(content = "", raw = "", model = cfg$model, ok = FALSE,
                error = "OPENAI_API_KEY is not set"))
  }
  if (is.null(cfg$model) || !nzchar(cfg$model)) {
    return(list(content = "", raw = "", model = cfg$model, ok = FALSE,
                error = "model id is not configured"))
  }

  payload <- list(model = cfg$model, messages = messages)
  ## Reasoning models reject sampling controls on several gateways.
  if (!is_reasoning_model(cfg$model)) payload$temperature <- cfg$temperature
  payload$max_tokens <- cfg$max_tokens

  body <- jsonlite::toJSON(payload, auto_unbox = TRUE, null = "null")

  url <- paste0(cfg$base_url, "/chat/completions")
  headers <- list(
    "Content-Type"  = "application/json",
    "Authorization" = paste("Bearer", cfg$api_key)
  )

  last_err <- NA_character_
  for (attempt in seq_len(max(1L, cfg$retries))) {
    res <- http_post_json(url, headers, body, timeout = cfg$timeout)

    if (!is.na(res$error)) {
      last_err <- res$error
    } else if (is.na(res$status)) {
      last_err <- "no response"
    } else if (res$status >= 400) {
      ## Deliberately do not echo the body verbatim: gateways sometimes echo
      ## request fragments. Keep a short, structured message instead.
      last_err <- sprintf("HTTP %d", res$status)
      parsed <- try(jsonlite::fromJSON(res$body, simplifyVector = FALSE),
                    silent = TRUE)
      if (!inherits(parsed, "try-error") && !is.null(parsed$error$message)) {
        msg <- substr(as.character(parsed$error$message), 1, 300)
        last_err <- paste0(last_err, ": ", msg)
      }
    } else {
      parsed <- try(jsonlite::fromJSON(res$body, simplifyVector = FALSE),
                    silent = TRUE)
      if (inherits(parsed, "try-error")) {
        last_err <- "response was not valid JSON"
      } else {
        content <- parsed$choices[[1]]$message$content
        if (is.null(content)) {
          last_err <- "response contained no message content"
        } else {
          return(list(content = as.character(content),
                      raw = res$body,
                      model = cfg$model,
                      ok = TRUE,
                      error = NA_character_))
        }
      }
    }

    if (!quiet) {
      message(sprintf("  [llm] attempt %d/%d failed: %s", attempt,
                      max(1L, cfg$retries), last_err))
    }
    if (attempt < cfg$retries) Sys.sleep(min(2^attempt, 15))
  }

  list(content = "", raw = "", model = cfg$model, ok = FALSE, error = last_err)
}

#' Convenience wrapper for a single user message.
llm_ask <- function(prompt, cfg, quiet = FALSE) {
  llm_chat(list(list(role = "user", content = prompt)), cfg = cfg, quiet = quiet)
}
