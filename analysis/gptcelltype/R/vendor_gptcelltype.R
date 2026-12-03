# ============================================================
#  vendor_gptcelltype.R - Fallback compatible implementation of
#  GPTCelltype::gptcelltype().
#
#  Purpose:
#    If the GPTCelltype package cannot be installed from GitHub, this file
#    provides a compatible implementation with custom base_url support,
#    GPT-5/6 models, and cluster names in the returned labels.
#
#  The behavior follows the upstream implementation (Hou & Ji, Nature Methods
#  2024, MIT License):
#    - Accepts FindAllMarkers() output or a gene list.
#    - Sends requests in chunks of 30 clusters.
#    - Prompt: "Identify cell types of <tissue> cells using the following
#      markers separately for each row. Only provide the cell type name..."
#
#  Upstream source: https://github.com/Winnie09/GPTCelltype/blob/master/R/gptcelltype.R
# ============================================================

gptcelltype_compat <- function(input, tissuename = NULL, model = NULL,
                               topgenenumber = 10, cfg = NULL,
                               project_dir = ".", verbose = TRUE) {
  if (is.null(cfg)) cfg <- get_api_config(project_dir)
  if (is.null(model)) model <- cfg$model

  if (is.list(input) && !is.data.frame(input)) {
    input <- sapply(input, paste, collapse = ",")
  } else if (is.data.frame(input)) {
    input <- input[input$avg_log2FC > 0, , drop = FALSE]
    input <- tapply(input$gene, list(input$cluster),
                    function(i) paste0(i[seq_len(min(topgenenumber, length(i)))],
                                       collapse = ","))
  }

  head <- paste0("Identify cell types of ", tissuename,
                 " cells using the following markers separately for each\n row. ",
                 "Only provide the cell type name. Do not show numbers before the name.\n ",
                 "Some can be a mixture of multiple cell types.\n")

  cutnum <- ceiling(length(input) / 30)
  cid <- if (cutnum > 1) as.numeric(cut(seq_along(input), cutnum)) else rep(1, length(input))

  allres <- lapply(seq_len(cutnum), function(i) {
    id <- which(cid == i)
    prompt <- paste0(head, paste(input[id], collapse = "\n"))
    for (attempt in seq_len(3)) {
      out <- llm_chat(list(list(role = "user", content = prompt)),
                      cfg = cfg, model = model,
                      max_tokens = max(1024, 80 * length(id) + 512),
                      temperature = 0, quiet = !verbose)
      res <- trimws(strsplit(out$content, "\n", fixed = TRUE)[[1]])
      res <- res[nzchar(res)]
      if (length(res) >= length(id)) {
        res <- res[seq_along(id)]
        names(res) <- names(input)[id]
        return(res)
      }
    }
    r <- rep("Unknown", length(id)); names(r) <- names(input)[id]; r
  })
  out <- unlist(allres)
  out <- gsub(",$", "", out)
  message("Review GPT labels before downstream analysis.")
  out
}

#' Unified annotation entry point: use upstream GPTCelltype with the custom
#' endpoint patch when available, otherwise use the compatible fallback.
gptcelltype_any <- function(input, tissuename = NULL, model = NULL,
                            topgenenumber = 10, cfg = NULL, project_dir = ".") {
  if (is.null(cfg)) cfg <- get_api_config(project_dir)
  if (is.null(model)) model <- cfg$model
  if (is.null(model) || !nzchar(model)) {
    stop("No model is configured; set GPTCelltype_MODEL in config/api.env or the environment.",
         call. = FALSE)
  }
  if (requireNamespace("GPTCelltype", quietly = TRUE) &&
      requireNamespace("openai", quietly = TRUE)) {
    patch_openai_base_url(cfg)
    return(GPTCelltype::gptcelltype(input, tissuename = tissuename,
                                    model = model, topgenenumber = topgenenumber))
  }
  gptcelltype_compat(input, tissuename = tissuename, model = model,
                     topgenenumber = topgenenumber, cfg = cfg,
                     project_dir = project_dir)
}
