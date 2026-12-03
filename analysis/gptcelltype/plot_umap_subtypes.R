#!/usr/bin/env Rscript
# =============================================================================
# Plot GPTCelltype subtypes on existing UMAP coordinates.
# UMAP is not recomputed; coordinates are read from the source Seurat objects.
# Cell labels are matched to the UMAP cells by barcode.
# =============================================================================
suppressPackageStartupMessages({
  library(Seurat)
  library(ggplot2)
  library(dplyr)
  library(ggrepel)
})

PROJ <- local({
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1], mustWork = FALSE)) else getwd()
})
# Source objects are located under <DATA_ROOT>/<profile>/.
DATA_ROOT <- Sys.getenv("GPTCELLTYPE_DATA_ROOT", unset = file.path(PROJ, "data"))

# The sample map links prefixes in annotation-object cell names to sample IDs in
# the UMAP object. Keep dataset-specific mappings in config/sample_map.csv.
# It is required only when barcodes can collide across merged samples.
sample_map_path <- Sys.getenv("GPTCELLTYPE_SAMPLE_MAP",
                              unset = file.path(PROJ, "config", "sample_map.csv"))
sample_map <- list()
if (file.exists(sample_map_path)) {
  sm <- utils::read.csv(sample_map_path, stringsAsFactors = FALSE,
                        strip.white = TRUE, comment.char = "#")
  miss <- setdiff(c("dataset", "source_prefix", "sample_id"), names(sm))
  if (length(miss)) {
    stop("Sample map is missing columns: ", paste(miss, collapse = ", "),
         " (required: dataset, source_prefix, sample_id)", call. = FALSE)
  }
  for (ds in unique(sm$dataset)) {
    z <- sm[sm$dataset == ds, , drop = FALSE]
    sample_map[[ds]] <- stats::setNames(as.character(z$sample_id),
                                        as.character(z$source_prefix))
  }
}
source(file.path(PROJ, "R", "lineage_markers.R"))
OUT <- Sys.getenv("GPTCELLTYPE_UMAP_OUT",
                  unset = file.path(PROJ, "results", "umap"))
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

bare <- function(x) sub("-1$", "", sub("_\\d+$", "", x))
hcc_key <- function(x) sub("_1_.*$", "", x)

CFG <- list(
  HCC = list(
    umap = file.path(DATA_ROOT, "HCC/seurat_celltypeUmap.rds"),
    gpt  = file.path(DATA_ROOT, "HCC/GPTCelltype/HCC_scRNA_cell_type3_immune_subset_gpt.rds"),
    # Preserve the full compound key after the first sample prefix.
    # The source metadata Cell field matches the GPT object column names.
    key_umap = function(so) as.character(so$Cell),
    key_gpt = function(so) colnames(so)
  ),
  LUAD = list(
    umap = file.path(DATA_ROOT, "LUAD/seurat_celltypeUmap.rds"),
    gpt  = file.path(DATA_ROOT, "LUAD/GPTCelltype/LUAD_Seurat_object2_immune_subset_gpt.rds"),
    key_umap = function(so) colnames(so),
    key_gpt = function(so) colnames(so)
  ),
  MM = list(
    umap = file.path(DATA_ROOT, "MM/seurat_celltypeUmap.rds"),
    gpt  = file.path(DATA_ROOT, "MM/GPTCelltype/harmony_combined_seurat_immune_subset_gpt.rds"),
    # Duplicate barcodes are disambiguated within each sample by occurrence order.
    # orig.ident does not match the sample prefix used in the column names.
    key_umap = function(so) {
      bare_bc <- bare(colnames(so))
      samp <- sub(".*_", "", colnames(so))
      paste(samp, bare_bc, ave(bare_bc, samp, bare_bc, FUN = seq_along), sep = "|")
    },
    key_gpt = function(so) {
      # The annotation and UMAP objects use different sample identifiers, so a
      # mapping is required. Keep it in config/sample_map.csv, not in this script.
      # Columns: dataset, source_prefix, sample_id.
      gsm <- sub("_.*$", "", colnames(so))
      samp_of <- sample_map[["MM"]]
      if (is.null(samp_of)) {
        stop("config/sample_map.csv has no sample mapping for MM; cannot align barcodes",
             call. = FALSE)
      }
      samp <- unname(samp_of[gsm])
      if (anyNA(samp)) {
        stop("The annotation object contains an unregistered sample prefix: ",
             paste(unique(gsm[is.na(samp)]), collapse = ", "),
             "\n  Add the corresponding dataset=MM row to config/sample_map.csv.",
             call. = FALSE)
      }
      bare_bc <- bare(sub("^[^_]+_", "", colnames(so)))
      paste(samp, bare_bc, ave(bare_bc, samp, bare_bc, FUN = seq_along), sep = "|")
    }
  )
)

LINEAGE_PRETTY <- c(
  T = "T", NK = "NK", B = "B", Plasma = "Plasma",
  Monocyte = "Mono", Macrophage = "Macro", DC = "DC",
  Neutrophil = "Neut", Mast = "Mast",
  Megakaryocyte = "Mega/Plt", Erythroid = "Ery",
  Epithelial = "Epi", Endothelial = "Endo",
  Fibroblast = "Fibro", Hepatocyte = "Hep"
)
group_of <- function(lbl) {
  ln <- subset_to_lineage(lbl)
  g <- ifelse(is.na(ln), "Other/unspecified", unname(LINEAGE_PRETTY[ln]))
  g[grepl("proliferat|cycling|dividing", lbl, ignore.case = TRUE)] <- "Proliferating"
  g[is.na(g)] <- "Other/unspecified"
  g
}
big_palette <- function(n) {
  base <- c(
    "#4E79A7","#F28E2B","#E15759","#76B7B2","#59A14F","#EDC948",
    "#B07AA1","#FF9DA7","#9C755F","#BAB0AC","#86BCB6","#D37295",
    "#A0CBE8","#FFBE7D","#8CD17D","#499894","#FABFD2","#D4A6C8",
    "#79706E","#F1CE63","#5F9EA0","#7B68EE","#3CB371","#CD5C5C",
    "#4682B4","#DEB887","#D7B5A6","#B6992D","#9D7660","#86BCB6"
  )
  if (n <= length(base)) base[seq_len(n)] else grDevices::hcl.colors(n, "Dark 3")
}

save_plot <- function(p, name, w, h) {
  ggsave(file.path(OUT, paste0(name, ".pdf")), p, width = w, height = h,
         limitsize = FALSE, device = grDevices::cairo_pdf)
  ggsave(file.path(OUT, paste0(name, ".png")), p, width = w, height = h,
         dpi = 160, limitsize = FALSE)
  cat("  ", name, " ", w, "x", h, "\n", sep = "")
}

base_theme <- theme_bw(base_size = 11) +
  theme(panel.grid = element_blank(),
        axis.text = element_blank(), axis.ticks = element_blank(),
        legend.key.size = unit(0.35, "cm"),
        legend.text = element_text(size = 7),
        plot.title = element_text(face = "bold", size = 12))

args <- commandArgs(trailingOnly = TRUE)
orgs <- if (length(args)) args else c("HCC", "LUAD", "MM")

for (og in orgs) {
  cfg <- CFG[[og]]
  cat("\n====", og, "====\n")
  u <- readRDS(cfg$umap)
  if (!"umap" %in% Reductions(u)) stop(og, " source object has no UMAP reduction")
  emb <- Embeddings(u, "umap")
  ukey <- cfg$key_umap(u)
  if (anyDuplicated(ukey)) stop(og, " UMAP barcode keys are not unique")

  g <- readRDS(cfg$gpt)
  gkey <- cfg$key_gpt(g)
  lab <- as.character(g$immune_subset_gpt)
  names(lab) <- gkey
  # If a key is duplicated, keep its first non-empty annotation.
  lab <- lab[!duplicated(names(lab))]
  hit <- ukey %in% names(lab)
  cat(sprintf("  UMAP %d | GPT %d | matched %d\n", ncol(u), ncol(g), sum(hit)))

  subtype <- rep(NA_character_, ncol(u))
  subtype[hit] <- unname(lab[ukey[hit]])
  subtype[is.na(subtype) | !nzchar(subtype)] <- "Non-immune / not annotated"
  df <- data.frame(
    UMAP_1 = emb[, 1], UMAP_2 = emb[, 2],
    subtype = subtype,
    stringsAsFactors = FALSE
  )
  df$lineage <- ifelse(df$subtype == "Non-immune / not annotated",
                       NA_character_, group_of(df$subtype))
  # Plot all cells as in DimPlot and shuffle points to reduce overplotting.
  df <- df[sample(nrow(df)), ]
  n_ann <- sum(df$subtype != "Non-immune / not annotated")
  cat(sprintf("  Annotated %d (%.1f%%); subtypes: %d\n",
              n_ann, 100 * n_ann / nrow(df),
              length(unique(df$subtype[df$subtype != "Non-immune / not annotated"]))))

  # Reproduce the source celltype UMAP dimensions and grouping.
  Idents(u) <- as.character(Idents(u))
  p0 <- DimPlot(u, reduction = "umap", group.by = "ident", pt.size = 0.3) +
    ggtitle(paste0(og, " celltype_umap (original ident)"))
  save_plot(p0, paste0(og, "_celltype_umap_ident"), 7, 6)
  rm(u, g)
  gc(verbose = FALSE)

  lin_levels <- df %>% filter(!is.na(lineage)) %>% count(lineage) %>%
    arrange(-n) %>% pull(lineage)
  df$lineage_f <- factor(df$lineage, levels = c(lin_levels, "Non-immune / not annotated"))
  pal_l <- setNames(big_palette(length(lin_levels)), lin_levels)
  pal_l["Non-immune / not annotated"] <- "grey85"
  cen_l <- df %>% filter(!is.na(lineage)) %>% group_by(lineage) %>%
    summarise(UMAP_1 = median(UMAP_1), UMAP_2 = median(UMAP_2), n = n(),
              .groups = "drop") %>% filter(n >= 200)
  p1 <- ggplot(df, aes(UMAP_1, UMAP_2, colour = lineage_f)) +
    geom_point(size = 0.25, stroke = 0) +
    geom_label(data = cen_l, aes(UMAP_1, UMAP_2, label = lineage),
               inherit.aes = FALSE, colour = "black", fill = alpha("white", 0.75),
               label.size = 0, size = 3.2, fontface = "bold") +
    scale_colour_manual(values = pal_l, name = "Lineage", na.value = "grey85") +
    guides(colour = guide_legend(override.aes = list(size = 2.6))) +
    labs(title = paste0(og, " — immune lineages"),
         subtitle = "UMAP coordinates from seurat_celltypeUmap.rds") +
    base_theme
  save_plot(p1, paste0(og, "_umap_lineage"), 7, 6)

  sub_levels <- df %>% filter(subtype != "Non-immune / not annotated") %>%
    count(subtype) %>% arrange(-n) %>% pull(subtype)
  df$subtype_f <- factor(df$subtype, levels = c(sub_levels, "Non-immune / not annotated"))
  pal_s <- setNames(big_palette(length(sub_levels)), sub_levels)
  pal_s["Non-immune / not annotated"] <- "grey88"
  cen_s <- df %>% filter(subtype %in% sub_levels) %>% group_by(subtype) %>%
    summarise(UMAP_1 = median(UMAP_1), UMAP_2 = median(UMAP_2), n = n(),
              .groups = "drop") %>% filter(n >= 80)
  p2 <- ggplot(df, aes(UMAP_1, UMAP_2, colour = subtype_f)) +
    geom_point(size = 0.2, stroke = 0) +
    geom_text_repel(data = cen_s, aes(UMAP_1, UMAP_2, label = subtype),
                    inherit.aes = FALSE, colour = "black", size = 2.4,
                    bg.color = "white", bg.r = 0.12, max.overlaps = Inf,
                    force = 3, max.time = 4, max.iter = 12000, seed = 42,
                    min.segment.length = 0.2, segment.size = 0.2,
                    segment.colour = "grey40") +
    scale_colour_manual(values = pal_s, name = "Subtype") +
    guides(colour = guide_legend(override.aes = list(size = 2.4), ncol = 1)) +
    coord_fixed(ratio = 1) +
    labs(title = paste0(og, " — immune subtypes"),
         subtitle = paste0(length(sub_levels),
                           " subtypes; same UMAP as celltype_umap.pdf")) +
    base_theme +
    theme(legend.position = "right",
          legend.box = "vertical",
          aspect.ratio = 1)
  # Keep a square plotting panel and widen the canvas for the legend.
  save_plot(p2, paste0(og, "_umap_subtype"), 11, 7)

  facet_levels <- lin_levels[vapply(lin_levels, function(g)
    sum(df$lineage == g, na.rm = TRUE) >= 100, logical(1))]
  fd <- do.call(rbind, lapply(facet_levels, function(g) {
    d <- df[which(df$lineage == g), , drop = FALSE]
    d$panel <- g
    d
  }))
  fd$panel <- factor(fd$panel, levels = facet_levels)
  ctx <- df[df$subtype == "Non-immune / not annotated", c("UMAP_1", "UMAP_2")]
  p3 <- ggplot(fd, aes(UMAP_1, UMAP_2)) +
    geom_point(data = ctx, colour = "grey90", size = 0.12, stroke = 0) +
    geom_point(aes(colour = subtype_f), size = 0.25, stroke = 0) +
    facet_wrap(~panel, ncol = ceiling(sqrt(length(facet_levels)))) +
    scale_colour_manual(values = pal_s) +
    labs(title = paste0(og, " — subtypes within lineage")) +
    base_theme + theme(legend.position = "none",
                       strip.background = element_rect(fill = "grey95"),
                       strip.text = element_text(face = "bold", size = 9))
  nc <- ceiling(sqrt(length(facet_levels)))
  save_plot(p3, paste0(og, "_umap_subtype_facet"),
            3.2 * nc, 3.2 * ceiling(length(facet_levels) / nc) + 0.6)

  cnt <- df %>% filter(subtype != "Non-immune / not annotated") %>%
    count(lineage, subtype) %>% arrange(n)
  cnt$subtype <- factor(cnt$subtype, levels = cnt$subtype)
  p4 <- ggplot(cnt, aes(n, subtype, fill = lineage)) +
    geom_col(width = 0.75) +
    geom_text(aes(label = n), hjust = -0.08, size = 2.4) +
    scale_fill_manual(values = pal_l, name = "Lineage") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.15))) +
    labs(title = paste0(og, " — subtype cell counts"), x = "Cells", y = NULL) +
    theme_bw(base_size = 10) +
    theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_blank())
  save_plot(p4, paste0(og, "_umap_subtype_counts"), 7, max(3, 0.22 * nrow(cnt) + 1.2))

  con <- gzfile(file.path(OUT, paste0(og, "_umap_with_subtype.csv.gz")), "w")
  utils::write.csv(df[, c("UMAP_1", "UMAP_2", "subtype", "lineage")], con, row.names = FALSE)
  close(con)
  rm(df, fd, p0, p1, p2, p3, p4)
  gc(verbose = FALSE)
}
cat("\nComplete: ", OUT, "\n", sep = "")
