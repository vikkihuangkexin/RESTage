# ============================================================
#  lineage_markers.R - Reference marker panels for immune lineages
#
#  Purpose: the original GPTCelltype prompt sends only the top 10 markers and
#  requests a cell name. Without lineage-specific context, labels often stop at
#  broad categories such as NK cell or T cell. These reference panels help the
#  model distinguish subgroups within each lineage.
#
#  Sources: established immunology markers and panels commonly used by Azimuth / CellTypist.
# ============================================================

lineage_marker_reference <- list(

  `NK` = list(
    `CD56dim NK cell`        = c("FCGR3A", "GZMB", "FGFBP2", "PRF1", "KLRF1", "SPON2", "CX3CR1"),
    `CD56bright NK cell`     = c("NCAM1", "XCL1", "XCL2", "GZMK", "SELL", "IL7R", "GPR183", "CD62L"),
    `Tissue-resident NK cell`= c("ITGAE", "CXCR6", "CD69", "ZNF683", "RGS1", "ITGA1"),
    `Adaptive NK cell`       = c("KLRC2", "KLRC3", "FCER1G", "ZBTB16"),
    `Proliferating NK cell`  = c("MKI67", "TOP2A", "STMN1", "TYMS")
  ),

  `T` = list(
    `Naive CD4+ T cell`        = c("CCR7", "SELL", "TCF7", "LEF1", "IL7R"),
    `Memory CD4+ T cell`       = c("IL7R", "S100A4", "CD40LG", "CD44"),
    `CD4+ T cell`              = c("CD4", "IL7R", "CD3D", "CD3E"),
    `Treg`                     = c("FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF4"),
    `Tfh cell`                 = c("CXCR5", "BCL6", "PDCD1", "ICOS", "TOX"),
    `Th17 cell`                = c("RORC", "CCR6", "IL23R", "KLRB1", "IL17A"),
    `Naive CD8+ T cell`        = c("CCR7", "SELL", "TCF7", "LEF1"),
    `Effector memory CD8+ T cell` = c("GZMK", "CD44", "KLRG1", "CX3CR1"),
    `Cytotoxic CD8+ T cell`    = c("GZMB", "PRF1", "GNLY", "NKG7", "FGFBP2", "CX3CR1"),
    `Exhausted CD8+ T cell`    = c("PDCD1", "LAG3", "HAVCR2", "TOX", "TIGIT", "CTLA4"),
    `MAIT cell`                = c("SLC4A10", "ZBTB16", "TRAV1-2", "KLRB1", "NCR3"),
    `Gamma-delta T cell`       = c("TRDC", "TRGC1", "TRGC2", "TRDV1", "TRDV2", "TRGV9"),
    `Double-negative T cell`   = c("CD3D", "CD3E", "CD4-", "CD8A-"),
    `Proliferating T cell`     = c("MKI67", "TOP2A", "STMN1", "TYMS")
  ),

  `B` = list(
    `Naive B cell`              = c("MS4A1", "CD19", "IGHD", "TCL1A", "FCER2"),
    `Memory B cell`             = c("MS4A1", "CD27", "CD19", "IGHD-", "AIM2"),
    `Intermediate B cell`       = c("MS4A1", "CD19", "CD27", "IGHD"),
    `Germinal center B cell`    = c("BCL6", "AICDA", "MEF2B", "MME"),
    `Plasmablast`               = c("MKI67", "XBP1", "PRDM1", "IGKC", "JCHAIN"),
    `Plasma cell`               = c("XBP1", "PRDM1", "MZB1", "JCHAIN", "IGKC", "SDC1")
  ),

  `Monocyte` = list(
    `Classical monocyte`        = c("CD14", "LYZ", "S100A8", "S100A9", "VCAN", "CCR2"),
    `Non-classical monocyte`    = c("FCGR3A", "CDKN1C", "LST1", "MS4A7", "CX3CR1"),
    `Intermediate monocyte`     = c("CD14", "FCGR3A", "HLA-DRA")
  ),

  `Macrophage` = list(
    `M1 macrophage`             = c("NOS2", "IL1B", "TNF", "CXCL10", "CD80", "SOCS3"),
    `M2 macrophage`             = c("MRC1", "CD163", "MSR1", "F13A1", "CCL18", "MAF"),
    `Tumor-associated macrophage` = c("SPP1", "TREM2", "APOE", "C1QA", "C1QB", "GPNMB"),
    `Kupffer cell`              = c("MARCO", "CLEC4F", "TIMD4", "CD5L", "VSIG4"),
    `Alveolar macrophage`       = c("FABP4", "PPARG", "MARCO", "MCEMP1"),
    `Microglia`                 = c("P2RY12", "TMEM119", "CX3CR1", "SALL1")
  ),

  `DC` = list(
    `cDC1`                        = c("CLEC9A", "XCR1", "BATF3", "IRF8"),
    `cDC2`                        = c("CD1C", "CLEC10A", "FCER1A", "IRF4"),
    `Plasmacytoid dendritic cell` = c("LILRA4", "CLEC4C", "IRF7", "GZMB", "TCF4"),
    `Langerhans cell`             = c("CD207", "CD1A", "CD1C", "CCR6"),
    `Conventional dendritic cell` = c("CD1C", "FCER1A", "HLA-DRA", "FCGR2A")
  ),

  `Granulocyte` = list(
    `Neutrophil`  = c("FCGR3B", "CSF3R", "CXCR2", "S100A8", "S100A9", "ELANE"),
    `Eosinophil`  = c("CLC", "GATA2", "IL5RA", "SIGLEC8", "PRG2"),
    `Basophil`    = c("CPA3", "MS4A2", "FCER1A", "GATA2", "HDC"),
    `Mast cell`   = c("TPSAB1", "TPSB2", "CPA3", "KIT", "CMA1", "HDC")
  ),

  `MDSC` = list(
    `M-MDSC`               = c("CD14", "S100A8", "S100A9", "ARG1", "IL4R", "CD33"),
    `G-MDSC (PMN-MDSC)`    = c("FCGR3B", "CXCR2", "ARG1", "S100A8", "S100A9", "CD33")
  ),

  `Proliferating` = list(
    `Proliferating T cell`     = c("MKI67", "TOP2A", "STMN1", "TYMS", "CD3D"),
    `Proliferating NK cell`    = c("MKI67", "TOP2A", "STMN1", "NKG7", "GNLY"),
    `Proliferating myeloid cell` = c("MKI67", "TOP2A", "STMN1", "LYZ", "CD14")
  )
)

# ============================================================
#  Core lineage signatures used to check annotation consistency.
#
#  Unlike lineage_marker_reference above, this list contains only highly
#  specific lineage-identity genes. It checks whether GPT labels conflict with
#  the expression data.
#
#  Example: one cluster was labeled Epithelial cell from LAMC2 alone, although
#  EPCAM/KRT18/CDH1 were low and CD3D/TRAC were high. A single marker is not
#  sufficient evidence for a lineage call.
# ============================================================

lineage_core_signatures <- list(
  # Include gamma-delta T markers in the T signature. Using only alpha-beta T
  # markers such as TRAC/TRBC2 can lower gamma-delta T scores and shift these
  # cells toward NK, even when TRGC2/TRDC are present.
  T             = c("CD3D","CD3E","CD3G","CD2","CD247","LCK",
                    "TRAC","TRBC2","TRGC1","TRGC2","TRDC"),
  # Keep lineage-identity genes in the NK signature and exclude cytotoxic
  # effector genes. NKG7/GNLY/PRF1/KLRD1/KLRK1 can also be high in cytotoxic
  # CD8+ and gamma-delta T cells, which may shift them toward NK.
  NK            = c("KLRF1","NCR1","NCR3","KIR2DL1","KIR2DL3","KIR2DL4",
                    "KIR3DL1","KIR3DL3","KLRC3","KLRC4","FGFBP2","SPON2",
                    "SH2D1A","NCAM1"),
  B             = c("MS4A1","CD79A","CD79B","CD19","IGHM","CD22","BANK1","CD37"),
  # Use plasma-cell identity genes only; exclude immunoglobulins such as
  # IGKC/IGLC*/IGHG*, which are broadly detected across tissues.
  #
  # Retain IGJ, an older symbol for JCHAIN, because some matrices contain IGJ
  # only. Omitting it can lower scores for true plasma cells.
  #
  # IGKC/IGLC1/IGLC2/IGHG1-4 can be ambient transcripts in marrow and tissue.
  # Their widespread expression can inflate plasma-cell scores and misassign
  # NK or neutrophil cells to the B_Plasma block.
  Plasma        = c("MZB1","JCHAIN","IGJ","XBP1","SDC1","DERL3","TNFRSF17",
                    "SLAMF7","CD38","PRDM1","IRF4","SEC11C","SSR4","FKBP11",
                    "TXNDC5","POU2AF1"),
  # Avoid genes shared with neutrophils in the monocyte signature. S100A8,
  # S100A9, CSF3R, FCN1, VCAN, and LYZ can be higher in neutrophils and may
  # make a neutrophil cluster score as monocytes.
  Monocyte      = c("CD14","CD300E","CCR2","MS4A7","FCGR3A","CDKN1C",
                    "VCAN","FCN1","LYZ","CSF1R"),
  Macrophage    = c("CD68","CD163","MRC1","MSR1","C1QA","C1QB","MARCO","F13A1",
                    "C1QC","APOE","VSIG4","CD163L1","MERTK","TREM2"),
  # Use DC-specific genes only. Exclude HLA-DRA/HLA-DPA1/ITGAX (CD11c)/
  # CD209 (DC-SIGN): these are MHC-II or general myeloid markers shared with
  # monocytes and macrophages, and can inflate DC scores across myeloid cells.
  DC            = c("CD1C","CLEC9A","LAMP3","LILRA4","CLEC4C","FCER1A","CD1E",
                    "CLEC10A","THBD","CD207","BATF3","IRF8","FLT3"),
  # Add specific granule and maturation markers to the neutrophil signature.
  # GPT can often identify markers such as CAMP/TCN1/MMP8/CEACAM8/LTF, but a
  # sparse signature may otherwise be classified as monocyte.
  Neutrophil    = c("FCGR3B","CXCR2","ELANE","MPO","DEFA3","DEFA4","LCN2",
                    "S100A12","CEACAM8","TCN1","CAMP","MMP8","CD177","PADI4",
                    "LTF","CHIT1","PTX3","CRISP3","CR1","VNN2","PROK2","MGAM"),
  Mast          = c("TPSAB1","TPSB2","CPA3","KIT","MS4A2","CMA1","KITLG"),
  Megakaryocyte = c("PPBP","PF4","ITGA2B","GP9","GP1BA"),
  Erythroid     = c("HBB","HBA1","HBA2","ALAS2","HBE1","CA1"),
  # Exclude LAMC2/LAMA3 because imputation can elevate them in T-cell clusters;
  # they are unreliable epithelial markers in this setting.
  Epithelial    = c("EPCAM","KRT8","KRT18","KRT19","CDH1","KRT7","KRT5","KRT14",
                    "KRT13","SFN","CLDN4","KRT15"),
  Endothelial   = c("PECAM1","VWF","CDH5","KDR","EMCN","CD34","FLT1"),
  Fibroblast    = c("COL1A1","COL1A2","COL3A1","DCN","LUM","PDGFRA","PDGFRB",
                    "FBLN1","PI16","SFRP2","MFAP5","COL6A1","FBN1"),
  # ---- Non-immune lineages are also included in the consistency check. ----
  # A myeloid-labeled input cluster may contain hepatocytes. If
  # subset_to_lineage() does not recognize "Hepatocyte", the lineage is NA and
  # parent-lineage fallback can overwrite the correct label as Macrophage.
  Hepatocyte    = c("ALB","APOA1","APOA2","APOB","APOC3","TTR","TF","HP",
                    "ALDOB","HPX","APOH","FGA","FGB","FGG","SERPINA1",
                    "CYP2E1","CYP2C9","CYP3A4","CYP2D6","ADH4","ADH1B",
                    "AKR1C4","BHMT","HULC","SELENBP1","HPD","AGXT","CPB2",
                    "FABP1","TAT","G6PC","CPS1"),
  Cholangiocyte = c("KRT19","KRT7","SOX9","EPCAM","CFTR","ANXA4","MUC1",
                    "TFF3","SPP1","GALNT4"),
  Pericyte      = c("RGS5","PDGFRB","ACTA2","TAGLN","MGP","BGN","IGFBP7",
                    "MYL9","NOTCH3","KCNJ8","ABCC9","DES"),
  Smooth_muscle = c("ACTA2","TAGLN","MYH11","DES","CNN1","MYL9","TPM2","CALD1")
)

#' Map standard subgroup labels to their parent lineage.
subset_to_lineage <- function(label) {
  s <- tolower(as.character(label))
  out <- rep(NA_character_, length(s))
  # Apply rules from most to least specific. Later rules must not overwrite an
  # earlier match; otherwise a label such as "NSD2+ malignant plasma cell" could
  # be reduced to Epithelial and lose its plasma-cell subtype.
  set_if_na <- function(mask, val) {
    if (!any(mask, na.rm = TRUE)) return(invisible(NULL))
    idx <- mask & is.na(out)
    out[idx] <<- val
    invisible(NULL)
  }
  # Word boundaries prevent "t cell" from matching "mast cell" and "cd4" from
  # matching "cd40lg". Check Mast before T so it can be identified correctly.
  set_if_na(grepl("mast cell|\\bmast\\b", s), "Mast")
  set_if_na(grepl("\\bt[ -]?cell|\\btreg\\b|\\bth1\\b|\\bth2\\b|\\bth17\\b|\\btfh\\b|\\bmait\\b|gamma-delta|γδ|\\bcd4\\b|\\bcd8\\b|thymocyte|lymphocyte", s), "T")
  set_if_na(grepl("^nk|\\bnk[ -]?cell|\\bnkt\\b|\\bilc\\b", s) & !grepl("^nk/t", s), "NK")
  set_if_na(grepl("plasmablast|plasma cell", s), "Plasma")
  set_if_na(grepl("b cell|naive b|memory b|germinal|intermediate b", s), "B")
  set_if_na(grepl("macrophage|kupffer|microglia|osteoclast|m1 |m2 |tam", s), "Macrophage")
  set_if_na(grepl("monocyte|mono-?derived|mdsc|mono", s), "Monocyte")
  set_if_na(grepl("dendritic|dc1|dc2|pdc|den$|langerhans", s), "DC")
  set_if_na(grepl("neutrophil", s), "Neutrophil")
  set_if_na(grepl("mast cell", s), "Mast")
  set_if_na(grepl("megakaryocyte|platelet", s), "Megakaryocyte")
  set_if_na(grepl("erythro", s), "Erythroid")
  # Recognize non-immune lineages too; otherwise sanity_check may overwrite a
  # correct Hepatocyte label as Macrophage when it appears in a myeloid block.
  set_if_na(grepl("hepatocyte", s), "Hepatocyte")
  set_if_na(grepl("cholangiocyte|biliary", s), "Cholangiocyte")
  set_if_na(grepl("pericyte", s), "Pericyte")
  set_if_na(grepl("smooth muscle|myofibroblast|smc", s), "Smooth_muscle")
  set_if_na(grepl("endothelial", s), "Endothelial")
  set_if_na(grepl("fibroblast|stromal|matrix fb", s), "Fibroblast")
  # Fallback: use "malignant/epithelial" only when no specific lineage matched.
  set_if_na(grepl("epithelial|enterocyte|malignant", s), "Epithelial")
  out
}
lineage_aliases <- list(
  NK = c("nk", "natural killer", "nkt", "ilc"),
  T = c("t", "t cell", "cd4", "cd8", "treg", "th17", "tfh", "mait", "gdt",
        "gamma-delta", "lymphocyte", "t/nk"),
  B = c("b", "b cell", "plasma", "plasmablast", "b cells"),
  Monocyte = c("mono", "monocyte", "cd14", "cd16"),
  Macrophage = c("macro", "macrophage", "kupffer", "microglia", "m1", "m2", "tam"),
  DC = c("dc", "dendritic", "den", "cdc1", "cdc2", "pdc", "langerhans"),
  Granulocyte = c("neutrophil", "eosinophil", "basophil", "mast", "granulocyt"),
  MDSC = c("mdsc"),
  Proliferating = c("proliferat", "cycling", "dividing", "mki67")
)

#' Infer lineages from marker genes and coarse labels.
#' @return Character vector of matching lineages, or character(0) when none match.
infer_lineages <- function(genes = character(0), coarse_labels = character(0)) {
  txt <- tolower(paste(c(genes, coarse_labels), collapse = " "))
  hits <- character(0)
  for (ln in names(lineage_aliases)) {
    if (any(grepl(paste0("\\b", lineage_aliases[[ln]], "\\b"), txt))) hits <- c(hits, ln)
  }
  unique(hits)
}

#' Build lineage reference text using only relevant lineages to limit prompt length.
build_lineage_hint <- function(lineages) {
  if (length(lineages) == 0) return("")
  parts <- character(0)
  for (ln in lineages) {
    ref <- lineage_marker_reference[[ln]]
    if (is.null(ref)) next
    items <- vapply(names(ref), function(sn) {
      paste0(sn, " (", paste(ref[[sn]], collapse = ", "), ")")
    }, character(1))
    parts <- c(parts, paste0(ln, " subtypes: ", paste(items, collapse = "; ")))
  }
  if (length(parts) == 0) return("")
  paste0("Reference marker panels for the lineages present in this data: ",
         paste(parts, collapse = " || "), ". ")
}
