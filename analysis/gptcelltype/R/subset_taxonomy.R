# ============================================================
#  subset_taxonomy.R - Standard immune-subgroup names and label harmonization
#
#  Goal: map heterogeneous labels across organs and datasets (for example,
#        "T-cell 2", "Blood-derived monocyte", and "CD8 low T") to standard
#        subgroup names so annotation resolution is controlled and comparable.
#
#  Three resolution levels:
#    fine         - subgroup (M2 macrophage, Treg, exhausted CD8+ T, pDC, ...)
#    intermediate - within-lineage group (CD4+ T cell, monocyte, B cell, ...)
#    coarse       - broad label (T, NK, Mono, den, Immune, ...)
#    nonimmune    - non-immune
# ============================================================

# ---------- Standard subgroup labels (possible values of harmonized_subset) ----------
standard_subsets <- c(
  # T
  "Naive CD4+ T cell", "Memory CD4+ T cell", "Th1 cell", "Th2 cell", "Th17 cell",
  "Tfh cell", "Treg", "Naive CD8+ T cell", "Effector memory CD8+ T cell",
  "Cytotoxic CD8+ T cell", "Exhausted CD8+ T cell", "MAIT cell",
  "Gamma-delta T cell", "Proliferating T cell", "CD4+ T cell", "CD8+ T cell",
  "Double-negative T cell", "T cell (unspecified)",
  # NK / ILC
  "NK cell", "CD56bright NK cell", "CD56dim NK cell", "NKT cell", "ILC",
  # B / plasma
  "Naive B cell", "Memory B cell", "Germinal center B cell", "Plasmablast",
  "Plasma cell", "Pro-B cell", "Pre-B cell", "B cell (unspecified)",
  # Monocyte
  "Classical monocyte", "Non-classical monocyte", "Intermediate monocyte",
  "Monocyte (unspecified)",
  # Macrophage
  "M1 macrophage", "M2 macrophage", "Tumor-associated macrophage",
  "Kupffer cell", "Alveolar macrophage", "Microglia", "Osteoclast",
  "Macrophage (unspecified)",
  # DC
  "cDC1", "cDC2", "Conventional dendritic cell", "Plasmacytoid dendritic cell",
  "Langerhans cell", "Dendritic cell (unspecified)",
  # Granulocyte / MDSC
  "Neutrophil", "Eosinophil", "Basophil", "Mast cell",
  "M-MDSC", "G-MDSC (PMN-MDSC)", "MDSC (unspecified)",
  # Others
  "Megakaryocyte", "Erythrocyte", "Immune cell (unspecified)",
  "Monocyte-derived cell", "Proliferating myeloid cell",
  "Proliferating lymphocyte", "Proliferating cell (unspecified)",
  "NK/T cell (ambiguous)", "Exhausted T cell", "Exhausted CD4+ T cell",
  "Exhausted CD8+ T cell", "Effector memory CD4+ T cell",
  "Intermediate B cell", "HSPC", "Platelet",
  "DN thymocyte (early)", "DN thymocyte (P)", "DN thymocyte (Q)",
  "DP thymocyte (P)", "DP thymocyte (Q)", "CD8aa+ T cell",
  "Agonist-selected T cell", "ab T cell (thymic entry)",
  "CD4+ PD1+ T cell", "CD4+ CTL",
  "Naive T cell", "Developing thymocyte", "Interferon-responsive T cell",
  # non-immune
  "Epithelial cell", "Endothelial cell", "Fibroblast", "Mesangial cell",
  "Podocyte", "Smooth muscle cell", "Stromal cell", "Tumor cell",
  "Non-immune (other)"
)

# ---------- Harmonization rules (order matters: more specific rules come first) ----------
# Each entry: c(regex, standard name, resolution)
harmonize_rules <- list(
  # ===== Non-immune (check first to avoid false matches such as "t" in "epithelial") =====
  c("podocyte",                                   "Podocyte",                 "nonimmune"),
  c("mesangi",                                    "Mesangial cell",           "nonimmune"),
  c("epithel|urothelial|hepatocyte|tubul|podocyt", "Epithelial cell",          "nonimmune"),
  c("endothel|vascular|pecam",                    "Endothelial cell",         "nonimmune"),
  c("fibroblast|mesenchym|stromal|stellate|myofibro", "Fibroblast",           "nonimmune"),
  c("smooth muscle|pericyte|myocyte|cardiomyo",   "Smooth muscle cell",       "nonimmune"),
  # The `malignant|neoplast` Tumor cell rule must remain a final fallback.
  # Earlier placement would override specific lineages, mapping labels such as
  # "CCL3+ malignant plasma cell" to the generic "Tumor cell" and losing the
  # plasma-cell lineage (multiple myeloma is itself a plasma-cell malignancy).
  c("erythrocyt|red blood|erythroblast|reticulocyt|\\beryth\\b|\\berythro", "Erythrocyte", "nonimmune"),
  c("keratinocyt|melanocyt|neuron|astrocyt|oligodend", "Non-immune (other)",   "nonimmune"),

  # ===== Proliferating/cycling (must precede lineage rules) =====
  c("cycling.*(phagocyt|mono|macro)|proliferat.*(myeloid|mono|macro)|cycling mononuclear", "Proliferating myeloid cell", "fine"),
  c("cycling.*(nk|t[ -]?cell|lympho)|proliferat.*(t cell|nk|lympho)", "Proliferating lymphocyte", "fine"),
  c("proliferat|cycling|dividing",                  "Proliferating cell (unspecified)", "fine"),

  # ===== MDSC (must precede monocyte/neutrophil rules) =====
  c("m[- ]?mdsc|monocytic[ _-]?mdsc|mdsc.*mono",  "M-MDSC",                   "fine"),
  c("g[- ]?mdsc|pmn[- ]?mdsc|granulocytic[ _-]?mdsc", "G-MDSC (PMN-MDSC)",    "fine"),
  c("mdsc",                                       "MDSC (unspecified)",       "fine"),

  # ===== Macrophages =====
  c("m2[ _-]?(like|type|macro|polar)|alternatively activated|cd206\\+|cd163\\+", "M2 macrophage", "fine"),
  c("m1[ _-]?(like|type|macro|polar)|classically activated|inos\\+",  "M1 macrophage",  "fine"),
  c("tam\\b|tumou?r[- ]associated macro",          "Tumor-associated macrophage", "fine"),
  c("kupffer",                                    "Kupffer cell",             "fine"),
  c("alveolar macro|am\\b",                       "Alveolar macrophage",      "fine"),
  c("microglia",                                  "Microglia",                "fine"),
  c("osteoclast",                                 "Osteoclast",               "fine"),
  c("macro|marco",                               "Macrophage (unspecified)",  "intermediate"),

  # ===== Dendritic cells =====
  c("mdc[ _-]?type[ _-]?1|cdc1|clec9a|bdca[- ]?3|xcr1",   "cDC1",          "fine"),
  c("mdc[ _-]?type[ _-]?2|cdc2|bdca[- ]?1|cd1c",          "cDC2",          "fine"),
  c("lang(erhans)?",                              "Langerhans cell",          "fine"),
  c("plasmacytoid|pdc\\b|p-?dc\\b|cd303|cd123",   "Plasmacytoid dendritic cell", "fine"),
  c("conventional dc|classical dendritic|myeloid dc|mdc|c-?dc", "Conventional dendritic cell", "fine"),
  c("dendritic|\\bdcs?\\b|den\\b",                "Dendritic cell (unspecified)", "coarse"),

  # ===== Monocytes (order: non-classical, intermediate, classical) =====
  c("non[- ]?classical mono|cd16\\+.*mono|fcgr3a|cd16[ _-]?mono", "Non-classical monocyte", "fine"),
  c("intermediate mono|cd14\\+cd16\\+",           "Intermediate monocyte",    "fine"),
  c("classical mono|cd14\\+\\+?cd16-",            "Classical monocyte",       "fine"),
  c("blood[- ]derived mono",                       "Classical monocyte",       "fine"),
  c("cd14[ _-]?mono",                             "Classical monocyte",       "fine"),
  c("monocyte[- ]derived|mono[- ]?derived",        "Monocyte-derived cell",    "fine"),
  c("cd14\\+.*mono",                              "Classical monocyte",       "fine"),
  c("mono",                                       "Monocyte (unspecified)",   "coarse"),

  # ===== Granulocytes / mast cells =====
  c("neutrophil|granulocyt|pmn\\b",               "Neutrophil",               "fine"),
  c("eosinophil",                                 "Eosinophil",               "fine"),
  c("basophil",                                   "Basophil",                 "fine"),
  c("mast",                                       "Mast cell",                "fine"),

  # ===== NK / NKT / ILC (must precede T rules) =====
  c("natural killer cell natural killer t|nk t ambiguous|nk nkt", "NK/T cell (ambiguous)", "fine"),
  c("\\bnkt\\b",                                  "NKT cell",                 "fine"),
  c("cd56bright|nk bright",                       "CD56bright NK cell",       "fine"),
  c("cd56dim|nk dim|cytotoxic nk",                "CD56dim NK cell",          "fine"),
  c("\\bnk\\b|natural killer",                    "NK cell",                  "intermediate"),
  c("\\bilc",                                     "ILC",                      "fine"),

  # ===== Thymocyte developmental subgroups (must precede general T rules) =====
  c("^dn[ _\\(]?early|dn[ _\\(]?early\\)",          "DN thymocyte (early)",     "fine"),
  c("^dn[ _\\(]?p\\)?$|dn\\(p\\)",                  "DN thymocyte (P)",         "fine"),
  c("^dn[ _\\(]?q\\)?$|dn\\(q\\)",                  "DN thymocyte (Q)",         "fine"),
  c("^dp[ _\\(]?p\\)?$|dp\\(p\\)",                  "DP thymocyte (P)",         "fine"),
  c("^dp[ _\\(]?q\\)?$|dp\\(q\\)",                  "DP thymocyte (Q)",         "fine"),
  c("cd8[ _\\-]?αα|cd8aa|cd8[ _\\-]?alphaalpha",    "CD8aa+ T cell",            "fine"),
  c("t[ _\\(]?agonist|agonist[ _\\)]*t",            "Agonist-selected T cell",  "fine"),
  c("αβt[ _\\(]?entry|abt[ _\\(]?entry",            "ab T cell (thymic entry)", "fine"),
  c("treg[ _\\(]?diff",                             "Treg",                     "fine"),
  c("cd4\\+?[ _\\-]?pd1|cd4[ _\\-]?pd-?1",          "CD4+ PD1+ T cell",         "fine"),
  c("cd4\\+?[ _\\-]?ctl|cd4[ _\\-]?ctl",            "CD4+ CTL",                 "fine"),
  c("developing thymocyt|thymocyt",                 "Developing thymocyte",     "fine"),
  c("interferon[ _-]?respons|isg[ _-]?high|ifn[ _-]?stimulated", "Interferon-responsive T cell", "fine"),
  c("^naive t cell$|^naive t$",                     "Naive T cell",             "fine"),

  # ===== T cells (most specific rules first) =====
  c("treg|regulatory t|t reg\\b|foxp3|cd4[ _-]?reg|\\breg\\b", "Treg",             "fine"),
  c("tfr\\b|follicular regulatory",               "Treg",                     "fine"),
  c("t follicular helper|\\btfh\\b|\\btph\\b|germinal center t|cd4[ _-]?fh|cd4[ _-]?tph", "Tfh cell", "fine"),
  c("th1\\b|t helper 1",                          "Th1 cell",                 "fine"),
  c("th2\\b|t helper 2",                          "Th2 cell",                 "fine"),
  c("th17\\b|t helper 17",                        "Th17 cell",                "fine"),
  c("exhaust",                                    "T cell (unspecified)",     "intermediate"),  # Refined by lineage below.
  c("mixed|\\+/\\+|doublet",                       "T cell (unspecified)",     "intermediate"),
  c("activated.*cd8|cd8.*activated|cd8\\+.*activ", "Cytotoxic CD8+ T cell",    "fine"),
  c("activated.*cd4|cd4.*activated",              "Memory CD4+ T cell",       "fine"),
  c("cytotoxic.*cd8|cd8.*cytotoxic|effector.*cd8|cd8.*(ctl|effector|cyto)", "Cytotoxic CD8+ T cell", "fine"),
  c("cd8.*t ?em\\b|t ?em\\b.*cd8|cd8[ _-]?tem",   "Effector memory CD8+ T cell", "fine"),
  c("cd4.*t ?em\\b|t ?em\\b.*cd4|cd4[ _-]?tem",   "Effector memory CD4+ T cell", "fine"),
  c("effector memory|t ?em\\b|temra",             "Effector memory CD8+ T cell", "fine"),
  c("cd4.*t ?cm\\b|t ?cm\\b.*cd4|cd4[ _-]?tcm|central memory cd4", "Memory CD4+ T cell", "fine"),
  c("central memory|t ?cm\\b|memory cd8",         "Memory CD4+ T cell",       "fine"),
  c("cd8.*naive|naive.*cd8",                      "Naive CD8+ T cell",        "fine"),
  c("cd4.*naive|naive.*cd4|naive t",              "Naive CD4+ T cell",        "fine"),
  c("memory cd4|cd4.*memory|memory t",            "Memory CD4+ T cell",       "fine"),
  c("\\bmait\\b",                                 "MAIT cell",                "fine"),
  c("gammadelta|gamma[- ]?delta|γδ|gd t\\b|\\bgdt\\b|trdc|trgc|cd8[ _-]?gd|\\bgd\\b", "Gamma-delta T cell",  "fine"),
  c("proliferat|cycling|dividing",                "Proliferating cell (unspecified)", "fine"),
  c("double negative|dn t\\b|\\bdnt\\b",          "Double-negative T cell",   "fine"),
  c("nkt",                                        "NKT cell",                 "fine"),
  c("cd8",                                        "CD8+ T cell",              "intermediate"),
  c("cd4|t helper|\\bth\\b|t-cell 2|t cell 2",    "CD4+ T cell",              "intermediate"),
  c("\\bt/nk\\b",                                 "T cell (unspecified)",     "coarse"),
  c("\\bt\\b|\\bt[- ]?cell|\\btc\\b|\\bctl\\b|lymphocyte", "T cell (unspecified)", "coarse"),

  # ===== NK / ILC =====
  c("natural killer cell natural killer t|nk t ambiguous|nk nkt|natural killer t cell natural killer\\b", "NK/T cell (ambiguous)", "fine"),
  c("cd56bright|nk.*bright",                      "CD56bright NK cell",       "fine"),
  c("cd56dim|nk.*dim|cytotoxic nk",               "CD56dim NK cell",          "fine"),
  c("\\bnk\\b|natural killer",                    "NK cell",                  "intermediate"),
  c("\\bilc",                                     "ILC",                      "fine"),

  # ===== B cells / plasma cells =====
  c("plasmablast",                                "Plasmablast",              "fine"),
  c("plasma cell|plasma\\b|plasmacyte",           "Plasma cell",              "fine"),
  c("germinal center b|gcb\\b",                   "Germinal center B cell",   "fine"),
  c("memory b|b memory",                          "Memory B cell",            "fine"),
  c("naive b|b naive",                            "Naive B cell",             "fine"),
  c("b intermediate",                             "Intermediate B cell",      "fine"),
  c("pro[- ]?b",                                  "Pro-B cell",               "fine"),
  c("pre[- ]?b",                                  "Pre-B cell",               "fine"),
  c("\\bb\\b|\\bb[- ]?cell|b lymphocyt",          "B cell (unspecified)",     "coarse"),

  # ===== Other labels =====
  c("megakaryocyt",                               "Megakaryocyte",            "fine"),
  c("platelet",                                   "Platelet",                 "fine"),
  c("hspc|hematopoietic stem|progenitor cell",     "HSPC",                     "fine"),
  c("immature red|erythroid",                     "Erythrocyte",              "nonimmune"),
  c("glomerul|nephron|interstiti|vasa recta",     "Non-immune (other)",       "nonimmune"),
  c("immune",                                     "Immune cell (unspecified)", "coarse"),
  c("undetermined|unknown|unassigned|other",      "Immune cell (unspecified)", "coarse"),
  # ===== Fallback for malignant tumor cells =====
  # Check last, after all specific lineages: "malignant plasma cell" remains a
  # plasma cell, while generic "malignant cell" / "Cancer cell" / "Tumor cell"
  # labels map to Tumor cell.
  c("tumou?r cell|cancer cell|malignant|neoplast", "Tumor cell",              "nonimmune")
)

#' Map one raw label to (harmonized_subset, resolution).
#' @return list(subset=, resolution=, matched=logical)
harmonize_one <- function(label) {
  raw <- as.character(label)
  s <- tolower(trimws(raw))
  # Normalize underscores and repeated punctuation to spaces, supporting forms
  # such as T_CD4_fh and CD8+/CD4+.
  s <- gsub("[_/\\|]+", " ", s)
  s <- gsub("\\s+", " ", trimws(s))
  if (is.na(raw) || !nzchar(s) || s %in% c("na", "0", "none", "nan")) {
    return(list(subset = NA_character_, resolution = "missing", matched = FALSE))
  }
  for (r in harmonize_rules) {
    if (grepl(r[1], s, perl = TRUE)) {
      sub <- r[2]; res <- r[3]
      # Refine proliferating labels by lineage.
      if (grepl("^proliferating cell ", tolower(sub))) {
        if (grepl("nk", s)) sub <- "Proliferating lymphocyte"
        else if (grepl("mono|macro|mye|dc\\b", s)) sub <- "Proliferating myeloid cell"
        else if (grepl("t cell|cd4|cd8|\\bt\\b|lympho|div", s)) sub <- "Proliferating T cell"
      }
      # Preserve CD4/CD8 information for exhausted T-cell labels.
      if (grepl("^t cell \\(unspecified\\)$", tolower(sub)) && grepl("exhaust", s)) {
        sub <- if (grepl("cd4", s)) "Exhausted CD4+ T cell" else
               if (grepl("cd8", s)) "Exhausted CD8+ T cell" else
               "Exhausted T cell"
        res <- "fine"
      }
      # Handle mixed/double-positive labels.
      if (grepl("^t cell \\(unspecified\\)$", tolower(sub)) &&
          grepl("mixed|\\+/\\+|doublet", s)) {
        sub <- "T cell (unspecified)"; res <- "intermediate"
      }
      # Distinguish CD4 and CD8 memory labels.
      if (sub == "Memory CD4+ T cell" && grepl("cd8", s)) sub <- "Effector memory CD8+ T cell"
      return(list(subset = sub, resolution = res, matched = TRUE))
    }
  }
  list(subset = "Immune cell (unspecified)", resolution = "coarse", matched = FALSE)
}

#' Vectorized harmonization returning data.frame(raw, harmonized_subset, resolution, matched).
harmonize_labels <- function(x) {
  x <- as.character(x)
  ux <- unique(x[!is.na(x) & nzchar(x)])
  m <- lapply(ux, harmonize_one)
  df <- data.frame(
    raw = ux,
    harmonized_subset = vapply(m, function(z) z$subset, character(1)),
    resolution = vapply(m, function(z) z$resolution, character(1)),
    matched = vapply(m, function(z) z$matched, logical(1)),
    stringsAsFactors = FALSE
  )
  out <- df[match(x, df$raw), , drop = FALSE]
  out$raw <- x
  out
}

# Return whether each target subgroup is immune.
is_immune_subset <- function(s) {
  !s %in% c("Epithelial cell", "Endothelial cell", "Fibroblast", "Mesangial cell",
            "Podocyte", "Smooth muscle cell", "Stromal cell", "Tumor cell",
            "Non-immune (other)", "Erythrocyte")
}

# Fine myeloid subgroups (used to detect whether myeloid labels such as M2/MDSC need refinement).
myeloid_fine_subsets <- c("M1 macrophage", "M2 macrophage",
                          "Tumor-associated macrophage", "Kupffer cell",
                          "Alveolar macrophage", "Microglia", "Osteoclast",
                          "Classical monocyte", "Non-classical monocyte",
                          "Intermediate monocyte", "Monocyte-derived cell",
                          "cDC1", "cDC2", "Conventional dendritic cell",
                          "Plasmacytoid dendritic cell", "Langerhans cell",
                          "Neutrophil", "Eosinophil", "Basophil", "Mast cell",
                          "M-MDSC", "G-MDSC (PMN-MDSC)", "MDSC (unspecified)",
                          "Proliferating myeloid cell")

# Common unmapped aliases for manual review.
label_alias_notes <- c(
  "t-cell 2"                = "Source unclear; review manually (possibly CD4+ memory T).",
  "blood-derived monocyte"  = "→ Classical monocyte",
  "cells"                   = "Placeholder label; review manually.",
  "t/nk"                    = "Broad label; needs refinement.",
  "immune"                  = "Broad label (immune/non-immune only).",
  "other"                   = "Placeholder label."
)
