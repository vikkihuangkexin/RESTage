#!/usr/bin/env python3
"""
plot_shap_dot_bar — Fig 4G SHAP compliance / resilience panels (dot + bar)
=========================================================================
Draws the two panel types in Figure 4G: a beeswarm (`<side>_shap_dot`) and a
mean-SHAP bar chart (`<side>_shap_bar`), where `side` is `compliance`,
`resilience`, or `ALL` (both pooled).

Inputs
------
Located from one metadata CSV per dataset. The header is what marks a file as a
dataset, so unrelated CSVs in the directory are ignored.

    <metadata-dir>/<dataset>.csv                    needs a `data_path` column

    <data_path>/shap/result/<model>/<cell>/shap_interaction_FULL.csv   SHAP values
    <data_path>/shap/result/<model>/<cell>/shap_input_merge.csv        feature values

Two interaction tables per dataset select which edges are plotted:

    column_name, gene, corr        one row per candidate edge

Defaults are `<metadata-dir>/plot/high_set/inter/<dataset>.csv` and the matching
`low_set` path. A different location is expressed with `--high-set` / `--low-set`,
which accept a directory or a single file path.

`high_set` rows with corr < 0 become compliance, `low_set` rows with corr > 0
become resilience. The split is asymmetric on purpose: the sign filter is applied
to different tables, not to different signs of one table.

`shap_interaction_FULL.csv` and `shap_input_merge.csv` are separate artefacts.
Their rows are paired by position, so both must come from the same run; a
row-count mismatch is refused rather than silently producing unpaired colours.

Outputs
-------
    <out-dir>/{compliance,resilience,ALL}_shap_dot.svg
    <out-dir>/{compliance,resilience,ALL}_shap_bar.svg

Usage
-----
    python plot_shap_dot_bar.py \
        --data-info-dir <metadata-dir> \
        --out-dir <output-dir> \
        --save-matrices <matrix-dir>

    # reuse matrices from a previous run and redraw a single panel
    python plot_shap_dot_bar.py --matrix-dir <matrix-dir> --out-dir <panel-dir> \
        --sides compliance --what dot

Requires: pandas, numpy, scikit-learn, shap, matplotlib. `shap` is only needed
for dot panels and scikit-learn only when building matrices from metadata, so a
bar-only redraw of saved matrices needs neither.

Source: analysis workspace `shap_figure4.py` (data assembly + dot/bar plotting),
with paths turned into arguments.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
GENELIST_C = ["ILK", "TNFAIP3", "LGALS1", "TANK", "STAT3", "GAPDH", "JAK3", "IL23A", "JAK1"]
GENELIST_R = ["CCR7", "IL6ST", "IL18R1", "LCK", "TMED2", "YES1", "ITGA4"]
CORR_THRESHOLD = 0.1          # a column must clear |corr| >= thr in EVERY dataset
COLOR_POS = "#d62728"
COLOR_NEG = "#1f77b4"


# --------------------------------------------------------------------------- #
# naming
# --------------------------------------------------------------------------- #
def to_interaction_name(column_name):
    """
    Normalise a `column_name` entry to `Interaction_<cytokine>_<gene>`.

    The set tables use two different dialects for the same field, e.g. a full
    `Interaction_<cy>_<gene>` form and a legacy `cytosig_<cy>_x_gene_<gene>`
    form (both occur in the reference dataset). Taking
    split("_")[1] and split("_")[-1] is what normalises both, which is why this
    expression is kept as-is. Do not replace it with a regex without re-checking
    one table of each dialect.
    """
    parts = str(column_name).split("_")
    return f"Interaction_{parts[1]}_{parts[-1]}" if len(parts) >= 2 else None


def label(organ, interaction):
    """`<organ>` + `Interaction_<cy>_<gene>` -> `<organ> Interaction_<cy>_<gene>`."""
    return f"{str(organ).split('_')[0]} {interaction}"


# --------------------------------------------------------------------------- #
# matrix assembly
# --------------------------------------------------------------------------- #
def discover_organs(data_info_dir, required_columns=("data_path",)):
    """
    Sorted organ keys from the metadata directory.

    An organ key is the basename of a CSV whose header carries every column in
    `required_columns`, so unrelated CSVs sitting in the same directory are not
    mistaken for datasets.
    """
    if not os.path.isdir(data_info_dir):
        raise FileNotFoundError(data_info_dir)
    keys = []
    for f in sorted(os.listdir(data_info_dir)):
        if not f.lower().endswith(".csv"):
            continue
        header = pd.read_csv(os.path.join(data_info_dir, f), nrows=1).columns
        if all(c in header for c in required_columns):
            keys.append(os.path.splitext(f)[0])
    if not keys:
        print(f"[build] WARNING: no metadata CSV in {data_info_dir} has "
              f"columns {list(required_columns)}")
    return keys


def _read(path):
    df = pd.read_csv(path)
    return df.loc[:, ~df.columns.duplicated()]


def resolve_set_path(spec, organ, default_dir):
    """
    Locate one interaction table for `organ`.

    `spec` may be:
      * None        -> `<default_dir>/<dataset>.csv`
      * a directory -> `<spec>/<dataset>.csv`
      * a file path -> used as-is, for a single-dataset run

    The default layout is `<metadata-dir>/plot/{high,low}_set/inter/<dataset>.csv`.
    """
    if spec is None:
        return os.path.join(default_dir, f"{organ}.csv")
    if os.path.isdir(spec):
        return os.path.join(spec, f"{organ}.csv")
    return spec


def build_matrices(organs, data_info_dir, model="LR", cell="T",
                   high_set=None, low_set=None, verbose=True):
    """
    Walk every dataset and stack the four tables the panels need, one column per
    (dataset, interaction) pair, prefixed with the dataset name minus its suffix.

    `high_set` / `low_set` locate the interaction tables; see `resolve_set_path`
    for the accepted forms. Defaults match `<metadata-dir>/plot/`.

    Returns dict: shap, input, corr (per side) plus the skipped-dataset log.
    MaxAbsScaler is fitted separately on each side, never pooled.
    """
    from sklearn.preprocessing import MaxAbsScaler

    default_dir = os.path.join(data_info_dir, "plot", "high_set", "inter")
    default_low = os.path.join(data_info_dir, "plot", "low_set", "inter")
    cell_A = "Mono" if cell.lower().startswith(("mono", "macro")) else cell
    cell_A = cell_A.replace("/", "-")

    acc = {k: [] for k in ("com_shap", "res_shap", "com_in", "res_in",
                           "com_corr", "res_corr")}
    skipped = []

    for organ in organs:
        info_path = os.path.join(data_info_dir, f"{organ}.csv")
        if not os.path.exists(info_path):
            skipped.append((organ, "no data_info"))
            continue
        data_path = pd.read_csv(info_path)["data_path"].dropna().iloc[0]
        shap_dir = os.path.join(data_path, "shap", "result", model, cell_A)
        shap_file = os.path.join(shap_dir, "shap_interaction_FULL.csv")
        if not os.path.exists(shap_file):
            skipped.append((organ, "no shap_interaction_FULL.csv"))
            continue
        # the merge table sits next to the SHAP result, not under shap/input/
        input_file = os.path.join(shap_dir, "shap_input_merge.csv")
        if not os.path.exists(input_file):
            skipped.append((organ, "no shap_input_merge.csv"))
            continue

        high_file = resolve_set_path(high_set, organ, default_dir)
        low_file = resolve_set_path(low_set, organ, default_low)
        if not (os.path.exists(high_file) and os.path.exists(low_file)):
            skipped.append((organ, f"no interaction table at {high_file}"))
            continue

        shap_df, in_df = _read(shap_file), _read(input_file)
        # The two files are separate artefacts. If they come from different runs
        # their rows are not in the same order, and every per-cell pairing
        # silently becomes meaningless: colours shift and no error is raised.
        if len(shap_df) != len(in_df):
            skipped.append((organ, f"row count differs: shap {len(shap_df)} vs "
                                   f"input {len(in_df)}"))
            continue

        high, low = _read(high_file), _read(low_file)
        for t in (high, low):
            t["interaction"] = t["column_name"].map(to_interaction_name)
        high = high.dropna(subset=["interaction"])
        low = low.dropna(subset=["interaction"])
        # sign convention of the source figure
        high = high[high["corr"] < 0]     # -> compliance
        low = low[low["corr"] > 0]        # -> resilience

        def grab(df, table, side):
            cols = [c for c in table["interaction"] if c in df.columns]
            if not cols:
                return None
            out = df[cols].copy()
            out.columns = [label(organ, c) for c in cols]
            return out

        com_shap, res_shap = grab(shap_df, high, "com"), grab(shap_df, low, "res")
        com_in, res_in = grab(in_df, high, "com"), grab(in_df, low, "res")
        if any(x is None for x in (com_shap, res_shap, com_in, res_in)):
            skipped.append((organ, "interaction columns absent from SHAP/input file"))
            continue

        acc["com_shap"].append(com_shap)
        acc["res_shap"].append(res_shap)
        acc["com_in"].append(com_in)
        acc["res_in"].append(res_in)
        acc["com_corr"].append(pd.DataFrame(
            {label(organ, r.interaction): [r.corr] for r in high.itertuples()}))
        acc["res_corr"].append(pd.DataFrame(
            {label(organ, r.interaction): [r.corr] for r in low.itertuples()}))

    if not acc["com_shap"]:
        lines = "\n".join(f"  {o}: {why}" for o, why in skipped)
        raise RuntimeError(
            f"no dataset produced a matrix.\n{lines}\n"
            "Check --cell-type (the lineage directory name), --high-set / "
            "--low-set, and that each dataset has both SHAP files.")

    cat = lambda k: pd.concat(acc[k], axis=1)
    out = {
        "input_compliance": cat("com_in"),
        "input_resilience": cat("res_in"),
        "corr_compliance": cat("com_corr"),
        "corr_resilience": cat("res_corr"),
    }
    for side, key in (("compliance", "com_shap"), ("resilience", "res_shap")):
        raw = cat(key)
        out[side] = pd.DataFrame(MaxAbsScaler().fit_transform(raw),
                                 columns=raw.columns, index=raw.index)
    out["skipped"] = skipped

    if verbose:
        print(f"[build] organs used {len(acc['com_shap'])}/{len(organs)}")
        for o, why in skipped:
            print(f"[build]   skip {o}: {why}")
        print(f"[build] compliance {out['compliance'].shape}, "
              f"resilience {out['resilience'].shape}")
    return out


# --------------------------------------------------------------------------- #
# filtering
# --------------------------------------------------------------------------- #
def filter_and_rebuild(m, genelist_r=None, genelist_c=None, thr=CORR_THRESHOLD):
    """
    Legacy two-stage filter, stages intersected:

      1. keep columns whose gene appears in the gene list (substring match)
      2. keep columns whose min |corr| across organs >= thr
      3. intersect the survivors of (1) and (2)

    A gene listed in GENELIST_C can still be absent from the figure: it must
    clear the |corr| bar in every organ that contributes it.
    """
    genelist_r = GENELIST_R if genelist_r is None else genelist_r
    genelist_c = GENELIST_C if genelist_c is None else genelist_c

    def by_gene(df, genes):
        return df[[c for c in df.columns if any(g in c for g in genes)]]

    def by_corr(df):
        return df.loc[:, df.abs().min(axis=0) >= thr]

    r_shap, c_shap = by_gene(m["resilience"], genelist_r), by_gene(m["compliance"], genelist_c)
    r_corr, c_corr = by_corr(m["corr_resilience"]), by_corr(m["corr_compliance"])
    r_in, c_in = by_gene(m["input_resilience"], genelist_r), by_gene(m["input_compliance"], genelist_c)

    r_cols = sorted(set(r_shap) & set(r_corr) & set(r_in))
    c_cols = sorted(set(c_shap) & set(c_corr) & set(c_in))
    print(f"[filter] resilience {r_shap.shape[1]} gene -> {r_corr.shape[1]} "
          f"|corr|>={thr} -> {len(r_cols)} kept")
    print(f"[filter] compliance {c_shap.shape[1]} gene -> {c_corr.shape[1]} "
          f"|corr|>={thr} -> {len(c_cols)} kept")

    return {
        "resilience": r_shap[r_cols], "corr_resilience": r_corr[r_cols],
        "input_resilience": r_in[r_cols],
        "compliance": c_shap[c_cols], "corr_compliance": c_corr[c_cols],
        "input_compliance": c_in[c_cols],
    }


# --------------------------------------------------------------------------- #
# panels
# --------------------------------------------------------------------------- #
def _top_cols(df, max_display):
    if df.shape[1] <= max_display:
        return list(df.columns)
    return list(df.abs().mean(axis=0).sort_values(ascending=False)
                .index[:max_display])


def dot_plot(df, features, path, title=None, max_display=20, cmap="coolwarm",
             dpi=300):
    """
    Beeswarm. `features` supplies the colour scale and must be the matching
    input_* matrix: without it every point is grey and the colourbar is
    meaningless.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # shap is only needed for the dot panel; bar-only runs must not require it
    try:
        import shap
    except ImportError as exc:
        raise SystemExit(
            "the dot panel needs the 'shap' package; install it with "
            "`pip install shap`, or draw bars only with --what bar"
        ) from exc

    cols = _top_cols(df, max_display)
    if not cols:
        print(f"[plot] {os.path.basename(path)}: empty, skipped")
        return
    feats = features[cols].values if features is not None and \
        all(c in features.columns for c in cols) else None

    fig = plt.figure(figsize=(7, max(3, 0.42 * len(cols) + 1.5)))
    shap.summary_plot(df[cols].values, features=feats,
                      feature_names=[str(c) for c in cols],
                      max_display=max_display, show=False, cmap=cmap,
                      plot_type="dot")
    ax = plt.gca()
    ax.set_xlabel("SHAP value (impact on model output)")
    if title:
        ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {os.path.basename(path)}  ({df.shape[0]}x{len(cols)})")


def bar_plot(df, path, title=None, max_display=20, dpi=300):
    """Mean SHAP per interaction, positive red / negative blue."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean = df.mean(axis=0)
    mean = mean.reindex(mean.abs().sort_values(ascending=False).index)
    mean = mean.iloc[:max_display].iloc[::-1]
    if mean.empty:
        print(f"[plot] {os.path.basename(path)}: empty, skipped")
        return

    fig, ax = plt.subplots(figsize=(6, max(2.5, 0.36 * len(mean) + 1.5)))
    ax.barh(mean.index, mean.values,
            color=[COLOR_POS if v >= 0 else COLOR_NEG for v in mean.values])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("mean SHAP value")
    if title:
        ax.set_title(title)
    # MaxAbsScaler output is often < 0.01, where "{:.2f}" prints "-0.00"
    fmt = "{:.2f}" if np.abs(mean.values).max() >= 0.01 else "{:.3f}"
    for y, v in enumerate(mean.values):
        ax.text(v, y, " " + fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=7)
    plt.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {os.path.basename(path)}  ({df.shape[0]}x{len(mean)})")


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def save_matrices(m, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for k in ("compliance", "resilience", "input_compliance", "input_resilience",
              "corr_compliance", "corr_resilience"):
        if k in m:
            m[k].to_csv(os.path.join(out_dir, f"matrix_{k}.csv"))
    print(f"[save] matrices -> {out_dir}")


def load_matrices(matrix_dir):
    out = {}
    for k in ("compliance", "resilience", "input_compliance", "input_resilience",
              "corr_compliance", "corr_resilience"):
        p = os.path.join(matrix_dir, f"matrix_{k}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p, index_col=0)
            out[k] = df.loc[:, ~df.columns.duplicated()]
    if not out:
        raise FileNotFoundError(f"no matrix_*.csv in {matrix_dir}")
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("input")
    src.add_argument("--data-info-dir",
                     help="directory with one <organ>.csv per dataset")
    src.add_argument("--matrix-dir",
                     help="reuse matrix_*.csv from an earlier run instead of "
                          "rebuilding (skips --data-info-dir)")
    src.add_argument("--high-set", default=None,
                     help="compliance interaction table. A directory "
                          "(<dir>/<dataset>.csv) or a file path. Default: "
                          "<data-info-dir>/plot/high_set/inter/<dataset>.csv")
    src.add_argument("--low-set", default=None,
                     help="resilience interaction table, same forms. Default: "
                          "<data-info-dir>/plot/low_set/inter/<dataset>.csv")
    src.add_argument("--model", default="LR", choices=["LR", "SVR", "RF", "MLP"])
    src.add_argument("--cell-type", default="T",
                     help="lineage directory under shap/result/<model>/. Not "
                          "restricted to T: the upstream pipeline was run for T, "
                          "Mono, NK and den, and the per-dataset lineage set "
                          "matches that dataset's data_information.csv columns")
    src.add_argument("--organs", nargs="*", default=None)
    src.add_argument("--threshold", type=float, default=CORR_THRESHOLD,
                     help="a column must clear |corr| >= this in EVERY dataset, "
                          "so adding a dataset can drop a column from all of "
                          "them; compare the printed kept-counts between runs")
    src.add_argument("--genelist-c", nargs="*", default=None)
    src.add_argument("--genelist-r", nargs="*", default=None)
    src.add_argument("--no-filter", action="store_true")

    out = p.add_argument_group("output")
    out.add_argument("--out-dir", required=True, help="panel output directory")
    out.add_argument("--save-matrices", default=None,
                     help="also write matrix_*.csv here")
    out.add_argument("--what", nargs="+", default=["dot", "bar"],
                     choices=["dot", "bar"])
    out.add_argument("--sides", nargs="+",
                     default=["compliance", "resilience", "ALL"],
                     choices=["compliance", "resilience", "ALL"])
    out.add_argument("--max-display", type=int, default=20)
    out.add_argument("--cmap", default="coolwarm")
    out.add_argument("--fmt", default="svg", choices=["svg", "png", "pdf"])
    a = p.parse_args()

    if a.matrix_dir:
        mats = load_matrices(a.matrix_dir)
        print(f"[load] {list(mats)} from {a.matrix_dir}")
    else:
        if not a.data_info_dir:
            p.error("either --data-info-dir or --matrix-dir is required")
        organs = a.organs or discover_organs(a.data_info_dir)
        mats = build_matrices(organs, a.data_info_dir, model=a.model,
                              cell=a.cell_type, high_set=a.high_set,
                              low_set=a.low_set)
        if not a.no_filter:
            keep = filter_and_rebuild(mats, a.genelist_r, a.genelist_c, a.threshold)
            mats.update(keep)
        if a.save_matrices:
            save_matrices(mats, a.save_matrices)

    os.makedirs(a.out_dir, exist_ok=True)
    for side in a.sides:
        if side == "ALL":
            frames = [mats[s] for s in ("compliance", "resilience") if s in mats]
            if not frames:
                continue
            df = pd.concat(frames, axis=1)
            df = df.loc[:, ~df.columns.duplicated()]
            feats = None
            in_frames = [mats[f"input_{s}"] for s in ("compliance", "resilience")
                         if f"input_{s}" in mats]
            if in_frames:
                feats = pd.concat(in_frames, axis=1)
                feats = feats.loc[:, ~feats.columns.duplicated()]
            title = None
        else:
            if side not in mats:
                continue
            df, feats = mats[side], mats.get(f"input_{side}")
            title = side.capitalize()

        if "dot" in a.what:
            dot_plot(df, feats, os.path.join(a.out_dir, f"{side}_shap_dot.{a.fmt}"),
                     title=title, max_display=a.max_display, cmap=a.cmap)
        if "bar" in a.what:
            bar_plot(df, os.path.join(a.out_dir, f"{side}_shap_bar.{a.fmt}"),
                     title=title, max_display=a.max_display)

    print(f"[done] panels -> {a.out_dir}")


if __name__ == "__main__":
    main()
