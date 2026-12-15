"""Reporting: tables, cluster-bootstrap confidence intervals, figures and verification.

Everything here reads only the saved results (record-level predictions, fold tables, summaries);
no model is trained.

Sections:
  Tables       Statistics, tables and figures, computed only from the saved record-level predictions.
  Figures      Figures of the paper (Figs. 5-12), drawn at their printed size from the saved results.
  Verification Verification of a pipeline run.
"""
from __future__ import annotations

import glob
import json
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (backend first)
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrow, FancyBboxPatch, Rectangle
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score

from .core import EVAL, load_record, macro_f1, relay_times


# ==================================================================================================
# Tables
# Statistics, tables and figures, computed only from the saved record-level predictions.
#
# Confidence intervals: cluster bootstrap over the 24 fault configurations (resampled with replacement
# within each class; held-out predictions fixed, no retraining); metric = fold-mean macro-F1, averaged
# over the seeds of a method inside every resample; percentile intervals. Paired differences use the
# same resamples; McNemar's exact test on seed-averaged record-level predictions is a secondary measure.
# ==================================================================================================

DL_MODELS = ("cnn1d", "cnn_bilstm", "resnet1d")


# ------------------------------------------------------------------------------------ bootstrap
def load(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    parts = []
    for k, p in enumerate(paths):
        d = pd.read_csv(p)
        if "p" not in d:
            d["p"] = 1 / (1 + np.exp(-d["logit"]))
        parts.append(d[["file", "case", "y", "fold", "p", "pred"]].assign(seed=k))
    return pd.concat(parts, ignore_index=True)


def weighted_macro_f1(y, pred, w):
    f = []
    for c in (0, 1):
        tp = np.sum(w * ((pred == c) & (y == c)))
        fp = np.sum(w * ((pred == c) & (y != c)))
        fn = np.sum(w * ((pred != c) & (y == c)))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return np.mean(f)


def metric(d, wcase):
    """fold-mean macro-F1, averaged over seeds; wcase = multiplicity of every configuration."""
    w = d["case"].map(wcase).fillna(0).values
    vals = []
    for _, g in d.assign(w=w).groupby("seed"):
        per_fold = [weighted_macro_f1(x["y"].values, x["pred"].values, x["w"].values)
                    for _, x in g.groupby("fold") if x["w"].sum() > 0 and x.loc[x["w"] > 0, "y"].nunique() == 2]
        vals.append(np.mean(per_fold))
    return float(np.mean(vals))


def boot_weights(cases_by_class, rng):
    w = {}
    for cases in cases_by_class:
        for c in rng.choice(cases, size=len(cases), replace=True):
            w[c] = w.get(c, 0) + 1
    return w


def mcnemar(a, b):
    """exact McNemar on record-level correctness of seed-averaged predictions"""
    def correct(d):
        g = d.groupby("file").agg(y=("y", "first"), p=("p", "mean"))
        return (g["p"] >= 0.5).astype(int).eq(g["y"])
    ca, cb = correct(a), correct(b)
    common = ca.index.intersection(cb.index)
    ca, cb = ca[common], cb[common]
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def analyse(runs, comps, n_boot, seed, label):
    rng = np.random.default_rng(seed)
    first = next(iter(runs.values()))
    cases = first.drop_duplicates("case")[["case", "y"]]
    by_class = [cases[cases["y"] == c]["case"].values for c in (0, 1)]
    ones = {c: 1 for c in cases["case"]}
    point = {n: metric(d, ones) for n, d in runs.items()}
    boots = {n: [] for n in runs}
    for _ in range(n_boot):
        w = boot_weights(by_class, rng)
        for n, d in runs.items():
            boots[n].append(metric(d, w))
    rows = []
    for n in runs:
        b = np.array(boots[n])
        rows.append({"analysis": label, "method": n, "macro_f1": round(point[n], 3),
                     "ci_low": round(np.percentile(b, 2.5), 3), "ci_high": round(np.percentile(b, 97.5), 3),
                     "n_seeds": runs[n]["seed"].nunique()})
    for a, b_ in comps:
        if a not in runs or b_ not in runs:
            continue
        diff = np.array(boots[a]) - np.array(boots[b_])
        p_boot = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
        n01, n10, p_mc = mcnemar(runs[a], runs[b_])
        rows.append({"analysis": label, "method": f"{a} - {b_}", "macro_f1": round(point[a] - point[b_], 3),
                     "ci_low": round(np.percentile(diff, 2.5), 3), "ci_high": round(np.percentile(diff, 97.5), 3),
                     "p_bootstrap": round(p_boot, 4),
                     "mcnemar_only_first_correct": n01, "mcnemar_only_second_correct": n10,
                     "p_mcnemar": round(p_mc, 4)})
    return rows


def ci_jobs(res):
    """(label, {name: glob}, comparisons) of the paper (Table 6, Sec. 7.2 and 7.8)."""
    out = []
    for prot in ("loo_op", "loso_speed", "loso_torque", "case", "filecv"):
        exp = "cases" if prot == "case" else "main"
        tag = "leave-fault-case-out" if prot == "case" else "nested"
        runs = {"LR": os.path.join(res, exp, f"{prot}_lr_{tag}_files.csv"),
                "RF": os.path.join(res, "rf_seed*", exp, f"{prot}_rf_{tag}_files.csv")}
        comps = [("LR", "RF")]
        if prot == "loo_op":
            for m in DL_MODELS:
                for fs in (5000, 20000):
                    for ref in ("", "_ref"):
                        name = f"{m}@{fs // 1000}kHz{'+ref' if ref else ''}"
                        runs[name] = os.path.join(res, "deep_learning", f"{m}_fs{fs}_paper_fault_win0.1{ref}_seed*_files.csv")
                        comps += [("LR", name), ("RF", name)]
        out.append((prot, runs, comps))
    return out


def confidence_intervals(res, out_csv):
    rows = []
    for label, globs, comps in ci_jobs(res):
        runs = {n: d for n, g in globs.items() if (d := load(g)) is not None}
        if runs:
            print(f"[ci] {label}: {', '.join(runs)}", flush=True)
            rows += analyse(runs, comps, EVAL["bootstrap_resamples"], EVAL["bootstrap_seed"], label)
    t = pd.DataFrame(rows)
    t.to_csv(out_csv, index=False)
    return t


# ------------------------------------------------------------------------------------ tables
def _summary(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _fold_mean_sd(paths):
    """Fold-mean and SD (ddof = 0) of the macro-F1 over the outer folds. With several seeds, the fold-mean
    and the SD are computed for each seed and both are averaged over the seeds, as reported in the paper."""
    vals = [pd.read_csv(p)["macro_f1"] for p in sorted(paths)]
    if not vals:
        return None
    means = [v.mean() for v in vals]
    sds = [v.std(ddof=0) for v in vals]
    return float(np.mean(means)), float(np.mean(sds)), len(vals)


def tables(res, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    # Table 5: data integrity (pooled macro-F1, fixed hyperparameters)
    t5 = [("Before the fault (no fault)", "PRE-fault_only__no_fault_present_"),
          ("After fault removal (no fault)", "POST-fault_only__fault_removed_"),
          ("Segment to end of record", "manuscript_segment_preprocessing"),
          ("Fault interval", "fault_interval_only"),
          ("Fault interval, baseline-referenced", "delta__fault_-_own_baseline__proposed_"),
          ("Control: no fault, not referenced", "CONTROL_late_pre-fault_not_referenced"),
          ("Control: no fault, baseline-referenced", "CONTROL_delta__late_pre-fault_-_baseline")]
    for label, key in t5:
        r = {"interval": label}
        for prot, pl in (("loo_op", "LOO-OP"), ("case", "Config-out")):
            for kind in ("lr", "rf"):
                s = _summary(os.path.join(res, "diagnostic", f"{key}_{prot}_{kind}_summary.json"))
                r[f"{pl} {kind.upper()}"] = round(s["pooled_macro_f1"], 3) if s else np.nan
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "table5_data_integrity.csv"), index=False)

    # Table 6: protocols (fold-mean +- SD); CI columns are added from ci_results.csv
    rows = []
    for prot, label in (("filecv", "File-group CV"), ("loo_op", "LOO-OP"), ("loso_speed", "LOSO-speed"),
                        ("loso_torque", "LOSO-torque"), ("case", "Config.-out"), ("strict", "Strict")):
        exp = "cases" if prot in ("case", "strict") else "main"
        tag = {"case": "leave-fault-case-out", "strict": "unseen_OP_AND_unseen_case"}.get(prot, "nested")
        r = {"protocol": label}
        lr = _fold_mean_sd(glob.glob(os.path.join(res, exp, f"{prot}_lr_{tag}_folds.csv")))
        if lr:
            r["LR mean"], r["LR sd"] = round(lr[0], 3), round(lr[1], 3)
        s = _summary(os.path.join(res, exp, f"{prot}_lr_{tag}_summary.json"))
        if s:
            r["LR pooled"] = round(s["pooled_macro_f1"], 3)
        rf = _fold_mean_sd(glob.glob(os.path.join(res, "rf_seed*", exp, f"{prot}_rf_{tag}_folds.csv")))
        if rf:
            r["RF mean"], r["RF sd"], r["RF seeds"] = round(rf[0], 3), round(rf[1], 3), rf[2]
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "table6_protocols.csv"), index=False)

    # Table 7: held-out speed and torque levels (per-fold macro-F1; RF mean over seeds)
    rows = []
    for prot in ("loso_speed", "loso_torque"):
        lr = pd.read_csv(os.path.join(res, "main", f"{prot}_lr_nested_folds.csv"))
        rfp = sorted(glob.glob(os.path.join(res, "rf_seed*", "main", f"{prot}_rf_nested_folds.csv")))
        rf = pd.concat([pd.read_csv(p).assign(seed=k) for k, p in enumerate(rfp)]) if rfp else None
        for _, x in lr.iterrows():
            r = {"held_out": x["fold"], "LR": round(x["macro_f1"], 3)}
            if rf is not None:
                v = rf[rf["fold"] == x["fold"]]["macro_f1"]
                r["RF"] = round(v.mean(), 3); r["RF min"] = round(v.min(), 3); r["RF max"] = round(v.max(), 3)
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "table7_speed_torque.csv"), index=False)

    # Table 4 (selected values): counts over folds and seeds
    rows = []
    for kind, paths in (("LR", [os.path.join(res, "main", "loo_op_lr_nested_folds.csv")]),
                        ("RF", sorted(glob.glob(os.path.join(res, "rf_seed*", "main", "loo_op_rf_nested_folds.csv"))))):
        d = pd.concat([pd.read_csv(p) for p in paths if os.path.exists(p)]) if any(map(os.path.exists, paths)) else None
        if d is None:
            continue
        rows.append({"model": kind, "what": "band set", **d["bands"].value_counts().to_dict(), "n": len(d)})
        params = d["params"].apply(json.loads)
        for k in sorted(set().union(*params)):
            rows.append({"model": kind, "what": k, **params.apply(lambda p: str(p.get(k))).value_counts().to_dict(),
                         "n": len(d)})
    pd.DataFrame(rows).to_csv(os.path.join(out, "table4_selected.csv"), index=False)

    # Table 8: ablation (fold-mean +- SD)
    abl = [("Feature groups", "Statistical only", "features/loo_op_lr_stat"),
           ("Feature groups", "Spectral only", "features/loo_op_lr_spec"),
           ("Feature groups", "Statistical + spectral", "features/loo_op_lr_stat_spec"),
           ("Channels", "i_abc only", "channels/loo_op_lr_abc"),
           ("Channels", "i_abc + i_dq", "channels/loo_op_lr_abc_dq"),
           ("Channels", "All eight channels (proposed)", "channels/loo_op_lr_paper"),
           ("Channels", "+ voltages, voltage references, duty cycles", "channels_ext/loo_op_lr_paper8_elec22"),
           ("Channels", "+ also torque, speed, rotor position", "channels_ext/loo_op_lr_orig27"),
           ("Normalisation", "Segment z-score", "norm/loo_op_lr_manuscript__segment_z-score__non-causal_"),
           ("Normalisation", "Window z-score (causal)", "norm/loo_op_lr_window_z-score__causal_"),
           ("Normalisation", "Physical units", "norm/loo_op_lr_raw_units"),
           ("Normalisation", "Physical units, baseline-referenced", "norm/loo_op_lr_raw_units_-_own_baseline__proposed__causal_"),
           ("Bandwidth", "0-10 kHz, bands <= 8 kHz (B = 12)", "bandwidth/loo_op_lr_8_kHz__hz12_"),
           ("Bandwidth", "0-2.5 kHz, band-limited signals (B = 8)", "bandwidth/loo_op_lr_band-limited_2.5_kHz__all_features_")]
    rows = []
    for grp, label, key in abl:
        s = _summary(os.path.join(res, key + "_summary.json"))
        rows.append({"analysis": grp, "configuration": label,
                     "mean": round(s["fold_macro_f1_mean"], 3) if s else np.nan,
                     "sd": round(s["fold_macro_f1_std"], 3) if s else np.nan})
    pd.DataFrame(rows).to_csv(os.path.join(out, "table8_ablation.csv"), index=False)

    # Table 10: deep learning (fold-mean over seeds) + ensemble of the five seeds
    rows = []
    for ref in ("", "_ref"):
        for fs in (5000, 20000):
            for m in DL_MODELS:
                paths = sorted(glob.glob(os.path.join(res, "deep_learning", f"{m}_fs{fs}_paper_fault_win0.1{ref}_seed*_files.csv")))
                if not paths:
                    continue
                per_seed = []
                for p in paths:
                    d = pd.read_csv(p)
                    per_seed.append([macro_f1(x["y"], x["pred"]) for _, x in d.groupby("fold")])
                means = [np.mean(v) for v in per_seed]; sds = [np.std(v) for v in per_seed]
                ens = pd.concat([pd.read_csv(p) for p in paths]).groupby("file").agg(y=("y", "first"), p=("p", "mean"))
                ens["pred"] = (ens["p"] >= 0.5).astype(int)
                rows.append({"model": m, "fs": fs, "reference": bool(ref), "seeds": len(paths),
                             "mean": round(float(np.mean(means)), 3), "sd": round(float(np.mean(sds)), 3),
                             "seed_min": round(min(means), 3), "seed_max": round(max(means), 3),
                             "ensemble_correct": int((ens["pred"] == ens["y"]).sum()), "ensemble_n": len(ens),
                             "ensemble_macro_f1": round(macro_f1(ens["y"], ens["pred"]), 3)})
    pd.DataFrame(rows).to_csv(os.path.join(out, "table10_deep_learning.csv"), index=False)

    # Table 2 (accuracy columns): fraction of the nine records of each configuration classified correctly
    acc = {}
    for label, path in (("correct_loo_op", os.path.join(res, "main", "loo_op_lr_nested_files.csv")),
                        ("correct_config_out", os.path.join(res, "cases", "case_lr_leave-fault-case-out_files.csv"))):
        if os.path.exists(path):
            d = pd.read_csv(path)
            acc[label] = d.assign(c=(d["pred"] == d["y"])).groupby("case")["c"].mean().round(2)
    if acc:
        t2 = pd.DataFrame(acc)
        fc = os.path.join(res, "audit", "fault_current_by_case.csv")
        if os.path.exists(fc):
            t2 = pd.read_csv(fc).set_index("case").join(t2)
        t2.to_csv(os.path.join(out, "table2_configurations.csv"))
    # fold definitions actually used (record -> outer fold) for every protocol and seed
    rows = []
    for prot, exp, tag in (("filecv", "main", "nested"), ("loo_op", "main", "nested"), ("loso_speed", "main", "nested"),
                           ("loso_torque", "main", "nested"), ("case", "cases", "leave-fault-case-out"),
                           ("strict", "cases", "unseen_OP_AND_unseen_case")):
        srcs = [("LR", 0, os.path.join(res, exp, f"{prot}_lr_{tag}_files.csv"))]
        srcs += [("RF", int(p.split("rf_seed")[1].split(os.sep)[0]), p)
                 for p in sorted(glob.glob(os.path.join(res, "rf_seed*", exp, f"{prot}_rf_{tag}_files.csv")))]
        for model, seed, p in srcs:
            if os.path.exists(p):
                d = pd.read_csv(p)
                rows.append(d[["file", "case", "fold"]].assign(protocol=prot, model=model, seed=seed))
    if rows:
        fd = pd.concat(rows)[["protocol", "model", "seed", "fold", "file", "case"]]
        fd.sort_values(["protocol", "model", "seed", "fold", "file"]).to_csv(
            os.path.join(out, "fold_definitions.csv"), index=False)
    print(f"[tables] written to {out}")


def to_latex(out):
    """Simple LaTeX versions of the CSV tables (booktabs-free, for checking against the manuscript)."""
    def cell(v):
        if isinstance(v, float):
            return "--" if np.isnan(v) else f"{v:.3f}"
        return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    for f in sorted(glob.glob(os.path.join(out, "table*.csv"))):
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:  # e.g. deep-learning table before the deep-learning stage has run
            continue
        lines = [r"\begin{tabular}{" + "l" * d.shape[1] + "}", r"\hline",
                 " & ".join(cell(c) for c in d.columns) + r" \\", r"\hline"]
        lines += [" & ".join(cell(v) for v in row) + r" \\" for row in d.itertuples(index=False)]
        lines += [r"\hline", r"\end{tabular}", ""]
        with open(f[:-4] + ".tex", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))


def make_all(res, tables_dir, figures_dir, data_dir):
    tables(res, tables_dir)
    confidence_intervals(res, os.path.join(tables_dir, "ci_results.csv"))
    to_latex(tables_dir)
    rf_pattern = os.path.join(res, "rf_seed*")
    diag = [os.path.join("diagnostic", f"{k}_loo_op_{m}_summary.json") for m in ("lr", "rf") for k in (
        "PRE-fault_only__no_fault_present_", "POST-fault_only__fault_removed_", "manuscript_segment_preprocessing",
        "fault_interval_only", "delta__fault_-_own_baseline__proposed_", "CONTROL_late_pre-fault_not_referenced",
        "CONTROL_delta__late_pre-fault_-_baseline")]
    figures = [  # (figure, inputs that must exist in results/, stage that produces them)
        (lambda: fig_timing(data_dir, figures_dir), [], None),
        (lambda: fig_st_grid(figures_dir), [], None),
        (lambda: fig_framework(figures_dir), [], None),
        (lambda: fig_diagnostic(res, figures_dir), diag, "analyses"),
        (lambda: fig_heatmap(res, rf_pattern, figures_dir), ["main/loo_op_lr_nested_folds.csv"], "classic"),
        (lambda: fig_loso_cm(res, rf_pattern, figures_dir), ["main/loso_speed_lr_nested_files.csv"], "classic"),
        (lambda: fig_latency(res, figures_dir), ["latency/latency_curve.csv"], "analyses"),
        (lambda: fig_importance(res, figures_dir), ["importance/importance_summary.csv"], "analyses"),
    ]
    for draw, inputs, stage in figures:
        missing = [p for p in inputs if not os.path.exists(os.path.join(res, p))]
        if missing:
            print(f"[figures] skipped ({len(missing)} input file(s) missing, run the {stage} stage first): {missing[0]}")
            continue
        draw()


# ==================================================================================================
# Figures
# Figures of the paper (Figs. 5-12), drawn at their printed size from the saved results.
#
# Fig. 5 is drawn from one raw record; Fig. 6 and Fig. 7 are schematic; Figs. 8-12 are drawn only from
# the result files written by the pipeline (no number is typed in by hand).
# ==================================================================================================

matplotlib.use("Agg")


INK, INK2, GRID = "#191919", "#555555", "#d9d9d9"
C_LR, C_RF = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "savefig.dpi": 300, "figure.dpi": 150,
})
OPS_S, OPS_T = [1200, 1500, 1800], [5.2, 6.4, 8.0]


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def rf_files(pattern, rel):
    """Concatenate one result CSV over all RF seed folders (adds a 'seed' column)."""
    parts = []
    for d in sorted(glob.glob(pattern)):
        f = os.path.join(d, rel)
        if os.path.exists(f):
            parts.append(pd.read_csv(f).assign(seed=d))
    return pd.concat(parts, ignore_index=True) if parts else None


# --------------------------------------------------------------------------- figures
def _op_grid(files_df):
    g = np.full((3, 3), np.nan)
    for i, s in enumerate(OPS_S):
        for j, tq in enumerate(OPS_T):
            d = files_df[(files_df["speed"] == s) & (np.isclose(files_df["torque_Nm"], tq))]
            if len(d):
                if "seed" in d:
                    g[i, j] = np.mean([f1_score(x["y"], x["pred"], average="macro") for _, x in d.groupby("seed")])
                else:
                    g[i, j] = f1_score(d["y"], d["pred"], average="macro")
    return g


plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "savefig.dpi": 600,
})


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"saved {name}  ({w:.2f} x {h:.2f} in)")


def fig_timing(data, out):
    f = os.path.join(data, "FAULT_WINDINGS_D13_D19_R026_S1500_T64.mat")
    rec = load_record(f, ["Ia", "Ib", "Ic", "Ifault"])
    t = rec["t"]; on, off = relay_times(rec)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.8, 2.9), sharex=True, gridspec_kw={"height_ratios": [1.35, 1]})
    for ax in (a1, a2):
        ax.axvspan(0.05, 0.50, color="#e3e3e3", lw=0)
        ax.axvspan(on + 0.15, off, color="#cce3fd", lw=0)
        clean(ax, None)
    for k, c in zip(("Ia", "Ib", "Ic"), ("#257de0", "#f47230", "#008a17")):
        a1.plot(t, rec[k], lw=0.3, color=c, label=f"$i_{{{k[1]}}}$")
    a1.set_ylabel("Phase current (A)")
    lim = np.abs(np.concatenate([rec["Ia"], rec["Ib"], rec["Ic"]])).max()
    a1.set_ylim(-1.1 * lim, 1.8 * lim)
    a1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.97), ncol=3, frameon=False, handlelength=1.2,
              columnspacing=1.0)
    y = a1.get_ylim()[1]
    a1.text(0.275, y * 0.94, "healthy reference\n(0.05–0.50 s)", ha="center", va="top", fontsize=7.5)
    a1.text((on + 0.15 + off) / 2, y * 0.94, "fault\ninterval", ha="center", va="top", fontsize=7.5)
    a2.plot(t, rec["Ifault"], lw=0.4, color=INK, label="fault current $i_F$")
    amp = np.abs(rec["Ifault"]).max()
    a2.plot(t, rec["Fault_relay"] * amp * 1.1, lw=0.9, color="#6a4ce2", ls="--", label="relay command (scaled)")
    a2.set_ylim(-1.9 * amp, 1.35 * amp)
    a2.set_ylabel("Fault current (A)")
    a2.set_xlabel("Time (s)")
    a2.legend(loc="lower right", bbox_to_anchor=(1.0, 0.97), frameon=False, ncol=2, columnspacing=1.0)
    a2.set_xlim(0, 3.0)
    yb = -1.55 * amp
    a2.annotate("", xy=(on + 0.15, yb), xytext=(2.90, yb), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7))
    a2.text(2.88, yb + 0.08 * amp, "segment to the end of the record (1.75 s)", ha="right", va="bottom",
            fontsize=7.5, color=INK2)
    fig.subplots_adjust(hspace=0.45)
    save(fig, out, "fig_timing")


def fig_st_grid(out):
    fig, ax = plt.subplots(figsize=(3.0, 2.05))
    for i, s in enumerate(OPS_S):
        for j, tq in enumerate(OPS_T):
            ax.add_patch(Rectangle((j - 0.45, i - 0.4), 0.9, 0.8, fc="#eef5fe", ec="#5f9fe8", lw=0.7))
            ax.text(j, i + 0.11, "24 records", ha="center", va="center", fontsize=7.5)
            ax.text(j, i - 0.16, "12 IT + 12 IW", ha="center", va="center", fontsize=7, color=INK2)
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(-0.55, 2.55)
    ax.set_xticks(range(3), [f"{v} N·m" for v in OPS_T])
    ax.set_yticks(range(3), [f"{s} rpm\n($f_e$ = {s // 30} Hz)" for s in OPS_S])
    ax.set_xlabel("Load torque")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    save(fig, out, "fig_st_grid")


def fig_diagnostic(res, out):
    rows = [("PRE-fault_only__no_fault_present_", "Before the\nfault\n(no fault)"),
            ("POST-fault_only__fault_removed_", "After fault\nremoval\n(no fault)"),
            ("manuscript_segment_preprocessing", "Segment to\nthe end of\nthe record"),
            ("fault_interval_only", "Fault\ninterval"),
            ("delta__fault_-_own_baseline__proposed_", "Fault interval,\nbaseline-\nreferenced"),
            ("CONTROL_late_pre-fault_not_referenced", "Control\n(no fault, not\nreferenced)"),
            ("CONTROL_delta__late_pre-fault_-_baseline", "Control\n(no fault,\nreferenced)")]
    vals = {}
    for key, _ in rows:
        for kind in ("lr", "rf"):
            f = os.path.join(res, "diagnostic", f"{key}_loo_op_{kind}_summary.json")
            vals[(key, kind)] = json.load(open(f))["pooled_macro_f1"] if os.path.exists(f) else np.nan
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    x = np.arange(len(rows)); w = 0.36
    for k, (kind, c, lab) in enumerate((("lr", C_LR, "LR"), ("rf", C_RF, "RF"))):
        v = [vals[(r[0], kind)] for r in rows]
        ax.bar(x + (k - 0.5) * w, v, w * 0.92, color=c, label=lab)
        for xi, vi in zip(x + (k - 0.5) * w, v):
            ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.5, color=INK2, ls="--", lw=0.7)
    ax.set_xlim(-0.6, len(rows) - 0.05)
    ax.text(len(rows) - 0.07, 0.505, "0.5", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [r[1] for r in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.4, 1.07); ax.set_ylabel("File-level macro-F1 (LOO-OP)")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.97))
    clean(ax)
    save(fig, out, "fig_diagnostic")


def fig_heatmap(res, rfpat, out):
    panels = [("(a) LR", pd.read_csv(os.path.join(res, "main", "loo_op_lr_nested_files.csv")))]
    rf = rf_files(rfpat, os.path.join("main", "loo_op_rf_nested_files.csv"))
    if rf is not None:
        panels.append((f"(b) RF (mean of {rf['seed'].nunique()} seeds)", rf))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3, 1.75), squeeze=False, sharey=True)
    for k, (ax, (title, d)) in enumerate(zip(axes[0], panels)):
        g = _op_grid(d)
        ax.imshow(g, cmap=BLUES, vmin=0.7, vmax=1.0, origin="lower")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{g[i, j]:.3f}", ha="center", va="center", fontsize=7.5,
                        color="white" if g[i, j] > 0.9 else INK)
        ax.set_xticks(range(3), [f"{v}" for v in OPS_T]); ax.set_yticks(range(3), [str(s) for s in OPS_S])
        ax.set_xlabel("Held-out torque (N·m)")
        if k == 0:
            ax.set_ylabel("Held-out speed (rpm)")
        ax.set_title(title, fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(wspace=0.08)
    save(fig, out, "fig_loo_op_heatmap")


def fig_loso_cm(res, rfpat, out):
    sets = [("LR", pd.read_csv(os.path.join(res, "main", "loso_speed_lr_nested_files.csv")))]
    rf = rf_files(rfpat, os.path.join("main", "loso_speed_rf_nested_files.csv"))
    if rf is not None:
        sets.append((f"RF ({rf['seed'].nunique()} seeds pooled)", rf))
    fig, axes = plt.subplots(len(sets), 3, figsize=(5.0, 1.95 * len(sets) + 0.1), squeeze=False)
    for r, (lab, d) in enumerate(sets):
        for c, s in enumerate(OPS_S):
            ax = axes[r, c]
            x = d[d["speed"] == s]
            cm = confusion_matrix(x["y"], x["pred"], labels=[0, 1])
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap=BLUES, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    frac = cm[i, j] / cm[i].sum()
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                            color="white" if frac > 0.6 else INK)
            f1 = f1_score(x["y"], x["pred"], average="macro")
            ax.set_title(f"{s} rpm held out\nmacro-F1 = {f1:.3f}", fontsize=7.5)
            ax.set_xticks([0, 1], ["IT", "IW"]); ax.set_yticks([0, 1], ["IT", "IW"])
            ax.set_xlabel("Predicted", fontsize=7.5)
            ax.set_ylabel(f"{lab}\n\nTrue" if c == 0 else "", fontsize=7.5)
            ax.tick_params(length=0)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, out, "fig_loso_speed_confusion")


def fig_latency(res, out):
    d = pd.read_csv(os.path.join(res, "latency", "latency_curve.csv"))
    d = d[d["model"] == "lr"]
    # keep only numbers of windows that are available in all records (relay held 0.402-0.441 s):
    # 9 windows of 0.05 s, 4 of 0.1 s, 1 of 0.2 s (a 10th 0.05 s window exists in one record only)
    d = d[d["n_windows"] <= d["win_s"].map({0.05: 9, 0.1: 4, 0.2: 1})]
    fig, ax = plt.subplots(figsize=(3.2, 2.05))
    for (w, g), c, m in zip(d.groupby("win_s"), ("#7fb6f2", "#257de0", "#0f3f80"), ("o", "s", "^")):
        ax.plot(g["decision_time_after_relay_s"], g["macro_f1"], color=c, marker=m, ms=3.5, lw=1.2,
                label=f"{int(round(w * 1000))} ms windows")
    ax.set_xlabel("Decision time after relay command (s)")
    ax.set_ylabel("Macro-F1 (LR, LOO-OP)")
    ax.set_ylim(0.9, 1.0)
    ax.legend(frameon=False, loc="lower right")
    clean(ax, "both")
    save(fig, out, "fig_latency")


def fig_importance(res, out):
    d = pd.read_csv(os.path.join(res, "importance", "importance_summary.csv"))
    nice = {"Ia": "$i_a$", "Ib": "$i_b$", "Ic": "$i_c$", "Id": "$i_d$", "Iq": "$i_q$", "Iq_ref": "$i_q^{*}$",
            "Action_pi_d": "PI output, $d$", "Action_pi_q": "PI output, $q$"}
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, pref, title in ((axes[0], "channel:", "(a) Signal channels"), (axes[1], "family:", "(b) Feature families")):
        sub = d[d["group"].str.startswith(pref)].copy()
        sub["name"] = sub["group"].str.replace(pref, "", regex=False)
        order = sub.groupby("name")["mean"].mean().sort_values().index.tolist()
        y = np.arange(len(order)); h = 0.38
        for k, (kind, c, lab) in enumerate((("lr", C_LR, "LR"), ("rf", C_RF, "RF"))):
            s = sub[sub["model"] == kind].set_index("name").reindex(order)
            ax.barh(y + (0.5 - k) * h, s["mean"].clip(lower=0), h * 0.9, color=c, label=lab)
        ax.set_yticks(y, [nice.get(n, n) for n in order])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Drop in macro-F1 when permuted")
        ax.set_title(title, fontsize=8)
        clean(ax, "x")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig_importance")


FW_INK = "#151515"
FILL = "#EBEBEB"
EDGE = "#8A8A8A"
RED = "#E2211C"
TITLE_FS = 7.6

W_IN, H_IN = 3.40, 2.05


def box(ax, x0, y0, w, h, rounded=True):
    if rounded:
        p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                           fc=FILL, ec=EDGE, lw=0.9, zorder=1)
    else:
        p = Rectangle((x0, y0), w, h, fc=FILL, ec=EDGE, lw=0.9, zorder=1)
    ax.add_patch(p)


def title(ax, x, y, s, fs=TITLE_FS):
    return ax.text(x, y, s, ha="center", va="top", fontsize=fs, fontweight="bold", color=FW_INK,
                   linespacing=1.0, zorder=5)


def inset(ax, x0, y0, w, h):
    """white icon area; returns a child axes in data coords [0,1]x[0,1]"""
    ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="none", zorder=2))
    fig = ax.figure
    a = fig.add_axes([x0 / W_IN, y0 / H_IN, w / W_IN, h / H_IN])
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.axis("off")
    a.patch.set_alpha(0)
    return a


def arrow(ax, x, y, dx, dy):
    ax.add_patch(FancyArrow(x, y, dx, dy, width=0.045, head_width=0.11, head_length=0.075,
                            length_includes_head=True, color=RED, lw=0, zorder=3))


# ----------------------------------------------------------------- icons
def icon_signals(a):
    t = np.linspace(0, 1, 400)
    for ph in (0, 2 * np.pi / 3, 4 * np.pi / 3):
        a.plot(0.05 + 0.40 * t, 0.5 + 0.36 * np.sin(2 * np.pi * 1.6 * t + ph), color=FW_INK, lw=0.55)
    a.plot([0.05, 0.05], [0.08, 0.92], color=FW_INK, lw=0.55)
    # PWM-like pulse train
    xs, ys = [0.55], [0.18]
    edges = np.linspace(0.58, 0.95, 9)
    for i, e in enumerate(edges):
        hi = 0.82 if i % 2 == 0 else 0.18
        xs += [e, e]
        ys += [ys[-1], hi]
    xs.append(0.97)
    ys.append(ys[-1])
    a.plot(xs, ys, color=FW_INK, lw=0.55)


def icon_segmentation(a):
    t = np.linspace(0, 1, 900)
    env = 0.10 + 0.32 * np.exp(-((t - 0.64) / 0.07) ** 2)
    y = 0.5 + env * np.sin(2 * np.pi * 45 * t)
    a.add_patch(Rectangle((0.06, 0.08), 0.22, 0.84, fc="#C8C8C8", ec="#6E6E6E", lw=0.5, zorder=0))
    a.add_patch(Rectangle((0.53, 0.06), 0.20, 0.88, fc="#F5B5B3", ec=RED, lw=0.7, zorder=0))
    a.plot(t, y, color=FW_INK, lw=0.45, zorder=2)


def icon_spectrum(a):
    cols = ["#BFD7EA", "#F4C2C2", "#F9E3A3", "#C6E2C3", "#D7C6E6"]
    edges = np.linspace(0.06, 0.96, 6)
    for i, c in enumerate(cols):
        a.add_patch(Rectangle((edges[i], 0.08), edges[i + 1] - edges[i], 0.86, fc=c, ec="none", zorder=0))
    xs = np.linspace(0.09, 0.93, 26)
    rng = np.random.default_rng(3)
    hs = 0.10 + 0.08 * rng.random(26)
    for k, v in {2: 0.78, 3: 0.52, 7: 0.58, 9: 0.70, 10: 0.40, 14: 0.34, 19: 0.26}.items():
        hs[k] = v
    for x, h in zip(xs, hs):
        a.plot([x, x], [0.08, 0.08 + h], color=FW_INK, lw=0.7, solid_capstyle="butt")
    a.plot([0.06, 0.96], [0.08, 0.08], color=FW_INK, lw=0.6)
    a.plot([0.06, 0.06], [0.08, 0.94], color=FW_INK, lw=0.6)


def icon_reference(a):
    a.text(0.5, 0.5, r"$\tilde{\mathbf{x}}_{w}=\mathbf{x}_{w}-\bar{\mathbf{x}}_{\mathrm{ref}}$",
           ha="center", va="center", fontsize=8.2, color=FW_INK)


def icon_classifier(a):
    t = np.linspace(-1, 1, 200)
    a.plot(0.05 + 0.36 * (t + 1) / 2, 0.12 + 0.76 / (1 + np.exp(-7 * t)), color=FW_INK, lw=0.6)
    a.plot([0.05, 0.43], [0.12, 0.12], color=FW_INK, lw=0.5)
    a.plot([0.23, 0.23], [0.12, 0.92], color=FW_INK, lw=0.5)
    # tree
    nodes = {0: (0.74, 0.82), 1: (0.62, 0.50), 2: (0.86, 0.50),
             3: (0.56, 0.17), 4: (0.68, 0.17), 5: (0.80, 0.17), 6: (0.92, 0.17)}
    for p, c in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        a.plot([nodes[p][0], nodes[c][0]], [nodes[p][1], nodes[c][1]], color=FW_INK, lw=0.5, zorder=1)
    xs_, ys_ = zip(*nodes.values())
    a.plot(xs_, ys_, ls="none", marker="o", ms=2.6, mfc="white", mec=FW_INK, mew=0.5, zorder=2)


def coil(a, x0, x1, yc, amp, n, lw=0.6):
    t = np.linspace(0, 1, 600)
    x = x0 + (x1 - x0) * t - 0.055 * np.sin(2 * np.pi * n * t)
    y = yc + amp * np.cos(2 * np.pi * n * t)
    a.plot(x, y, color=FW_INK, lw=lw)


def icon_it(a):
    coil(a, 0.12, 0.88, 0.40, 0.26, 7)
    # short circuit between two turns of the same coil
    xa, xb = 0.12 + 0.76 * 2 / 7, 0.12 + 0.76 * 4 / 7
    a.plot([xa, xa, xb, xb], [0.66, 0.92, 0.92, 0.66], color=RED, lw=0.9)


def icon_iw(a):
    coil(a, 0.12, 0.88, 0.74, 0.15, 7, lw=0.55)
    coil(a, 0.12, 0.88, 0.26, 0.15, 7, lw=0.55)
    # short circuit between the two parallel branches
    xa, xb = 0.12 + 0.76 * 2 / 7, 0.12 + 0.76 * 5 / 7
    a.plot([xa, xb], [0.59, 0.41], color=RED, lw=0.9)


# ----------------------------------------------------------------- layout
def fig_framework(out):
    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix"}):
        _framework(out)


def _framework(out):
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)
    ax.axis("off")

    bw, bh = 1.00, 0.66
    xs = [0.02, 1.20, 2.38]
    y1, y2 = 1.37, 0.60
    iw_inset, ih_inset = 0.80, 0.25

    blocks = [
        (xs[0], y1, "Raw Signals", icon_signals),
        (xs[1], y1, "Fault-Interval\nSegmentation", icon_segmentation),
        (xs[2], y1, "Spectral Energy\nFeature Extraction", icon_spectrum),
        (xs[2], y2, "Baseline\nReferencing", icon_reference),
        (xs[1], y2, "Classifier\n(LR/RF)", icon_classifier),
    ]
    texts = []
    for x0, y0, s, ic in blocks:
        box(ax, x0, y0, bw, bh)
        texts.append((title(ax, x0 + bw / 2, y0 + bh - 0.045, s), x0, bw))
        ic(inset(ax, x0 + (bw - iw_inset) / 2, y0 + 0.05, iw_inset, ih_inset))

    # arrows between blocks
    yc1 = y1 + bh / 2
    yc2 = y2 + bh / 2
    arrow(ax, xs[0] + bw + 0.01, yc1, 0.16, 0)
    arrow(ax, xs[1] + bw + 0.01, yc1, 0.16, 0)
    arrow(ax, xs[2] + bw / 2, y1 - 0.005, 0, -(y1 - y2 - bh) + 0.0)
    arrow(ax, xs[2] - 0.01, yc2, -0.16, 0)

    # split to the two classes
    ob_w, ob_h = 1.10, 0.44
    c_it, c_iw = 0.95, 2.45
    yb = 0.015
    xc = xs[1] + bw / 2
    ysplit = 0.52
    ax.add_patch(Rectangle((xc - 0.0225, ysplit - 0.0225), 0.045, y2 - ysplit + 0.0225, fc=RED, ec="none", zorder=3))
    ax.add_patch(Rectangle((c_it - 0.0225, ysplit - 0.0225), c_iw - c_it + 0.045, 0.045, fc=RED, ec="none", zorder=3))
    for c in (c_it, c_iw):
        arrow(ax, c, ysplit, 0, -(ysplit - (yb + ob_h)) - 0.005)
    for c, s, ic in ((c_it, "Inter-Turn (IT)", icon_it), (c_iw, "Inter-Winding (IW)", icon_iw)):
        box(ax, c - ob_w / 2, yb, ob_w, ob_h, rounded=False)
        texts.append((title(ax, c, yb + ob_h - 0.04, s), c - ob_w / 2, ob_w))
        ic(inset(ax, c - 0.22, yb + 0.04, 0.44, 0.22))

    # check that every title fits into its box
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t, x0, w in texts:
        bb = t.get_window_extent(r)
        (xa, _), (xb, _) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if xa < x0 + 0.02 or xb > x0 + w - 0.02:
            print("TEXT TOO WIDE:", repr(t.get_text()), round(xa - x0, 3), round(x0 + w - xb, 3))

    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_framework.{ext}"), pad_inches=0.0)
    plt.close(fig)
    print(f"saved fig_framework ({W_IN:.2f} x {H_IN:.2f} in)")


# ==================================================================================================
# Verification
# 1. Every run in results/ is compared with the run of the same name in the archived results of the
#    published analysis (reference/reference_results.zip; same folder layout as results/): record-level
#    probabilities and predictions, folds, selected band sets and hyperparameters, macro-F1.
# 2. The recomputed cluster-bootstrap intervals are compared with the archived interval table.
# 3. The numbers printed in the paper (reference/paper_numbers.yaml) are read from the new results and
#    compared at the precision at which they are reported.
# ==================================================================================================

TOL_P = 1e-9            # same computer: record-level probabilities
TOL_P_PLATFORM = 0.01   # other computer / numpy version: probabilities may differ, decisions must not
TOL_F1 = 0.0005         # rounding of the reported values (three decimals)
TOL_DL = 0.005          # deep learning on another platform: fold-mean and pooled macro-F1

# result tables compared in addition to the runs: (file, key columns, value columns)
TABLES = [
    ("audit/fault_current_by_case.csv", ["cls", "case"], ["mean", "min", "max"]),
    ("importance/importance_per_fold.csv", ["model", "fold", "group"], ["f1_drop"]),
    ("latency/latency_curve.csv", ["model", "win_s", "n_windows"], ["macro_f1"]),
]

STATUS_NOTE = (
    "*identical*: probabilities equal within 1e-9. *same decisions (floating-point)*: every record-level "
    "prediction, fold, selected band set / hyperparameter and macro-F1 is identical; the probabilities differ "
    "by less than 0.01 because the features differ in the last digits between computers or numpy versions "
    "(relative ~1e-11) and the LR solver stops at a tolerance. *within tolerance (deep learning)*: deep-learning "
    "run on another platform, fold-mean and pooled macro-F1 within 0.005. *DIFFERENT*: anything else.")


class Results:
    """Read access to a results folder or to a zip archive with the same layout."""

    def __init__(self, path: str):
        self.zip = zipfile.ZipFile(path) if path.endswith(".zip") else None
        self.root = path
        if self.zip:
            self.names = {n: n for n in self.zip.namelist() if not n.endswith("/")}
        else:
            self.names = {}
            for f in glob.glob(os.path.join(path, "**", "*"), recursive=True):
                rel = os.path.relpath(f, path).replace(os.sep, "/")
                if os.path.isfile(f) and not rel.startswith("_feature_cache"):
                    self.names[rel] = f

    def has(self, rel: str) -> bool:
        return rel in self.names

    def _open(self, rel: str):
        return self.zip.open(self.names[rel]) if self.zip else open(self.names[rel], "rb")

    def csv(self, rel: str) -> pd.DataFrame:
        with self._open(rel) as fh:
            return pd.read_csv(fh)

    def json(self, rel: str) -> dict:
        with self._open(rel) as fh:
            return json.load(fh)

    def runs(self) -> list[str]:
        return sorted(n[:-len("_files.csv")] for n in self.names if n.endswith("_files.csv"))


def md_table(d: pd.DataFrame) -> str:
    """Markdown table (no extra dependency)."""
    cols = list(d.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        out.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def compare_run(new: Results, ref: Results, run: str, deep_learning: bool = False) -> dict:
    a = new.csv(run + "_files.csv").set_index("file").sort_index()
    b = ref.csv(run + "_files.csv").set_index("file").sort_index()
    row = {"records_new": len(a), "records_ref": len(b), "same_records": bool(a.index.equals(b.index))}
    if row["same_records"]:
        row["max_abs_diff_p"] = float(np.max(np.abs(a["p"].values - b["p"].values)))
        row["pred_agreement"] = float(np.mean(a["pred"].values == b["pred"].values))
        if "fold" in a and "fold" in b:
            row["same_folds"] = bool((a["fold"].astype(str) == b["fold"].astype(str)).all())
    if new.has(run + "_folds.csv") and ref.has(run + "_folds.csv"):
        x, y = new.csv(run + "_folds.csv"), ref.csv(run + "_folds.csv")
        if len(x) == len(y):
            params = lambda d: d.get("params", pd.Series(["-"] * len(d))).astype(str).values
            row["same_selection"] = bool((x["bands"].astype(str).values == y["bands"].astype(str).values).all()
                                         and (params(x) == params(y)).all())
            row["fold_f1_max_diff"] = float(np.nanmax(np.abs(x["macro_f1"].values - y["macro_f1"].values)))
    if new.has(run + "_summary.json") and ref.has(run + "_summary.json"):
        ja, jb = new.json(run + "_summary.json"), ref.json(run + "_summary.json")
        row["fold_mean_new"], row["fold_mean_ref"] = round(ja["fold_macro_f1_mean"], 4), round(jb["fold_macro_f1_mean"], 4)
        row["pooled_new"], row["pooled_ref"] = round(ja["pooled_macro_f1"], 4), round(jb["pooled_macro_f1"], 4)
        row["metric_diff"] = max(abs(ja["fold_macro_f1_mean"] - jb["fold_macro_f1_mean"]),
                                 abs(ja["pooled_macro_f1"] - jb["pooled_macro_f1"]))
    same_decisions = bool(row.get("same_records") and row.get("pred_agreement") == 1.0
                          and row.get("same_selection", True) and row.get("same_folds", True)
                          and row.get("fold_f1_max_diff", 0.0) <= 1e-12 and row.get("metric_diff", 0.0) <= 1e-12)
    close = bool(row.get("same_records")
                 and abs(row.get("fold_mean_new", 0) - row.get("fold_mean_ref", 0)) <= TOL_DL
                 and abs(row.get("pooled_new", 0) - row.get("pooled_ref", 0)) <= TOL_DL)
    if same_decisions and row.get("max_abs_diff_p", 1) <= TOL_P:
        row["status"] = "identical"
    elif same_decisions and row.get("max_abs_diff_p", 1) <= TOL_P_PLATFORM:
        row["status"] = "same decisions (floating-point)"
    elif deep_learning and close:
        row["status"] = "within tolerance (deep learning)"
    else:
        row["status"] = "DIFFERENT"
    return row


def compare_tables(new: Results, ref: Results) -> pd.DataFrame:
    rows = []
    for name, keys, vals in TABLES:
        if not (new.has(name) and ref.has(name)):
            continue
        a, b = new.csv(name), ref.csv(name)
        m = a.merge(b, on=keys, suffixes=("", "_ref"), how="outer", indicator=True)
        same_rows = bool((m["_merge"] == "both").all())
        d = max(float(np.nanmax(np.abs(m[v].values - m[v + "_ref"].values))) for v in vals) if same_rows else np.nan
        rows.append({"table": name, "rows": len(a), "rows_ref": len(b), "same_rows": same_rows, "max_abs_diff": d,
                     "status": "identical" if same_rows and d <= 1e-9 else "DIFFERENT"})
    return pd.DataFrame(rows)


def compare_ci(tables_dir: str, ref: Results):
    """Recomputed bootstrap intervals vs the archived table (ci/ in the archive).

    The archived ci_results.csv was computed when ResNet1D + reference had four seeds; ci_resref.csv holds
    the recomputation with five seeds and is used for those rows. The row RF - ResNet1D + reference exists
    only in the four-seed version (not reported in the paper) and is marked as such."""
    new_p = os.path.join(tables_dir, "ci_results.csv")
    if not (os.path.exists(new_p) and ref.has("ci/ci_results.csv")):
        return None
    a, b = pd.read_csv(new_p), ref.csv("ci/ci_results.csv")
    fixed = []
    if ref.has("ci/ci_resref.csv"):
        f = ref.csv("ci/ci_resref.csv")
        f = f[f["method"].str.contains("resref")].assign(
            analysis="loo_op", method=lambda d: d["method"].str.replace("resref", "resnet1d@5kHz+ref"))
        fixed = list(f["method"])
        b = pd.concat([b[~b["method"].isin(fixed)], f], ignore_index=True)
    m = a.merge(b, on=["analysis", "method"], suffixes=("", "_ref"))
    if not len(m):
        return None
    cols = [c for c in ("macro_f1", "ci_low", "ci_high", "p_bootstrap", "p_mcnemar") if c in a and c in b]
    m["max_abs_diff"] = np.nanmax(np.abs(np.stack([m[c].values - m[c + "_ref"].values for c in cols], 1)), axis=1)
    m["status"] = np.where(m["max_abs_diff"] <= 1e-9, "identical", "DIFFERENT")
    four = (m["status"] == "DIFFERENT") & m["method"].str.contains("resnet1d@5kHz+ref", regex=False) \
        & ~m["method"].isin(fixed)
    m.loc[four, "status"] = "explained: archived value from 4 seeds"
    return m[["analysis", "method", "macro_f1", "ci_low", "ci_high", "macro_f1_ref", "ci_low_ref", "ci_high_ref",
              "max_abs_diff", "status"]]


def _get(res: str, spec: dict):
    """One value from the results, as described by an entry of reference/paper_numbers.yaml."""
    kind = spec["from"]
    if kind == "summary":       # mean over all matching summaries (RF and DL: over the seeds)
        vals = [json.load(open(p))[spec["key"]] for p in sorted(glob.glob(os.path.join(res, spec["path"])))]
        return float(np.mean(vals)) if vals else None
    if kind == "csv":
        d = pd.read_csv(os.path.join(res, spec["path"]))
        for k, v in spec.get("where", {}).items():
            d = d[d[k].astype(str) == str(v)]
        return float(d[spec["column"]].iloc[0]) if len(d) else None
    if kind == "json":
        p = os.path.join(res, spec["path"])
        return float(json.load(open(p))[spec["key"]]) if os.path.exists(p) else None
    raise ValueError(kind)


def paper_check(res: str, numbers_yaml: str) -> pd.DataFrame:
    rows = []
    for it in yaml.safe_load(open(numbers_yaml, encoding="utf-8")):
        base = {k: it[k] for k in ("id", "where_in_paper", "value")}
        try:
            v = _get(res, it)
        except (FileNotFoundError, KeyError, IndexError, pd.errors.EmptyDataError):
            v = None
        if v is None:
            rows.append({**base, "computed": None, "status": "not run"})
        else:
            ok = abs(v - it["value"]) <= it.get("tol", TOL_F1)
            rows.append({**base, "computed": round(v, 4), "status": "ok" if ok else "MISMATCH"})
    return pd.DataFrame(rows)


def verify_run(res: str, reference: str | None, numbers_yaml: str, report_path: str) -> str:
    """Writes the verification report and returns its result:
    PASSED  - every archived run and every paper number was checked and nothing differs;
    PARTIAL - nothing differs, but some archived runs or paper numbers are not in this run (e.g. --fast);
    FAILED  - at least one run, table or paper number differs."""
    lines, ok, missing = [], True, 0
    if reference:
        new, ref = Results(res), Results(reference)
        t = pd.DataFrame([{"run": run, **compare_run(new, ref, run, deep_learning=run.startswith("deep_learning/"))}
                          for run in new.runs() if ref.has(run + "_files.csv")])
        not_run = [run for run in ref.runs() if not new.has(run + "_files.csv")]
        missing += len(not_run)
        t.to_csv(os.path.join(res, "verification_runs.csv"), index=False)
        counts = t["status"].value_counts().to_dict() if len(t) else {}
        lines += ["## 1. Runs compared with the archived results", "",
                  f"Runs compared: {len(t)}; " + ", ".join(f"{k}: {v}" for k, v in counts.items()), "",
                  f"Archived runs not in this run: {len(not_run)}"
                  + (" (" + ", ".join(f"{k}: {v}" for k, v in
                                     pd.Series([r.split("/")[0] for r in not_run]).value_counts().sort_index().items())
                     + ")" if not_run else ""), "",
                  STATUS_NOTE, ""]
        if len(t):
            cols = ["run", "status", "max_abs_diff_p", "pred_agreement", "same_selection", "fold_mean_new",
                    "fold_mean_ref", "pooled_new", "pooled_ref"]
            lines += [md_table(t[[c for c in cols if c in t]]), ""]
        ok &= counts.get("DIFFERENT", 0) == 0
        tt = compare_tables(new, ref)
        if len(tt):
            lines += ["Other result tables:", "", md_table(tt), ""]
            ok &= bool((tt["status"] == "identical").all())
        c = compare_ci(os.path.join(os.path.dirname(os.path.abspath(res)), "tables"), ref)
        if c is not None:
            cc = c["status"].value_counts().to_dict()
            lines += ["## 2. Cluster-bootstrap confidence intervals vs the archived table", "",
                      "Rows of ResNet1D + reference are compared with the recomputation with five seeds "
                      "(`ci/ci_resref.csv` in the archive).", "",
                      ", ".join(f"{k}: {v}" for k, v in cc.items()), ""]
            if len(c[c["status"] != "identical"]):
                lines += [md_table(c[c["status"] != "identical"]), ""]
            ok &= cc.get("DIFFERENT", 0) == 0
    p = paper_check(res, numbers_yaml)
    p.to_csv(os.path.join(res, "verification_paper_numbers.csv"), index=False)
    pc = p["status"].value_counts().to_dict()
    lines += ["## 3. Numbers reported in the paper", "",
              ", ".join(f"{k}: {v}" for k, v in pc.items()), "", md_table(p), ""]
    ok &= pc.get("MISMATCH", 0) == 0
    missing += pc.get("not run", 0)
    result = "FAILED" if not ok else ("PARTIAL" if missing else "PASSED")
    explain = {"PASSED": "every archived run and every paper number was checked; nothing differs.",
               "PARTIAL": "nothing differs, but some archived runs or paper numbers are not in this run "
                          "(for example with --fast, which skips nested RF and deep learning).",
               "FAILED": "at least one run, table or paper number differs; see the tables below."}[result]
    lines = ["# Verification report", "", f"**Result: {result}** - {explain}", ""] + lines
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines[:8]))
    print(f"verification {result}; report: {report_path}")
    return result
