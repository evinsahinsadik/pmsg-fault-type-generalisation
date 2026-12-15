"""All experiments of the paper, as one registry run by a single Runner.

Every experiment writes, for each run, <results>/<experiment>/<tag>_{files,folds}.csv (record-level
predictions and fold table) and <tag>_summary.json. Nested RF runs are written to
<results>/rf_seed<k>/<experiment>/ for every seed.

Proposed configuration (BASE): fault interval (relay onset + 0.15 s -> relay release), 0.1 s windows
with 50 % overlap, eight channels, features in physical units referenced to the healthy start of the
same record (0.05-0.50 s), nested selection of the band set and hyperparameters.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import core
from .core import BAND_SETS, CHANNEL_SETS, EVAL, FIXED_BAND_CANDIDATES, FIXED_LR, FIXED_RF, make_model

BASE = dict(segment="fault", win_s=0.1, overlap=0.5, norm="none", skip=0.15, delta=True)
ORIGINAL = dict(segment="paper", win_s=0.5, overlap=0.5, norm="segment", skip=0.15, delta=False)
PHASE_BC_CASES = {"D02_D03", "D14_D15", "D05_D08", "D17_D20"}   # inter-turn faults in phases B and C


def summary_line(tag, s):
    return (f"{tag:62s} fold-mean F1 = {s['fold_macro_f1_mean']:.3f} ± {s['fold_macro_f1_std']:.3f} | "
            f"pooled F1 = {s['pooled_macro_f1']:.3f} | recall IT/IW = {s['recall_IT']:.2f}/{s['recall_IW']:.2f}")


def safe(tag: str) -> str:
    return "".join(c if c.isalnum() or c in "-_.=" else "_" for c in tag)


class Runner:
    def __init__(self, data_dir: str, out: str, cache: str, jobs: int = 2, verbose: bool = False):
        self.files = core.list_files(data_dir)
        self.out, self.cache, self.jobs, self.verbose = out, cache, jobs, verbose
        os.makedirs(out, exist_ok=True)

    # -------------------------------------------------------------------------- helpers
    def log(self, msg):
        print(msg, flush=True)
        with open(os.path.join(self.out, "REPORT.txt"), "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    def feats(self, files=None, channels="paper", band_sets=None, **kw):
        """Feature matrix (cached). delta=True subtracts the healthy reference of each record."""
        cfg = {**BASE, **kw}
        delta = cfg.pop("delta")
        common = dict(cache_dir=self.cache, n_jobs=self.jobs, band_sets=band_sets or list(BAND_SETS),
                      channels=CHANNEL_SETS[channels] if isinstance(channels, str) else channels)
        files = files or self.files
        df = core.extract_features(files, **common, **cfg)
        if delta:
            bcfg = {**cfg, "segment": "baseline", "hop_s": None}
            df = core.delta_features(df, core.extract_features(files, **common, **bcfg))
        return df

    def run(self, exp, tag, df, protocol, kind, cands, seed=0, final_trees=None, out=None, **kw):
        t0 = time.time()
        res = core.run_protocol(df, protocol, kind, cands, seed=seed, n_jobs=self.jobs,
                             n_inner=EVAL["inner_folds"], rf_trees=EVAL["rf_inner_trees"],
                             final_trees=final_trees or EVAL["rf_final_trees"], verbose=self.verbose,
                             n_case_folds=EVAL["case_folds"], **kw)
        d = os.path.join(out or self.out, exp)
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, safe(tag))
        res["folds"].to_csv(base + "_folds.csv", index=False)
        res["files"].to_csv(base + "_files.csv", index=False)
        with open(base + "_summary.json", "w") as fh:
            json.dump(res["summary"], fh, indent=2)
        self.log(summary_line(f"[{exp}] {tag}", res["summary"]) + f"  ({time.time() - t0:.0f}s)")
        return res

    @staticmethod
    def nested(kind, bands=None, groups=("stat", "spec"), channels=None):
        return core.candidate_grid(kind, bands or FIXED_BAND_CANDIDATES, groups, channels)

    @staticmethod
    def fixed(kind, bands="hz12"):
        return [core.Candidate(bands, dict(FIXED_LR) if kind == "lr" else dict(FIXED_RF))]

    def rf_dir(self, seed):
        return os.path.join(self.out, f"rf_seed{seed}")

    # ========================================================================== classic
    def main(self, models=("lr",), rf_seeds=None):
        """Table 6-7, Fig. 9-10: file-group CV, LOO-OP, LOSO-speed, LOSO-torque (nested)."""
        df = self.feats()
        for kind in models:
            seeds = (rf_seeds if rf_seeds is not None else EVAL["rf_seeds"]) if kind == "rf" else [0]
            for s in seeds:
                for prot in ("filecv", "loo_op", "loso_speed", "loso_torque"):
                    self.run("main", f"{prot}|{kind}|nested", df, prot, kind, self.nested(kind), seed=s,
                             out=self.rf_dir(s) if kind == "rf" else None)

    def cases(self, models=("lr",), rf_seeds=None):
        """Table 6, Sec. 7.4: leave-fault-configuration-out (LR, RF) and strict protocol (LR)."""
        df = self.feats()
        for kind in models:
            seeds = (rf_seeds if rf_seeds is not None else EVAL["rf_seeds"]) if kind == "rf" else [0]
            for s in seeds:
                self.run("cases", f"case|{kind}|leave-fault-case-out", df, "case", kind, self.nested(kind),
                         seed=s, out=self.rf_dir(s) if kind == "rf" else None)
            if kind == "lr":
                self.run("cases", f"strict|{kind}|unseen OP AND unseen case", df, "strict", kind,
                         self.nested(kind))

    # ========================================================================== analyses
    def diagnostic(self, models=("lr", "rf")):
        """Sec. 7.1, Table 5, Fig. 8. Fixed hyperparameters on purpose (a check of the data);
        RF with the number of trees used for the published table."""
        cfgs = [("manuscript segment+preprocessing", ORIGINAL),
                ("fault interval only", dict(segment="fault", norm="segment", delta=False)),
                ("PRE-fault only (no fault present)", dict(segment="prefault", norm="segment", delta=False)),
                ("POST-fault only (fault removed)", dict(segment="postfault", norm="segment", delta=False)),
                ("delta: fault - own baseline (proposed)", BASE),
                ("CONTROL delta: late pre-fault - baseline", dict(segment="prelate")),
                ("CONTROL late pre-fault not referenced", dict(segment="prelate", delta=False))]
        for name, kw in cfgs:
            df = self.feats(**kw)
            for prot in ("loo_op", "case"):
                for kind in models:
                    self.run("diagnostic", f"{name}|{prot}|{kind}", df, prot, kind, self.fixed(kind),
                             final_trees=EVAL["rf_trees_data_integrity"] if kind == "rf" else None)
        # after fault removal: early and late part (LR, fixed hyperparameters)
        for seg in ("post_early", "post_late"):
            df = self.feats(segment=seg, norm="segment", delta=False)
            for prot in ("loo_op", "case"):
                self.run("diagnostic", f"{seg}|{prot}|lr", df, prot, "lr", self.fixed("lr"))

    def permutation(self):
        """Sec. 7.1: configuration-level permutation test on fault-free (pre-fault) data,
        leave-fault-configuration-out, LR with fixed hyperparameters, record-level mean features."""
        pre = self.feats(segment="prefault", norm="segment", delta=False)
        fc = [c for c in pre.columns if c not in core.META_COLS]
        pre = pre.groupby("file", as_index=False).agg(
            {**{c: "mean" for c in fc},
             **{m: "first" for m in ["cls", "y", "case", "speed", "torque_Nm", "op", "relay_on_s", "relay_off_s"]}})
        pre["win_idx"] = 0; pre["win_start_s"] = 0.05; pre["win_end_s"] = 0.95

        def f1(df):
            r = core.run_protocol(df, "case", "lr", self.fixed("lr"), verbose=False)
            return r["summary"]["pooled_macro_f1"]
        obs = f1(pre)
        cases = pre.drop_duplicates("case")[["case", "y"]].reset_index(drop=True)
        rng = np.random.default_rng(EVAL["permutation_seed"])
        null = []
        for _ in range(EVAL["permutations"]):
            perm = cases.assign(y=rng.permutation(cases["y"].values)).set_index("case")["y"]
            null.append(f1(pre.assign(y=pre["case"].map(perm).values)))
        null = np.array(null)
        p = (np.sum(null >= obs) + 1) / (len(null) + 1)
        d = os.path.join(self.out, "permutation"); os.makedirs(d, exist_ok=True)
        pd.DataFrame({"null_macro_f1": null}).to_csv(os.path.join(d, "null_distribution.csv"), index=False)
        res = {"observed_macro_f1": float(obs), "null_mean": float(null.mean()),
               "null_p95": float(np.percentile(null, 95)), "null_max": float(null.max()), "p_value": float(p),
               "n_permutations": int(len(null))}
        with open(os.path.join(d, "summary.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        self.log(f"[permutation] observed {obs:.3f}; null mean {null.mean():.3f}, 95th pct "
                 f"{np.percentile(null, 95):.3f}; p = {p:.3f}")

    def bands(self):
        """Sec. 7.3: fixed Hz bands vs order-normalised bands (LR)."""
        df = self.feats()
        for prot in ("loso_speed", "loo_op"):
            self.run("bands", f"{prot}|lr|fixed-Hz-bands(nested B)", df, prot, "lr", self.nested("lr"))
            self.run("bands", f"{prot}|lr|order-bands(ord12)", df, prot, "lr", self.nested("lr", bands=["ord12"]))
        dm = self.feats(**ORIGINAL)
        for b in ("hz12", "ord12"):
            self.run("bands", f"loso_speed|lr|manuscript-preproc|{b}", dm, "loso_speed", "lr",
                     self.nested("lr", bands=[b]))

    def features(self):
        """Table 8: feature groups (LR, LOO-OP)."""
        df = self.feats()
        for g in (("stat",), ("spec",), ("stat", "spec")):
            self.run("features", f"loo_op|lr|{'+'.join(g)}", df, "loo_op", "lr", self.nested("lr", groups=g))

    def channels(self):
        """Table 8: channel groups (LR, LOO-OP)."""
        df = self.feats()
        for cs in ("abc", "abc_dq", "paper"):
            self.run("channels", f"loo_op|lr|{cs}", df, "loo_op", "lr", self.nested("lr", channels=CHANNEL_SETS[cs]))

    def channels_ext(self):
        """Table 8: sensitivity analysis with further benchmark signals (LR, LOO-OP)."""
        p, e, o = CHANNEL_SETS["paper"], CHANNEL_SETS["elec14"], CHANNEL_SETS["opd5"]
        df = self.feats(channels=p + e + o)
        for tag, ch in (("paper8", p), ("paper8+elec22", p + e), ("orig27", p + e + o)):
            self.run("channels_ext", f"loo_op|lr|{tag}", df, "loo_op", "lr", self.nested("lr", channels=ch))

    def norm(self):
        """Table 8: normalisation variants (LR, LOO-OP)."""
        variants = [("manuscript: segment z-score (non-causal)", dict(norm="segment", delta=False)),
                    ("window z-score (causal)", dict(norm="window", delta=False)),
                    ("raw units", dict(norm="none", delta=False)),
                    ("raw units - own baseline (proposed, causal)", BASE)]
        for name, kw in variants:
            self.run("norm", f"loo_op|lr|{name}", self.feats(**kw), "loo_op", "lr", self.nested("lr"))

    def bandwidth(self):
        """Table 8 and 10: full band vs signals band-limited like the 5 kHz deep learning inputs."""
        df = self.feats()
        self.run("bandwidth", "loo_op|lr|8 kHz (hz12)", df, "loo_op", "lr", self.nested("lr", bands=["hz12"]))
        dbl = self.feats(band_sets=["hz8_2k5"], band_limit_fs=5000)
        self.run("bandwidth", "loo_op|lr|band-limited 2.5 kHz (all features)", dbl, "loo_op", "lr",
                 self.nested("lr", bands=["hz8_2k5"]))
        self.run("bandwidth", "loo_op|lr|band-limited 2.5 kHz (spectral only)", dbl, "loo_op", "lr",
                 self.nested("lr", bands=["hz8_2k5"], groups=("spec",)))

    def latency(self):
        """Sec. 7.7, Fig. 12: decision time = skip + window + (n - 1) * hop."""
        rows = []
        for win in (0.05, 0.1, 0.2):
            res = self.run("latency", f"loo_op|lr|win={win}s", self.feats(win_s=win), "loo_op", "lr", self.nested("lr"))
            w = res["windows"]
            hop = win * (1 - BASE["overlap"])
            for n in sorted(w["win_idx"].unique()):
                sub = w[w["win_idx"] <= n].assign(case="", speed=0, torque_Nm=0)
                g = core.file_level(sub, sub["p"].values)
                rows.append({"model": "lr", "win_s": win, "n_windows": n + 1,
                             "n_records_with_window": int((w["win_idx"] == n).groupby(w["file"]).any().sum()),
                             "decision_time_after_relay_s": round(BASE["skip"] + win + n * hop, 3),
                             "macro_f1": core.macro_f1(g["y"], g["pred"])})
        pd.DataFrame(rows).to_csv(os.path.join(self.out, "latency", "latency_curve.csv"), index=False)

    def noise(self):
        """Sec. 7.7: trained on clean records, tested with white noise (LR, LOO-OP)."""
        df = self.feats()
        for snr in (None, 40, 30, 20, 10):
            te = df if snr is None else self.feats(noise_snr_db=snr)
            self.run("noise", f"loo_op|lr|test SNR={snr or 'clean'} dB", df, "loo_op", "lr", self.nested("lr"),
                     test_df=te)

    def importance(self, models=("lr", "rf")):
        """Sec. 7.6, Fig. 11: grouped permutation importance, LOO-OP, fixed hyperparameters."""
        exp = "importance"
        os.makedirs(os.path.join(self.out, exp), exist_ok=True)
        df = self.feats()
        cols = core.feature_columns(df, "hz12")
        chans = list(dict.fromkeys(c.split("|")[0] for c in cols))
        fam = {"statistical": lambda c: c.split("|")[1] == "stat",
               "band ratio": lambda c: c.split("|")[2].startswith("r"),
               "log band ratio": lambda c: c.split("|")[2].startswith("lr"),
               "total energy + centroid": lambda c: c.split("|")[2] in ("E_total", "centroid")}
        groups = {**{f"channel:{ch}": [c for c in cols if c.startswith(ch + "|")] for ch in chans},
                  **{f"family:{k}": [c for c in cols if f(c)] for k, f in fam.items()}}
        rng = np.random.default_rng(EVAL["seed"])
        rows = []
        files = df.drop_duplicates("file")[["file", "y", "case", "op", "speed", "torque_Nm"]].reset_index(drop=True)
        for kind in models:
            for name, m_tr, m_te, _ in core.outer_folds(files, "loo_op", EVAL["seed"]):
                tr = df[df["file"].isin(set(files[m_tr]["file"]))]
                te = df[df["file"].isin(set(files[m_te]["file"]))].reset_index(drop=True)
                m = make_model(kind, dict(FIXED_LR) if kind == "lr" else dict(FIXED_RF), EVAL["seed"], self.jobs,
                               EVAL["rf_trees_importance"])
                m.fit(tr[cols].values, tr["y"].values)
                X = te[cols].values
                g0 = core.file_level(te, m.predict_proba(X)[:, 1]); f0 = core.macro_f1(g0["y"], g0["pred"])
                for gname, gcols in groups.items():
                    idx = [cols.index(c) for c in gcols]
                    drops = []
                    for _ in range(EVAL["importance_repeats"]):
                        Xp = X.copy(); perm = rng.permutation(len(X))
                        Xp[:, idx] = X[perm][:, idx]
                        g = core.file_level(te, m.predict_proba(Xp)[:, 1])
                        drops.append(f0 - core.macro_f1(g["y"], g["pred"]))
                    rows.append({"model": kind, "fold": name, "group": gname, "n_features": len(gcols),
                                 "f1_drop": float(np.mean(drops))})
        r = pd.DataFrame(rows)
        r.to_csv(os.path.join(self.out, exp, "importance_per_fold.csv"), index=False)
        t = r.groupby(["model", "group"])["f1_drop"].agg(["mean", "std"]).round(3).reset_index()
        t.to_csv(os.path.join(self.out, exp, "importance_summary.csv"), index=False)
        self.log(t.sort_values(["model", "mean"], ascending=[True, False]).to_string(index=False))

    def refshift(self):
        """Sec. 7.9: healthy reference taken at a different operating point (controlled sensitivity test;
        the reference comes from a record of the same fault configuration). LR, LOO-OP."""
        exp = "refshift"
        cfg = {**BASE}; cfg.pop("delta")
        common = dict(cache_dir=self.cache, n_jobs=self.jobs, band_sets=list(BAND_SETS), channels=CHANNEL_SETS["paper"])
        fault = core.extract_features(self.files, **common, **cfg)
        base = core.extract_features(self.files, **common, **{**cfg, "segment": "baseline", "hop_s": None})
        matched = core.delta_features(fault, base)
        meta = fault.drop_duplicates("file")[["file", "case", "speed", "torque_Nm"]]
        key = {(r.case, r.speed, round(r.torque_Nm, 1)): r.file for r in meta.itertuples()}
        nb_t = {5.2: 6.4, 6.4: 5.2, 8.0: 6.4}
        nb_s = {1200: 1500, 1500: 1200, 1800: 1500}
        shifts = {"torque shifted (same speed)": lambda s, t: (s, nb_t[t]),
                  "speed shifted (same torque)": lambda s, t: (nb_s[s], t),
                  "speed and torque shifted": lambda s, t: (nb_s[s], nb_t[t])}
        tests = {}
        for name, fn in shifts.items():
            parts = []
            for r in meta.itertuples():
                s2, t2 = fn(r.speed, round(r.torque_Nm, 1))
                parts.append(base[base["file"] == key[(r.case, s2, t2)]].assign(file=r.file))
            tests[name] = core.delta_features(fault, pd.concat(parts, ignore_index=True))
        for blabel, bands in (("fixed Hz bands", None), ("order bands", ["ord12"])):
            c = self.nested("lr", bands=bands)
            self.run(exp, f"loo_op|lr|{blabel}|reference at the same operating point", matched, "loo_op", "lr", c)
            for name, test in tests.items():
                self.run(exp, f"loo_op|lr|{blabel}|reference {name}", matched, "loo_op", "lr", c, test_df=test)

    def phase_a(self):
        """Sec. 7.4: sensitivity analysis restricted to the 20 configurations in phase A (LR, nested)."""
        df = self.feats()
        dA = df[~df["case"].isin(PHASE_BC_CASES)].reset_index(drop=True)
        for prot in ("loo_op", "case"):
            self.run("phase_a", f"{prot}|lr|nested|phaseA", dA, prot, "lr", self.nested("lr"))

    def lr_seeds(self):
        """Sec. 5.4: LR results for further random states of the solver (LOO-OP, nested)."""
        df = self.feats()
        for s in (1, 2, 3, 4):
            self.run("lr_seeds", f"loo_op|lr|nested|seed={s}", df, "loo_op", "lr", self.nested("lr"), seed=s)


CLASSIC = ["main", "cases"]
ANALYSES = ["diagnostic", "permutation", "bands", "features", "channels", "channels_ext", "norm", "bandwidth",
            "latency", "noise", "importance", "refshift", "phase_a", "lr_seeds"]
