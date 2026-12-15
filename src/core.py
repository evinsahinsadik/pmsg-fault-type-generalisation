"""Core library: settings, data, features, models and evaluation protocols.

Everything the analyses need, in the order in which it is used: the settings of config.yaml, reading the
benchmark records, windowing and features with baseline referencing, the classifiers, and the evaluation
protocols with nested model selection and file-level decisions.

Sections:
  Settings     Load config.yaml once and expose the constants used by the library modules.
  Data         Reading the benchmark records: file names, signals, relay timing and analysis intervals.
  Features     Windowing, statistical and spectral-energy features, baseline referencing and feature caching.
  Models       Classifiers and their search spaces (grids are defined in config.yaml).
  Evaluation   Evaluation protocols, nested model selection and file-level aggregation.
"""
from __future__ import annotations

import glob
import hashlib
import itertools
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==================================================================================================
# Settings
# Load config.yaml once and expose the constants used by the library modules.
# ==================================================================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.environ.get("PMSG_CONFIG", os.path.join(ROOT, "config.yaml"))

with open(CONFIG_PATH, encoding="utf-8") as fh:
    CFG = yaml.safe_load(fh)

FS = int(CFG["data"]["fs"])
FORBIDDEN = set(CFG["signals"]["forbidden"])
CHANNEL_SETS = {k: list(v) for k, v in CFG["signals"]["channel_sets"].items()}
SKIP_S = float(CFG["segments"]["skip_s"])
TAIL_S = float(CFG["segments"]["tail_s"])
BASELINE = tuple(float(v) for v in CFG["segments"]["baseline"])
STAT_NAMES = list(CFG["features"]["stat_names"])
BAND_SETS = {k: dict(v) for k, v in CFG["features"]["band_sets"].items()}
FIXED_BAND_CANDIDATES = list(CFG["features"]["nested_band_candidates"])

# model grids, in the order in which they are searched (the order breaks ties)
LR_GRID = [dict(p) for p in CFG["models"]["lr_grid"]]
_rf = CFG["models"]["rf_grid"]
RF_GRID = [{"max_depth": d, "max_features": m, "min_samples_leaf": l}
           for d, m, l in itertools.product(_rf["max_depth"], _rf["max_features"], _rf["min_samples_leaf"])]
FIXED_LR = dict(CFG["models"]["fixed_lr"])
FIXED_RF = dict(CFG["models"]["fixed_rf"])
EVAL = dict(CFG["evaluation"])
DL = dict(CFG["deep_learning"])


def path(key: str) -> str:
    """Absolute path of an output folder from config.yaml (relative paths are relative to the repository)."""
    p = CFG["output"][key]
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def data_dir(override: str | None = None) -> str:
    p = override or os.environ.get("PMSG_DATA") or CFG["data"]["dir"]
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


# ==================================================================================================
# Data
# Reading the benchmark records: file names, signals, relay timing and analysis intervals.
#
# Dataset: PMSG-3phase-Dataset (Tominaga et al., Data in Brief, 2025),
# https://github.com/InnovaPower/MitDev-Eletrica (folder PMSG-3phase-Dataset).
# ==================================================================================================

FNAME_RE = re.compile(
    r"(?:FAULT_(TURNS|WINDINGS)_(D\d+)_(D\d+)_R(\d+)|HEALTHY)_S(\d+)_T(\d+)\.mat$")


def parse_name(fname: str) -> dict:
    m = FNAME_RE.search(os.path.basename(fname))
    if not m:
        raise ValueError(f"Unexpected file name: {fname}")
    cls = m.group(1) or "HEALTHY"
    case = f"{m.group(2)}_{m.group(3)}" if m.group(2) else "HEALTHY"
    speed, torque_tag = int(m.group(5)), int(m.group(6))
    return {
        "file": os.path.basename(fname),
        "cls": cls,
        "y": {"TURNS": 0, "WINDINGS": 1}.get(cls, -1),
        "case": case,
        "speed": speed,
        "torque_Nm": torque_tag / 10.0,  # T52 = 5.2 N.m (confirmed by the measured mechanical torque)
        "op": f"S{speed}_T{torque_tag / 10:.1f}",
    }


def list_files(data_dir: str, include_healthy: bool = False) -> list[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))
    if not include_healthy:
        files = [f for f in files if "HEALTHY" not in os.path.basename(f)]
    return files


def load_record(path: str, channels: list[str]) -> dict:
    need = set(channels) | {"t", "Fault_relay", "Spd"}
    d = loadmat(path, variable_names=sorted(need))
    return {k: np.asarray(d[k], dtype=np.float64).ravel() for k in need}


def relay_times(rec: dict) -> tuple[float, float]:
    on = np.flatnonzero(rec["Fault_relay"] > 0.5)
    return float(rec["t"][on[0]]), float(rec["t"][on[-1]])


def segment_bounds(rec: dict, mode: str, skip: float = SKIP_S, tail: float = TAIL_S) -> tuple[float, float]:
    """Time interval (s) used for feature extraction.

    fault      : relay onset + skip -> relay release (the fault is present; proposed method)
    baseline   : healthy reference at the start of the same record
    paper      : relay onset + skip -> end of record - tail (segment of the original submission;
                 about 85 % of it lies after the fault has been removed)
    prefault   : 0.05 s -> relay onset - 0.05 s (healthy operation before the fault)
    postfault  : relay release + 0.20 s -> end - tail (after the fault has been removed)
    prelate    : 0.55 s -> relay onset - 0.05 s (later healthy part; fault-free control)
    post_early : 1.60-2.20 s, post_late: 2.30-2.90 s (after fault removal, early / late)
    full       : whole record
    """
    t_end = float(rec["t"][-1])
    on, off = relay_times(rec)
    if mode == "paper":
        return on + skip, t_end - tail
    if mode == "fault":
        return on + skip, off
    if mode == "prefault":
        return 0.05, on - 0.05
    if mode == "postfault":
        return off + 0.20, t_end - tail
    if mode == "full":
        return 0.0, t_end
    if mode == "baseline":
        return BASELINE
    if mode == "prelate":
        return 0.55, on - 0.05
    if mode == "post_early":
        return 1.60, 2.20
    if mode == "post_late":
        return 2.30, 2.90
    raise ValueError(mode)


# ------------------------------------------------------------------------------------------- audit
def record_date(path: str) -> str:
    """Acquisition time stamp stored in the General_Header of a record (e.g. '26 May 2025 16:21:51')."""
    h = loadmat(path, variable_names=["General_Header"])["General_Header"]
    return str(np.asarray(h["Date"][0, 0]).ravel()[0])


def audit(data_dir: str) -> pd.DataFrame:
    """One row per record (healthy records included): class, configuration, operating point, relay
    timing, RMS fault current in the fault interval, measured torque and electrical frequency, the
    fraction of the original segment that contains the fault, the change of the q-axis current reference
    at the end of the fault (last 0.05 s before relay release) relative to the magnitude in the healthy
    reference interval (signed; positive = towards zero, as i_q* is negative in generator operation),
    and the acquisition time stamp."""
    rows = []
    for f in list_files(data_dir, include_healthy=True):
        meta = parse_name(f)
        rec = load_record(f, ["Ifault", "Torq_mec", "Iq_ref"])
        on, off = relay_times(rec)
        i0, i1 = int((on + SKIP_S) * FS), int(off * FS)
        iq_pre = float(rec["Iq_ref"][int(BASELINE[0] * FS):int(BASELINE[1] * FS)].mean())
        iq_end = float(rec["Iq_ref"][int((off - 0.05) * FS):i1].mean())
        s0, s1 = segment_bounds(rec, "paper")
        rows.append({**meta, "relay_on_s": on, "relay_off_s": off, "relay_duration_s": off - on,
                     "record_duration_s": float(rec["t"][-1]),
                     "ifault_rms_A": float(np.sqrt(np.mean(rec["Ifault"][i0:i1] ** 2))),
                     "torq_mec_mean_Nm": float(rec["Torq_mec"].mean()),
                     "f_e_Hz": float(np.abs(rec["Spd"].mean()) / (2 * np.pi)),
                     "original_segment_fault_fraction": max(0.0, min(s1, off) - s0) / (s1 - s0),
                     "iq_ref_change_pct": 100 * (iq_end - iq_pre) / abs(iq_pre),
                     "date": record_date(f)})
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["date"], format="%d %B %Y %H:%M:%S")
    return df


# ==================================================================================================
# Features
# Windowing, statistical and spectral-energy features, baseline referencing and feature caching.
#
# The computations are those of the published analysis and must not be changed: one-sided FFT,
# DC excluded from all spectral quantities, total energy and centroid up to the Nyquist frequency
# (or up to the band-set limit), band ratios relative to the total energy, ln(ratio + 1e-12).
# ==================================================================================================

META_COLS = {"file", "cls", "y", "case", "speed", "torque_Nm", "op", "win_idx", "win_start_s",
             "win_end_s", "relay_on_s", "relay_off_s", "label"}


def _window_starts(s0: float, s1: float, win_s: float, overlap: float) -> tuple[np.ndarray, int]:
    L = int(round(win_s * FS))
    hop = max(1, int(round(L * (1.0 - overlap))))
    i0, i1 = int(np.ceil(s0 * FS)), int(np.floor(s1 * FS))
    return np.arange(i0, i1 - L + 1, hop), L


def _stat_features(W: np.ndarray) -> dict:
    mean = W.mean(1)
    std = W.std(1)
    rms = np.sqrt((W ** 2).mean(1))
    mn, mx = W.min(1), W.max(1)
    with np.errstate(all="ignore"):
        sk = np.nan_to_num(skew(W, axis=1))
        ku = np.nan_to_num(kurtosis(W, axis=1, fisher=False))
        crest = np.nan_to_num(np.abs(W).max(1) / np.where(rms > 0, rms, np.nan))
    return dict(zip(STAT_NAMES, [mean, std, rms, mn, mx, mx - mn, sk, ku, crest]))


def _spectral_features(W: np.ndarray, f_e: np.ndarray, band_sets: list[str]) -> dict:
    """Band-energy ratios normalised by total energy (DC excluded)."""
    L = W.shape[1]
    P = np.abs(np.fft.rfft(W, axis=1)) ** 2
    f = np.fft.rfftfreq(L, 1.0 / FS)
    P1, f1 = P[:, 1:], f[1:]  # drop DC
    cum = np.concatenate([np.zeros((P1.shape[0], 1)), np.cumsum(P1, axis=1)], axis=1)
    rows = np.arange(P1.shape[0])[:, None]
    out = {}
    for bs in band_sets:
        cfg = BAND_SETS[bs]
        edges = np.asarray(cfg["edges"], dtype=float)
        lim = cfg.get("limit")
        keep = f1 <= lim if lim else np.ones_like(f1, dtype=bool)
        e_tot = (P1 * keep).sum(1)
        cent = (P1 * keep * f1).sum(1) / np.maximum(e_tot, 1e-30)
        if cfg["type"] == "hz":
            edges_hz = np.broadcast_to(edges, (P1.shape[0], edges.size))
        else:  # order bands: edges in multiples of the electrical frequency of the window
            edges_hz = edges[None, :] * f_e[:, None]
        idx = np.searchsorted(f1, edges_hz.ravel(), side="left").reshape(edges_hz.shape)
        e_band = cum[rows, idx[:, 1:]] - cum[rows, idx[:, :-1]]
        ratio = e_band / np.maximum(e_tot, 1e-30)[:, None]
        out[f"{bs}|E_total"] = e_tot
        out[f"{bs}|centroid"] = cent
        for k in range(ratio.shape[1]):
            out[f"{bs}|r{k:02d}"] = ratio[:, k]
            out[f"{bs}|lr{k:02d}"] = np.log(ratio[:, k] + 1e-12)
    return out


def band_limit(rec: dict, channels: list[str], fs_low: int) -> dict:
    """Band-limit the model channels in the same way as the deep learning inputs: anti-aliased
    polyphase resampling from 20 kHz to fs_low and back to 20 kHz."""
    down = FS // fs_low
    for ch in channels:
        if ch in rec and ch not in ("Spd", "Fault_relay", "Ifault"):
            x = np.asarray(rec[ch], float)
            rec[ch] = resample_poly(resample_poly(x, 1, down), down, 1)[: x.size]
    return rec


def file_features(path: str, channels: list[str], segment: str, win_s: float, overlap: float,
                  norm: str, band_sets: list[str], skip: float = SKIP_S,
                  noise_snr_db: float | None = None, seed: int = 0, hop_s: float | None = None,
                  band_limit_fs: int | None = None) -> pd.DataFrame:
    bad = FORBIDDEN.intersection(channels)
    if bad:
        raise ValueError(f"Forbidden input channels: {bad}")
    meta = parse_name(path)
    rec = load_record(path, channels)
    if band_limit_fs:
        rec = band_limit(rec, channels, band_limit_fs)
    s0, s1 = segment_bounds(rec, segment, skip=skip)
    if hop_s is not None:
        overlap = 1.0 - hop_s / win_s
    starts, L = _window_starts(s0, s1, win_s, overlap)
    if starts.size == 0:
        raise ValueError(f"{meta['file']}: segment {segment} ({s1 - s0:.3f} s) shorter than window {win_s} s")
    i0, i1 = int(np.ceil(s0 * FS)), int(np.floor(s1 * FS))
    idx = starts[:, None] + np.arange(L)[None, :]
    f_e = np.abs(rec["Spd"][idx].mean(1)) / (2 * np.pi)  # electrical Hz (Spd is electrical rad/s)
    rng = np.random.default_rng(seed + int(hashlib.md5(meta["file"].encode()).hexdigest()[:8], 16) % 10 ** 6)
    feats = {}
    for ch in channels:
        x = rec[ch].copy()
        if noise_snr_db is not None:
            seg = x[i0:i1]
            p_sig = np.mean((seg - seg.mean()) ** 2)
            x = x + rng.normal(0.0, np.sqrt(p_sig / 10 ** (noise_snr_db / 10)), size=x.shape)
        if norm == "segment":  # z-score with statistics of the whole analysed segment (non-causal)
            mu, sd = x[i0:i1].mean(), x[i0:i1].std()
            x = (x - mu) / sd if sd > 0 else x - mu
        elif norm == "baseline":  # z-score with statistics of the healthy reference interval (causal)
            b0, b1 = int(BASELINE[0] * FS), int(BASELINE[1] * FS)
            mu, sd = x[b0:b1].mean(), x[b0:b1].std()
            x = (x - mu) / sd if sd > 0 else x - mu
        W = x[idx]
        if norm == "window":  # z-score with statistics of the window only (causal)
            mu, sd = W.mean(1, keepdims=True), W.std(1, keepdims=True)
            W = (W - mu) / np.where(sd > 0, sd, 1.0)
        elif norm not in ("segment", "baseline", "none"):
            raise ValueError(norm)
        for k, v in _stat_features(W).items():
            feats[f"{ch}|stat|{k}"] = v
        for k, v in _spectral_features(W, f_e, band_sets).items():
            feats[f"{ch}|{k}"] = v
    df = pd.DataFrame(feats)
    for k, v in meta.items():
        df[k] = v
    df["win_idx"] = np.arange(len(df))
    df["win_start_s"] = starts / FS
    df["win_end_s"] = (starts + L) / FS
    df["relay_on_s"], df["relay_off_s"] = relay_times(rec)
    return df


def cache_key(files: list[str], **kw) -> str:
    """Cache key of a feature matrix: settings and, for every record, its name, size and modification time,
    so that a changed data file is never served from the cache."""
    kw = {k: v for k, v in kw.items() if not (k == "band_limit_fs" and v is None)}
    stamp = [[os.path.basename(f), os.stat(f).st_size, os.stat(f).st_mtime_ns] for f in files]
    blob = json.dumps({"files": stamp, **kw}, sort_keys=True, default=str)
    return hashlib.md5(blob.encode()).hexdigest()


def extract_features(files: list[str], cache_dir: str | None = None, n_jobs: int = 2, **kw) -> pd.DataFrame:
    kw = {k: v for k, v in kw.items() if not (k == "band_limit_fs" and v is None)}
    key = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        key = os.path.join(cache_dir, cache_key(files, **kw) + ".pkl")
        if os.path.exists(key):
            return pd.read_pickle(key)
    parts = Parallel(n_jobs=n_jobs)(delayed(file_features)(f, **kw) for f in files)
    df = pd.concat(parts, ignore_index=True)
    if key:
        df.to_pickle(key)
    return df


def delta_features(df_target: pd.DataFrame, df_base: pd.DataFrame) -> pd.DataFrame:
    """Baseline referencing: subtract, file by file, the mean feature vector of the healthy
    reference interval of the same record (Eq. 1)."""
    fcols = [c for c in df_target.columns if c not in META_COLS]
    base = df_base.groupby("file")[fcols].mean()
    out = df_target.copy()
    out[fcols] = df_target[fcols].values - base.loc[df_target["file"]].values
    return out


def feature_columns(df: pd.DataFrame, band_set: str, groups=("stat", "spec"), channels=None) -> list[str]:
    cols = []
    for c in df.columns:
        if c in META_COLS:
            continue
        ch, kind = c.split("|")[0], c.split("|")[1]
        if channels is not None and ch not in channels:
            continue
        if kind == "stat" and "stat" in groups:
            cols.append(c)
        elif kind == band_set and "spec" in groups:
            cols.append(c)
    return cols


# ==================================================================================================
# Models
# Classifiers and their search spaces (grids are defined in config.yaml).
# ==================================================================================================

def make_model(kind: str, params: dict, seed: int = 0, n_jobs: int = 2, rf_trees: int = 300):
    """LR: standard scaler (fitted on the training windows) + liblinear logistic regression.
    RF: random forest with class-balanced bootstrap weights."""
    if kind == "lr":
        return Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(solver="liblinear", class_weight="balanced",
                                                    max_iter=1000, random_state=seed, **params))])
    if kind == "rf":
        return RandomForestClassifier(n_estimators=rf_trees, class_weight="balanced_subsample",
                                      random_state=seed, n_jobs=n_jobs, **params)
    raise ValueError(kind)


# ==================================================================================================
# Evaluation
# Evaluation protocols, nested model selection and file-level aggregation.
#
# Everything that is selected (band set, hyperparameters, scaler) is fitted only on the training
# records of each outer fold; windows of one record never end up in two partitions.
# ==================================================================================================

PROTOCOLS = ("filecv", "loo_op", "loso_speed", "loso_torque", "case", "strict")


def file_level(meta: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Average the window logits of each record and map back with the sigmoid (threshold 0.5)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    d = meta[["file", "y", "case", "op", "speed", "torque_Nm"]].copy()
    d["logit"] = np.log(p / (1 - p))
    g = d.groupby("file", sort=False).agg(y=("y", "first"), case=("case", "first"), op=("op", "first"),
                                          speed=("speed", "first"), torque_Nm=("torque_Nm", "first"),
                                          logit=("logit", "mean"), n_win=("logit", "size")).reset_index()
    g["p"] = 1 / (1 + np.exp(-g["logit"]))
    g["pred"] = (g["p"] >= 0.5).astype(int)
    return g


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0))


def outer_folds(files: pd.DataFrame, protocol: str, seed: int = 0, n_case_folds: int = 6):
    """Yield (fold_name, train_mask, test_mask, inner_group_col) on the record table."""
    if protocol == "filecv":
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(sgk.split(files, files["y"], files["file"])):
            m_tr = np.zeros(len(files), bool); m_tr[tr] = True
            yield f"filecv{k}", m_tr, ~m_tr, "file"
    elif protocol in ("loo_op", "loso_speed", "loso_torque"):
        col = {"loo_op": "op", "loso_speed": "speed", "loso_torque": "torque_Nm"}[protocol]
        for g in sorted(files[col].unique()):
            te = (files[col] == g).values
            yield f"{col}={g}", ~te, te, col if protocol != "loo_op" else "op"
    elif protocol in ("case", "strict"):
        cases = files.drop_duplicates("case")[["case", "y"]]
        sgk = StratifiedGroupKFold(n_splits=n_case_folds, shuffle=True, random_state=seed)
        fold_of = {}
        for k, (_, te) in enumerate(sgk.split(cases, cases["y"], cases["case"])):
            for c in cases["case"].values[te]:
                fold_of[c] = k
        cf = files["case"].map(fold_of).values
        if protocol == "case":
            for k in range(n_case_folds):
                te = cf == k
                yield f"casefold{k}", ~te, te, "case"
        else:  # unseen operating point AND unseen fault configurations; inner CV grouped by operating point
            for g in sorted(files["op"].unique()):
                for k in range(n_case_folds):
                    te = (files["op"].values == g) & (cf == k)
                    tr = (files["op"].values != g) & (cf != k)
                    yield f"op={g}|casefold{k}", tr, te, "op"
    else:
        raise ValueError(protocol)


@dataclass
class Candidate:
    bands: str
    params: dict
    groups: tuple = ("stat", "spec")
    channels: tuple | None = None

    def key(self):
        return json.dumps({"bands": self.bands, "params": self.params, "groups": self.groups,
                           "channels": self.channels}, sort_keys=True, default=str)


def candidate_grid(kind: str, band_sets, groups=("stat", "spec"), channels=None) -> list[Candidate]:
    grid = LR_GRID if kind == "lr" else RF_GRID
    return [Candidate(b, p, tuple(groups), tuple(channels) if channels else None) for b in band_sets for p in grid]


def _score_candidate(df_tr, files_tr, cand, kind, inner_col, n_inner, seed, n_jobs, rf_trees):
    cols = feature_columns(df_tr, cand.bands, cand.groups, cand.channels)
    groups_f = files_tr[inner_col].values
    n_groups = len(np.unique(groups_f))
    n_splits = min(n_inner, n_groups)
    if inner_col == "file":
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(files_tr, files_tr["y"], groups_f)
    else:
        splits = GroupKFold(n_splits=n_splits).split(files_tr, files_tr["y"], groups_f)
    preds = []
    for tr_i, va_i in splits:
        f_tr = set(files_tr["file"].values[tr_i]); f_va = set(files_tr["file"].values[va_i])
        a = df_tr["file"].isin(f_tr).values; b = df_tr["file"].isin(f_va).values
        if len(np.unique(df_tr["y"].values[a])) < 2:
            continue
        m = make_model(kind, cand.params, seed, n_jobs, rf_trees)
        m.fit(df_tr.loc[a, cols].values, df_tr["y"].values[a])
        preds.append(file_level(df_tr.loc[b], m.predict_proba(df_tr.loc[b, cols].values)[:, 1]))
    g = pd.concat(preds)
    return macro_f1(g["y"], g["pred"])


def run_protocol(df: pd.DataFrame, protocol: str, kind: str, candidates: list[Candidate],
                 test_df: pd.DataFrame | None = None, n_inner: int = 4, seed: int = 0,
                 n_jobs: int = 2, rf_trees: int = 300, final_trees: int = 500, verbose: bool = True,
                 n_case_folds: int = 6) -> dict:
    """Nested evaluation. With a single candidate no inner search is done.

    test_df: optional features of the test records computed differently (noise, shifted reference).
    rf_trees: RF trees during the inner search; final_trees: RF trees of the final model.
    """
    test_df = df if test_df is None else test_df
    files = df.drop_duplicates("file")[["file", "y", "case", "op", "speed", "torque_Nm"]].reset_index(drop=True)
    fold_rows, file_preds, win_preds = [], [], []
    for name, m_tr, m_te, inner_col in outer_folds(files, protocol, seed, n_case_folds):
        f_tr, f_te = files[m_tr], files[m_te]
        df_tr = df[df["file"].isin(set(f_tr["file"]))]
        df_te = test_df[test_df["file"].isin(set(f_te["file"]))]
        if len(candidates) == 1:
            best, best_score = candidates[0], np.nan
        else:
            scores = [(_score_candidate(df_tr, f_tr.reset_index(drop=True), c, kind, inner_col,
                                        n_inner, seed, n_jobs, rf_trees), i) for i, c in enumerate(candidates)]
            best_score, bi = max(scores, key=lambda s: (s[0], -s[1]))
            best = candidates[bi]
        cols = feature_columns(df_tr, best.bands, best.groups, best.channels)
        m = make_model(kind, best.params, seed, n_jobs, final_trees)
        m.fit(df_tr[cols].values, df_tr["y"].values)
        p = m.predict_proba(df_te[cols].values)[:, 1]
        wp = df_te[["file", "y", "op", "win_idx", "win_start_s", "win_end_s", "relay_on_s"]].copy()
        wp["p"] = p; wp["fold"] = name
        win_preds.append(wp)
        g = file_level(df_te, p); g["fold"] = name
        file_preds.append(g)
        f1 = macro_f1(g["y"], g["pred"]) if g["y"].nunique() == 2 else np.nan
        fold_rows.append({"fold": name, "n_test_files": len(g), "macro_f1": f1, "inner_f1": best_score,
                          "bands": best.bands, "params": json.dumps(best.params)})
        if verbose:
            print(f"  [{protocol}/{kind}] {name:28s} F1={f1:.3f} bands={best.bands} {best.params}", flush=True)
    folds = pd.DataFrame(fold_rows)
    fp = pd.concat(file_preds, ignore_index=True)
    return {"folds": folds, "files": fp, "windows": pd.concat(win_preds, ignore_index=True),
            "summary": summarize(folds, fp)}


def summarize(folds: pd.DataFrame, fp: pd.DataFrame) -> dict:
    """fold_macro_f1_mean/std: mean and (population) SD over the held-out groups;
    pooled_macro_f1: macro-F1 over all held-out records."""
    cm = confusion_matrix(fp["y"], fp["pred"], labels=[0, 1])
    pr, rc, f1c, _ = precision_recall_fscore_support(fp["y"], fp["pred"], labels=[0, 1], zero_division=0)
    return {
        "fold_macro_f1_mean": float(np.nanmean(folds["macro_f1"])),
        "fold_macro_f1_std": float(np.nanstd(folds["macro_f1"])),
        "pooled_macro_f1": macro_f1(fp["y"], fp["pred"]),
        "confusion_[[IT->IT, IT->IW],[IW->IT, IW->IW]]": cm.tolist(),
        "recall_IT": float(rc[0]), "recall_IW": float(rc[1]),
        "precision_IT": float(pr[0]), "precision_IW": float(pr[1]),
        "band_selection_counts": folds["bands"].value_counts().to_dict(),
    }
