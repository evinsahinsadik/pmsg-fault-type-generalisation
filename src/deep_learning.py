"""Deep learning baselines (1D-CNN, CNN-BiLSTM, ResNet1D) under the same fault interval, windows,
outer folds and file-level aggregation as the feature-based models (Section 7.8, Tables 9-10).

Model selection inside every outer fold never uses the held-out operating point: two of the
training operating points are used for validation (early stopping and, with the grid, the
learning rate and dropout rate). The final model of a fold is the best-validation checkpoint.
These models were re-implemented for the revision; the code of the original submission was not
preserved.
"""
from __future__ import annotations

import json
import os
import time
from math import gcd

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import resample_poly

from .core import (CHANNEL_SETS, DL, FS, _window_starts, file_level, list_files, load_record, macro_f1,
                   outer_folds, parse_name, segment_bounds, summarize)

ALL_ALLOWED = ["Ia", "Ib", "Ic", "Id", "Iq", "Id_ref", "Iq_ref", "Va", "Vb", "Vc", "Va_ref", "Vb_ref",
               "Vc_ref", "Vd", "Vq", "Vd_conv", "Vq_conv", "Vdc", "Action_pi_d", "Action_pi_q",
               "Torq_ele", "Torq_mec", "Da", "Db", "Dc", "Spd"]  # 26 channels, no Ifault / relay / CAN


# ----------------------------------------------------------------------------- data
def load_windows(files, channels, segment, win_s, overlap, fs_out, ref: bool, skip=0.15):
    up, down = fs_out // gcd(fs_out, FS), FS // gcd(fs_out, FS)
    X, meta = [], []
    for f in files:
        rec = load_record(f, channels)
        s0, s1 = segment_bounds(rec, segment, skip=skip)
        starts, n = _window_starts(s0, s1, win_s, overlap)
        sig = np.stack([rec[c] for c in channels])                        # C x T at 20 kHz
        b0 = int(0.05 * FS)
        for k, st in enumerate(starts):
            w = sig[:, st:st + n]
            if ref:  # same-length healthy window from the start of the same record
                w = np.concatenate([w, sig[:, b0:b0 + n]], axis=0)
            if fs_out != FS:
                w = resample_poly(w, up, down, axis=1)                    # anti-aliased
            X.append(w.astype(np.float32))
            meta.append({**parse_name(f), "win_idx": k})
    return np.stack(X), pd.DataFrame(meta)


# ----------------------------------------------------------------------------- models
class CNN1D(nn.Module):
    def __init__(self, c_in, drop=0.3):
        super().__init__()
        def blk(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.f = nn.Sequential(blk(c_in, 32, 15), blk(32, 64, 9), blk(64, 64, 5), blk(64, 128, 3))
        self.h = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(128, 2))

    def forward(self, x):
        return self.h(self.f(x))


class CNNBiLSTM(nn.Module):
    def __init__(self, c_in, drop=0.3):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c_in, 32, 15, padding=7), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
                               nn.Conv1d(32, 64, 9, padding=4), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4))
        self.rnn = nn.LSTM(64, 48, batch_first=True, bidirectional=True)
        self.h = nn.Sequential(nn.Dropout(drop), nn.Linear(96, 2))

    def forward(self, x):
        z, _ = self.rnn(self.f(x).transpose(1, 2))
        return self.h(z.mean(1))


class ResBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv1d(i, o, 7, stride, 3); self.b1 = nn.BatchNorm1d(o)
        self.c2 = nn.Conv1d(o, o, 5, 1, 2); self.b2 = nn.BatchNorm1d(o)
        self.sk = nn.Sequential() if (i == o and stride == 1) else nn.Sequential(nn.Conv1d(i, o, 1, stride), nn.BatchNorm1d(o))

    def forward(self, x):
        return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + self.sk(x))


class ResNet1D(nn.Module):
    def __init__(self, c_in, drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c_in, 32, 15, 2, 7), nn.BatchNorm1d(32), nn.ReLU())
        self.f = nn.Sequential(ResBlock(32, 32, 1), ResBlock(32, 64, 2), ResBlock(64, 64, 1), ResBlock(64, 96, 2))
        self.h = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(96, 2))

    def forward(self, x):
        return self.h(self.f(self.stem(x)))


MODELS = {"cnn1d": CNN1D, "cnn_bilstm": CNNBiLSTM, "resnet1d": ResNet1D}


# ----------------------------------------------------------------------------- training
def standardise(Xtr, *others):
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def predict(model, X, dev, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(model(torch.from_numpy(X[i:i + bs]).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def train_one(name, Xtr, ytr, Xva, mva, lr, drop, seed, dev, epochs=60, patience=12, bs=32):
    torch.manual_seed(seed); np.random.seed(seed)
    m = MODELS[name](Xtr.shape[1], drop).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=DL["weight_decay"])
    w = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2)), dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(len(Xtr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(m(torch.from_numpy(Xtr[b]).to(dev)), torch.from_numpy(ytr[b]).to(dev))
            loss.backward(); opt.step()
        g = file_level(mva, predict(m, Xva, dev))
        f1 = macro_f1(g["y"], g["pred"])
        if f1 > best + 1e-4:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    return m, best, ep + 1


def run(data_dir: str, out: str, fs: int, ref: bool = False, models=None, seeds=None, grid: bool = True,
        channels: str = "paper", segment: str = "fault", win: float = 0.1, overlap: float = 0.5,
        protocol: str = "loo_op", epochs: int | None = None, max_folds: int = 0, log=print,
        resume: bool = False):
    """Train and evaluate the deep learning baselines; writes <model>_<tag>_seed<k>_{folds,files,summary}.

    resume=True skips every (model, seed) whose summary file already exists. Each run is independent
    (all random generators are re-seeded from its own seed), so skipping finished runs does not change
    the results of the others."""
    models = models or DL["models"]
    seeds = DL["seeds"] if seeds is None else seeds
    epochs = epochs or DL["epochs"]
    tag = f"fs{fs}_{channels}_{segment}_win{win}{'_ref' if ref else ''}"
    done = lambda name, seed: resume and os.path.exists(os.path.join(out, f"{name}_{tag}_seed{seed}_summary.json"))
    if all(done(n, s) for n in models for s in seeds):
        log(f"[DL] {tag}: all runs already finished, skipped")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    chans = ALL_ALLOWED if channels == "all26" else CHANNEL_SETS[channels]
    files = list_files(data_dir)
    t0 = time.time()
    X, meta = load_windows(files, chans, segment, win, overlap, fs, ref)
    y = meta["y"].values.astype(np.int64)
    log(f"windows {X.shape} (channels x samples at {fs} Hz) loaded in {time.time() - t0:.0f}s on {dev}")
    ftab = meta.drop_duplicates("file")[["file", "y", "case", "op", "speed", "torque_Nm"]].reset_index(drop=True)
    g = DL["grid"]
    grid_pts = [(lr, dr) for lr in g["lr"] for dr in g["dropout"]] if grid else [(1e-3, 0.3)]
    os.makedirs(out, exist_ok=True)
    for name in models:
        n_par = sum(p.numel() for p in MODELS[name](X.shape[1]).parameters())
        for seed in seeds:
            if done(name, seed):
                log(f"[DL] {name:10s} {tag} seed{seed}: already finished, skipped")
                continue
            fold_rows, preds = [], []
            for k, (fold, m_tr, m_te, _) in enumerate(outer_folds(ftab, protocol, seed)):
                if max_folds and k >= max_folds:
                    break
                tr_files, te_files = ftab[m_tr], ftab[m_te]
                ops = sorted(tr_files["op"].unique())
                rng = np.random.default_rng(seed + k)
                val_ops = set(rng.choice(ops, size=DL["validation_ops"], replace=False))
                in_tr = meta["file"].isin(set(tr_files[~tr_files["op"].isin(val_ops)]["file"])).values
                in_va = meta["file"].isin(set(tr_files[tr_files["op"].isin(val_ops)]["file"])).values
                in_te = meta["file"].isin(set(te_files["file"])).values
                Xtr, Xva, Xte = standardise(X[in_tr], X[in_va], X[in_te])
                best = None
                for lr, dr in grid_pts:
                    mdl, vf1, ep = train_one(name, Xtr, y[in_tr], Xva, meta[in_va], lr, dr, seed, dev, epochs,
                                             DL["patience"], DL["batch_size"])
                    if best is None or vf1 > best[1]:
                        best = (mdl, vf1, ep, lr, dr)
                mdl, vf1, ep, lr, dr = best
                gfp = file_level(meta[in_te], predict(mdl, Xte, dev)); gfp["fold"] = fold
                preds.append(gfp)
                f1 = macro_f1(gfp["y"], gfp["pred"])
                fold_rows.append({"fold": fold, "macro_f1": f1, "val_f1": vf1, "epochs": ep, "lr": lr,
                                  "dropout": dr, "bands": "-"})
                log(f"  {name} seed{seed} {fold:22s} F1={f1:.3f} (val {vf1:.3f}, {ep} ep, lr {lr}, drop {dr})")
            folds, fp = pd.DataFrame(fold_rows), pd.concat(preds, ignore_index=True)
            s = summarize(folds, fp); s["n_parameters"] = n_par
            s["config"] = {"fs": fs, "ref": ref, "channels": channels, "segment": segment, "win": win,
                           "overlap": overlap, "protocol": protocol, "grid": grid, "epochs": epochs, "seed": seed}
            base = os.path.join(out, f"{name}_{tag}_seed{seed}")
            folds.to_csv(base + "_folds.csv", index=False); fp.to_csv(base + "_files.csv", index=False)
            with open(base + "_summary.json", "w") as fh:
                json.dump(s, fh, indent=2, default=str)
            msg = (f"[DL] {name:10s} {tag} seed{seed}: params {n_par:,} | fold-mean F1 "
                   f"{s['fold_macro_f1_mean']:.3f} \u00b1 {s['fold_macro_f1_std']:.3f} | pooled {s['pooled_macro_f1']:.3f}")
            log(msg)
