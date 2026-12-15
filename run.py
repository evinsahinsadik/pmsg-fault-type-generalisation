"""Single entry point of the pipeline.

    python run.py --stage all                 # everything (RF with 5 seeds and deep learning: several hours)
    python run.py --stage all --fast          # LR, fixed-hyperparameter RF and reports (no nested RF, no DL)
    python run.py --stage audit               # data audit: timing, fault currents, recording chronology
    python run.py --stage features            # compute and cache all feature matrices
    python run.py --stage classic             # main protocols and fault-configuration protocols
    python run.py --stage analyses            # data integrity, ablations, latency, noise, importance, ...
    python run.py --stage deep-learning       # 1D-CNN, CNN-BiLSTM, ResNet1D (5 and 20 kHz, with reference)
    python run.py --stage report              # tables (CSV + LaTeX), figures, confidence intervals
    python run.py --stage verify              # compare with the archived results and with the paper

Options: --data <folder with the .mat files>, --jobs <CPU cores>, --only <experiment names>,
         --resume (deep learning: continue an interrupted run), --log <file>.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

# scikit-learn >= 1.8 warns on every LogisticRegression(penalty=...) call, and scipy warns when the kurtosis
# of a nearly constant window is computed; the results are unchanged (as in the published runs), the messages
# only flood the log. The setting is inherited by the parallel worker processes.
_QUIET = [("'penalty' was deprecated", FutureWarning), ("Inconsistent values", UserWarning),
          ("Precision loss occurred in moment calculation", RuntimeWarning)]
os.environ["PYTHONWARNINGS"] = ",".join([f"ignore:{m}:{c.__name__}" for m, c in _QUIET] +
                                        ([os.environ["PYTHONWARNINGS"]] if os.environ.get("PYTHONWARNINGS") else []))
for _m, _c in _QUIET:
    warnings.filterwarnings("ignore", message=_m, category=_c)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import core as S  # noqa: E402

STAGES = ["audit", "features", "classic", "analyses", "deep-learning", "report", "verify"]


def check_data(data_dir):
    """Compare the .mat files with the SHA-256 checksums of the version used in the paper."""
    import hashlib
    ref = {}
    with open(os.path.join(S.ROOT, "reference", "data_checksums.sha256"), encoding="utf-8") as fh:
        for line in fh:
            h, name = line.split()
            ref[name.lstrip("*")] = h
    missing, changed = [], []
    for name, h in sorted(ref.items()):
        p = os.path.join(data_dir, name)
        if not os.path.exists(p):
            missing.append(name)
            continue
        with open(p, "rb") as fh:
            if hashlib.sha256(fh.read()).hexdigest() != h:
                changed.append(name)
    print(f"[data] {len(ref) - len(missing) - len(changed)}/{len(ref)} files identical to the version used in the paper"
          + (f"; missing: {len(missing)}" if missing else "") + (f"; different: {changed[:5]}" if changed else ""))
    return not missing and not changed


def stage_audit(a):
    from src.core import audit
    out = os.path.join(S.path("results"), "audit")
    os.makedirs(out, exist_ok=True)
    check_data(S.data_dir(a.data))
    t = audit(S.data_dir(a.data))
    t.to_csv(os.path.join(out, "records.csv"), index=False)
    f = t[t["y"] >= 0].groupby(["cls", "case"])["ifault_rms_A"].agg(["mean", "min", "max"]).round(2)
    f.to_csv(os.path.join(out, "fault_current_by_case.csv"))
    chron = t.groupby("cls")["timestamp"].agg(["min", "max"])
    per_case = t[t["y"] >= 0].groupby("case")["timestamp"].agg(lambda x: (x.max() - x.min()).total_seconds() / 60)
    chron.to_csv(os.path.join(out, "chronology_by_class.csv"))
    per_case.rename("minutes_for_9_operating_points").to_csv(os.path.join(out, "chronology_by_case.csv"))
    iq = (t[t["y"] >= 0].groupby(["cls", "case"])[["ifault_rms_A", "iq_ref_change_pct"]].mean()
          .sort_values("ifault_rms_A").round(2))
    iq.to_csv(os.path.join(out, "iq_ref_change_by_case.csv"))  # Sec. 4.1: reaction of the speed control
    print(chron.to_string())
    print(f"recording time per configuration: {per_case.min():.0f}-{per_case.max():.0f} min")
    print(f"relay held for {t['relay_duration_s'].min():.3f}-{t['relay_duration_s'].max():.3f} s; "
          f"fault fraction of the original segment {t['original_segment_fault_fraction'].mean():.2f}")


def runner(a):
    from src.experiments import Runner
    return Runner(S.data_dir(a.data), S.path("results"), S.path("cache"), jobs=a.jobs, verbose=a.verbose)


def stage_features(a):
    r = runner(a)
    from src.experiments import ORIGINAL
    configs = [{}, ORIGINAL, dict(segment="fault", norm="segment", delta=False),
               dict(segment="prefault", norm="segment", delta=False),
               dict(segment="postfault", norm="segment", delta=False), dict(segment="prelate"),
               dict(segment="prelate", delta=False), dict(segment="post_early", norm="segment", delta=False),
               dict(segment="post_late", norm="segment", delta=False), dict(norm="window", delta=False),
               dict(win_s=0.05), dict(win_s=0.2)] + [dict(noise_snr_db=s) for s in (40, 30, 20, 10)]
    for k, kw in enumerate(configs):
        t0 = time.time()
        df = r.feats(**kw)
        print(f"[features] {k + 1}/{len(configs)} {kw or 'proposed (BASE)'}: {df.shape} ({time.time() - t0:.0f}s)", flush=True)
    r.feats(band_sets=["hz8_2k5"], band_limit_fs=5000)
    p, e, o = (S.CHANNEL_SETS[k] for k in ("paper", "elec14", "opd5"))
    r.feats(channels=p + e + o)
    print("[features] done")


def stage_classic(a):
    r = runner(a)
    models = ("lr",) if a.fast else ("lr", "rf")
    for exp in (a.only or ["main", "cases"]):
        getattr(r, exp)(models=models, rf_seeds=a.rf_seeds)


def stage_analyses(a):
    from src.experiments import ANALYSES
    r = runner(a)
    for exp in (a.only or ANALYSES):
        r.log(f"\n===== {exp} =====")
        getattr(r, exp)()


def stage_deep_learning(a):
    from src import deep_learning as DLM
    out = os.path.join(S.path("results"), "deep_learning")
    os.makedirs(out, exist_ok=True)
    def log(m):
        print(m, flush=True)
        with open(os.path.join(out, "REPORT_DL.txt"), "a", encoding="utf-8") as fh:
            fh.write(m + "\n")

    for fs, ref in ((5000, False), (20000, False), (5000, True)):
        DLM.run(S.data_dir(a.data), out, fs=fs, ref=ref, seeds=a.dl_seeds, log=log, resume=a.resume)


def stage_report(a):
    from src import report
    report.make_all(S.path("results"), S.path("tables"), S.path("figures"), S.data_dir(a.data))


def stage_verify(a):
    from src.report import verify_run
    os.makedirs(S.path("results"), exist_ok=True)  # verify can run before any other stage (result: PARTIAL)
    result = verify_run(S.path("results"), a.reference, os.path.join(S.ROOT, "reference", "paper_numbers.yaml"),
                        os.path.join(S.ROOT, "VERIFICATION_REPORT.md"))
    if result == "FAILED":
        sys.exit(2)  # finished, but something differs (exit code 1 = error)
    if result == "PARTIAL":
        sys.exit(3)  # finished, nothing differs, but not every archived run / paper number was produced


class _Tee:
    """Writes to the console and to a log file."""
    def __init__(self, stream, path, fh=None):
        self.stream, self.fh = stream, fh or open(path, "a", encoding="utf-8")

    def write(self, x):
        self.stream.write(x); self.fh.write(x); self.fh.flush()

    def flush(self):
        self.stream.flush(); self.fh.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all"])
    ap.add_argument("--fast", action="store_true", help="skip nested RF and deep learning")
    ap.add_argument("--data", default=None, help="folder with the .mat files (default: config.yaml)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--only", nargs="*", default=None, help="run only these experiments of a stage")
    ap.add_argument("--rf-seeds", nargs="*", type=int, default=None)
    ap.add_argument("--dl-seeds", nargs="*", type=int, default=None)
    default_ref = os.path.join(S.ROOT, "reference", "reference_results.zip")
    ap.add_argument("--reference", default=default_ref if os.path.exists(default_ref) else None,
                    help="archived results to compare with: zip or folder (default: reference/reference_results.zip)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--log", default=None, help="also write the console output to this file")
    ap.add_argument("--resume", action="store_true",
                    help="deep learning: skip the (model, seed) runs that have already finished")
    a = ap.parse_args()
    if a.log:
        sys.stdout = _Tee(sys.stdout, a.log)
        sys.stderr = _Tee(sys.stderr, a.log, fh=sys.stdout.fh)
    stages = STAGES if a.stage == ["all"] else a.stage
    if a.fast:
        stages = [s for s in stages if s != "deep-learning"]
    for st in stages:
        if st == "verify" and not a.reference and a.stage == ["all"]:
            continue
        t0 = time.time()
        print(f"\n######## stage: {st}", flush=True)
        globals()["stage_" + st.replace("-", "_")](a)
        print(f"######## {st} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
