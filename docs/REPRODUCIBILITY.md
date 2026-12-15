# Reproducibility

This file describes what is fixed in the pipeline, how the published results were produced and checked,
and which differences can be expected on another computer.

**Summary.** A full run of this repository (`python run.py --stage all`) on the computer that produced the
published results reproduced all 306 numbers reported in the paper; 148 runs were compared with the
archived predictions: 127 identical, 21 with identical decisions and floating-point differences in the
probabilities (Section 4), none different (Section 6).

## 1. How this repository was made

The analyses of the revised paper were first run with a set of separate scripts. This repository puts the
same code into one pipeline; the original scripts and all their outputs are archived unchanged in a
separate archive. The refactoring changed only the organisation of the code:

* the data, feature, model and evaluation functions were collected in `src/core.py`, the deep-learning
  baselines in `src/deep_learning.py`, and tables, confidence intervals, figures and verification in
  `src/report.py`, without changes to any computation;
* every constant (segments, windows, band edges, channel order, grids, folds, seeds, tree counts,
  bootstrap settings) is read from `config.yaml`, with the values used in the paper;
* every analysis of the paper is one method in `src/experiments.py`; `run.py` runs them in stages;
* tables, confidence intervals and figures are computed only from the saved record-level predictions.

The archived predictions of the published analysis are kept in `reference/reference_results.zip` (same
folder layout as `results/`; Section 5). The `verify` stage compares a new run with them and with the numbers
printed in the paper (`reference/paper_numbers.yaml`).

## 2. Fixed settings

| Item | Value | Where |
|---|---|---|
| Data | PMSG-3phase-Dataset, 225 records, 20 kHz; SHA-256 of every file in `reference/data_checksums.sha256` | `config.yaml: data` |
| Input channels (order) | Ia, Ib, Ic, Id, Iq, Iq_ref, Action_pi_d, Action_pi_q | `signals.channel_sets.paper` |
| Never used as inputs | Ifault, Fault_relay, t, Package_loss, General_Header | `signals.forbidden` |
| Fault interval | relay onset + 0.15 s until relay release | `segments.skip_s` |
| Healthy reference | 0.05–0.50 s of the same record (mean of its window features) | `segments.baseline` |
| Windows | 0.1 s, 50 % overlap | `features.win_s`, `overlap` |
| Spectrum | one-sided `rfft` of each window, DC bin excluded; total energy and centroid up to Nyquist (or the band limit); ratios divided by max(E, 1e-30); log ratios ln(r + 1e-12) | `src/core.py` |
| Band sets (Hz) | B = 4, 6, 8, 12, 16 (nested candidates); B = 8 up to 2.5 kHz and order bands for the additional analyses | `features.band_sets` |
| LR | liblinear, class_weight balanced; grid: l1 C ∈ {0.01, 0.1, 1}, l2 C ∈ {0.01, 0.1, 1, 10, 100} | `models.lr_grid` |
| RF | class_weight balanced_subsample; max_depth ∈ {None, 10}, max_features ∈ {sqrt, 0.3}, min_samples_leaf ∈ {1, 2} | `models.rf_grid` |
| Nested selection | inner 4-fold grouped CV on the training records (grouped by operating point, speed, torque, record or configuration according to the protocol); band set and hyperparameters selected together | `evaluation.inner_folds` |
| RF trees | 200 in the inner search, 500 in the final model of each outer fold; 300 in the data-integrity analysis (Table 5) and in the importance analysis (Fig. 11) | `evaluation.rf_*` |
| Fixed models (Table 5, importance) | LR l1, C = 1; RF max_depth 10, max_features 0.3, min_samples_leaf 2 | `models.fixed_*` |
| Record-level decision | mean of the window logits, threshold 0.5 | `src/core.py:file_level` |
| Folds | file-group CV: StratifiedGroupKFold(5, shuffle, seed); config-out: StratifiedGroupKFold(6, shuffle, seed) on the 24 configurations; strict: every operating point × every configuration fold | `src/core.py:outer_folds` |
| Seeds | LR: seed 0 (seeds 1–4 give identical results, Sec. 5.4). RF: seeds 0–4; seed k is also the seed of the file-group CV and config-out splits of that run, as in the original runs | `evaluation.seed`, `rf_seeds` |
| Fold-mean SD | population SD (ddof = 0) over the outer folds; RF: mean over the five seeds of the fold-mean and of the SD | `src/core.py:summarize`, `src/report.py` |
| Bootstrap | 2000 cluster resamples of the 24 configurations within each class, seed 0, percentile intervals, metric = fold-mean macro-F1 averaged over seeds; paired two-sided p; exact McNemar on seed-averaged predictions | `src/report.py` |
| Permutation test | 200 permutations of the configuration labels, seed 1 | `evaluation.permutation_*` |
| Deep learning | 1D-CNN, CNN-BiLSTM, ResNet1D; 5 and 20 kHz, and 5 kHz with reference; seeds 0–4; lr ∈ {1e-3, 3e-4}, dropout ∈ {0.1, 0.3}; ≤ 60 epochs, patience 12, batch 32, weight decay 1e-4; 2 training operating points for validation | `deep_learning` |

## 3. Software

The published numbers were produced in two environments with the same code:

| | LR analyses, data integrity, ablations, figures | Nested RF (5 seeds), deep learning |
|---|---|---|
| Computer | Linux, 2 cores | Windows PC |
| Python | 3.13.18 | 3.11.18 |
| numpy / scipy / pandas | 2.5.3 / 1.18.1 / 3.0.5 | 2.4.6 / 1.17.1 / 3.1.2 |
| scikit-learn / joblib | 1.9.1 / 1.6.0 | 1.9.1 / 1.6.0 |
| torch | 2.15.0 | 2.15.0 (CPU) |
| matplotlib / pyyaml | 3.11.2 / 6.0.3 | – |

`requirements.txt` pins the PC versions. The source files of the feature, model and validation code
were identical in both environments (MD5).

## 4. Expected differences between computers

* **LR, fixed-hyperparameter RF, folds, features:** deterministic on a given computer. Between computers
  or numpy versions, the features differ in the last digits (Windows PC with numpy 2.4.6 vs Linux with
  numpy 2.5.3: 83 % of the values bit-identical, maximum relative difference 2.5e-11). The LR solver
  (liblinear) stops at a tolerance, so these tiny differences can move the record-level probabilities by
  up to about 0.006, without changing any prediction, fold, selected band set, hyperparameter or macro-F1.
  The verify stage reports such runs as "same decisions (floating-point)" (all decisions and metrics
  identical, probabilities within 0.01) and anything else as "DIFFERENT". On the same computer the runs are
  "identical" (probabilities within 1e-9).
* **Nested RF:** deterministic for a given seed (`random_state`), also with several CPU cores and across
  operating systems: the nested RF, seed 0, LOSO-torque, run on the Linux computer with this
  repository reproduced the archived Windows run exactly (same selected hyperparameters, maximum probability
  difference 2e-16). Other scikit-learn versions may build different trees.
* **Deep learning:** PyTorch training on CPU is seeded, but the results depend on the platform (CPU,
  operating system, PyTorch build, number of threads). Example: 1D-CNN, 5 kHz, seed 0, first LOO-OP fold:
  the archived Windows run gave macro-F1 0.958 (52 epochs), the Linux run 0.917 (55 epochs), with the
  same selected learning rate and dropout. On the same computer, the original script and this repository
  give identical predictions (maximum probability difference 0), so the difference comes from the platform,
  not from the code. A re-run on the computer that produced the archived results is expected to reproduce
  them; elsewhere, the deep-learning rows of the verification report may differ. The verify stage accepts a
  deep-learning run as "within tolerance" when the fold-mean and the pooled macro-F1 differ by at most
  0.005 and reports it as "DIFFERENT" otherwise; this does not affect the classical results.
* **Bootstrap:** deterministic given the predictions (seed 0).

## 5. Reference results and known gaps

`reference/reference_results.zip` contains the record-level predictions (`*_files.csv`: one row per record with
true class, mean window logit, probability, prediction and outer fold), fold tables (`*_folds.csv`: held-out
group, selected band set and hyperparameters, macro-F1) and summaries (`*_summary.json`) of every run reported
in the paper, in the folder layout of `results/` (`main/`, `cases/`, `rf_seed0/`…`rf_seed4/`, `diagnostic/`,
`deep_learning/`, …), together with the interval tables (`ci/`) and the importance, latency and fault-current
tables. The files were copied byte-for-byte from the archive of the original runs; `PROVENANCE.csv` in the zip
lists the original location and the MD5 checksum of every file. LR, fixed-hyperparameter RF and the other
analyses were run on a Linux computer, the nested RF, the deep-learning baselines and the intervals on a
Windows computer. Known gaps:

* The fold table of ResNet1D + reference, seed 4, was not exported (its record-level predictions and
  summary are present). That run is compared on the record-level predictions only.
* The archived interval table (`ci/ci_results.csv` in the zip) was computed when ResNet1D +
  reference had four seeds; `ci_resref.csv` contains the recomputation with five seeds, which is the one
  reported. The difference RF − ResNet1D + reference (not reported in the paper) exists only in the
  four-seed version.
* The post-fault windows (1.60–2.20 s, 2.30–2.90 s) and the permutation test were archived as values in
  the log of the original verification script, not as prediction files; they are checked against the
  numbers in the paper only.
* The deep-learning code of the original submission was not preserved; the deep-learning baselines of
  the revision are a re-implementation (Response 9).
* The result of the original submission (LOO-OP, LR, 0.936 ± 0.036) was obtained with an earlier analysis
  interval (mostly after fault removal) and is not produced by this pipeline; it was checked separately
  from the feature table of the original submission.
* Runs that are not reported in the paper (a two-stage detection test, RF test runs with 300 trees and
  three inner folds, first trial runs, and 2.5 kHz bands computed from full-band signals, which the
  band-limited analysis replaced) are kept only in the archive of the original runs.

## 6. Verification

`python run.py --stage verify` writes `VERIFICATION_REPORT.md` with

1. the comparison of every new run with the archived run of the same analysis (record-level
   probabilities and predictions, fold assignment, selected band set and hyperparameters, fold-mean and
   pooled macro-F1);
2. the comparison of the recomputed bootstrap intervals with the archived interval table;
3. the check of 306 numbers printed in the paper (Tables 2, 5, 6, 7, 8, 10 and the numbers in
   Sections 5.4 and 7.1–7.9) against the new results.

The report starts with the overall result: **PASSED** when every archived run and every paper number was
checked and nothing differs; **PARTIAL** when nothing differs but some archived runs or paper numbers are
missing from the new run (with `--fast`, the nested RF and the deep-learning runs); **FAILED** when a run,
a table or a paper number differs. The exit code of `run.py` is 0, 3 and 2, respectively.

### Second computer (Linux, `--fast`)

| Check | Result |
|---|---|
| Data | 225/225 files identical to `data_checksums.sha256` |
| LR and fixed-hyperparameter RF runs (main protocols, config-out, strict, data integrity incl. controls, bands, feature groups, channels incl. 22 and 27 channels, normalisation, bandwidth incl. band-limited signals, latency, noise, reference shift, phase A, LR seeds 1–4) | 78 of 78 runs identical to the archived runs (record-level probabilities, predictions, folds, selected band sets and hyperparameters) |
| Fault currents, latency curve, grouped permutation importance (per fold) | identical |
| Post-fault windows, permutation test | 0.842 / 0.806 / 0.731; observed 0.708, null mean 0.507, 95th percentile 0.602, p = 0.010 (as archived) |
| Nested RF (spot check: seed 0, LOSO-torque) | identical to the archived run (Windows) |
| Deep learning (spot check: 1D-CNN, 5 kHz, seed 0, two folds) | old and new code identical on the same computer; differs from the Windows run (platform, see Section 4) |
| Tables, confidence intervals and figures recomputed from the archived predictions (incl. nested RF and deep learning) | 300 of the 306 paper numbers reproduced (the other six, post-fault windows and permutation test, have no archived prediction files and are reproduced by the new run, row above); all eight figures pixel-identical to the figures of the paper; 41 of 42 CI rows identical, the remaining one (RF − ResNet1D + reference, not reported) differs because the archived value used four seeds |
| Paper numbers from the new `--fast` run | 249 reproduced, 57 not run (nested RF and deep learning), 0 mismatches; result PARTIAL |

One setting had not been documented in the original scripts and was found by the verification: the grouped
permutation importance (Fig. 11) had been run with RF of 300 trees (as the data-integrity analysis). With
500 trees the RF importances differ slightly (q-axis PI output 0.205 instead of 0.207; band ratios 0.037
instead of 0.043); with 300 trees all 216 per-fold values are identical. `config.yaml` therefore uses 300.

### Full run on the computer that produced the published results (Windows)

`python run.py --stage all` (on this CPU-only computer the nested RF with five seeds took about 4 hours and
the deep-learning baselines about 17 hours); verification result PASSED:

| Check | Result |
|---|---|
| Runs compared with the archived runs | 148: 127 identical, 21 with the same decisions (LR, floating-point differences in the probabilities ≤ 0.006, Section 4), 0 different |
| Nested RF, five seeds, all protocols | 25 of 25 identical |
| Deep learning (3 models × 3 input settings × 5 seeds) | 45 of 45 identical |
| Fixed-hyperparameter RF and LR analyses (data integrity, ablations, latency, noise, reference shift, phase A, LR seeds) | identical or same decisions |
| Fault currents, latency curve, grouped permutation importance | identical |
| Cluster-bootstrap intervals | 41 of 42 identical; the remaining one is the four-seed archived value (Section 5) |
| Numbers printed in the paper | 306 of 306 reproduced; result PASSED |
| Figures | same content as the figures of the paper; pixel differences only from font rendering on Windows |

The deep-learning stage was interrupted once and continued with `--resume`; finished model/seed runs are
independent of each other (checked: a run started alone and after another run gives identical
predictions).
