# Stator fault-type classification in a PMSG across operating points

Code for the paper

> H. T. Canseven, E. Şahin Sadık, *Generalising Stator Fault Classification in PMSGs for Wind Energy
> Conversion Systems Across Unseen Operating Points*, Wind Energy (under review).

The pipeline classifies the type of a stator short circuit, inter-turn (IT) or inter-winding (IW), in
the public PMSG-3phase-Dataset, and tests whether the classifier generalises to operating points, speed
and torque levels and fault configurations that were not used for training. One command runs everything,
from the raw `.mat` files to the tables and figures of the paper, and checks the result against the
published numbers:

```
python run.py --stage all --data <folder with the .mat files>
```

## Main results

File-level macro-F1 (mean ± SD over the held-out groups, nested model selection; RF: mean over five seeds).

| Protocol | LR | RF |
|---|---|---|
| File-group cross-validation | 0.977 ± 0.014 | 0.980 ± 0.019 |
| Leave-one-operating-point-out (LOO-OP) | 0.977 ± 0.040 | 0.986 ± 0.020 |
| Leave-one-speed-out | 0.892 ± 0.059 | 0.951 ± 0.046 |
| Leave-one-torque-out | 0.963 ± 0.026 | 0.981 ± 0.012 |
| Leave-fault-configuration-out | 0.953 ± 0.035 | 0.968 ± 0.036 |
| Unseen operating point and configuration (strict) | 0.972 (all records) | – |

The results are limited to fault-type classification within an identified fault interval, on nine discrete
operating points of a single 2.5 kVA laboratory generator; see Section 7.9 of the paper.

## Method in short

| Step | Setting |
|---|---|
| Signals | 8 channels: `Ia, Ib, Ic, Id, Iq, Iq_ref, Action_pi_d, Action_pi_q`; the fault current, the relay signal and the test-bench signals are never used as inputs |
| Fault interval | relay onset + 0.15 s until relay release |
| Windows | 0.1 s, 50 % overlap |
| Features | per channel: 9 statistical descriptors, total spectral energy, spectral centroid, band-energy ratios and their logarithms |
| Baseline referencing | features of each window minus the mean features of the healthy start of the same record (0.05–0.50 s) |
| Models | logistic regression (LR) and random forest (RF); band set and hyperparameters selected by nested, grouped cross-validation |
| Decision | per record, from the mean of the window logits |
| Statistics | cluster bootstrap over the 24 fault configurations (2000 resamples), McNemar test |

All settings are in [`config.yaml`](config.yaml); the defaults are those of the paper.

## Installation

Python 3.11 or newer.

```
conda create -n pmsg python=3.11
conda activate pmsg
pip install -r requirements.txt
```

`torch` is needed only for the deep-learning baselines; a CPU is sufficient.

## Data

PMSG-3phase-Dataset (Tominaga et al., 2025), https://github.com/InnovaPower/MitDev-Eletrica, folder
`PMSG-3phase-Dataset`, DOI [10.5281/zenodo.15741561](https://doi.org/10.5281/zenodo.15741561):
225 records (216 fault records, 9 healthy records), about 1.2 GB.

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/InnovaPower/MitDev-Eletrica.git
cd MitDev-Eletrica
git sparse-checkout set PMSG-3phase-Dataset
```

Give the folder with `--data`, with the environment variable `PMSG_DATA`, or in `config.yaml`
(`data: dir:`). The audit stage compares the files with the checksums of the version used in the paper
([`reference/data_checksums.sha256`](reference/data_checksums.sha256)).

## Running

| Command | What it does | Time (CPU only) |
|---|---|---|
| `python run.py --stage audit` | data check, relay timing, fault currents, recording chronology | < 1 min |
| `python run.py --stage features` | computes and caches all feature matrices | ~5 min |
| `python run.py --stage classic` | main protocols, LR and RF (RF with five seeds) | ~4 h |
| `python run.py --stage analyses` | data integrity, ablations, latency, noise, importance, reference shift, phase A, … | ~70 min |
| `python run.py --stage deep-learning` | 1D-CNN, CNN-BiLSTM, ResNet1D; five seeds | ~17 h |
| `python run.py --stage report` | tables (CSV and LaTeX), confidence intervals, figures | ~15 min |
| `python run.py --stage verify` | comparison with the archived results and with the numbers of the paper | < 1 min |
| `python run.py --stage all --fast` | everything except nested RF and deep learning | ~1.5 h |

Options: `--jobs <cores>`, `--only <experiment>` (e.g. `--stage analyses --only latency noise`),
`--rf-seeds 0 1`, `--dl-seeds 0`, `--resume` (deep learning: continue an interrupted run; every model/seed
run is seeded independently, so this does not change the results), `--log <file>`.
On Windows, `run_windows.bat` (or `run_windows.bat fast`) finds the data and runs everything.

Feature matrices are cached in `results/_feature_cache` (the key is a hash of all settings and of the name,
size and modification time of every record), so later
stages and re-runs do not recompute them. The report stage only reads the saved predictions and can be
run on its own.

## Output

```
results/<experiment>/<protocol>_<model>_<tag>_files.csv     record-level probability and prediction
results/<experiment>/<protocol>_<model>_<tag>_folds.csv     per outer fold: held-out group, selected band set
                                                            and hyperparameters, macro-F1
results/<experiment>/<protocol>_<model>_<tag>_summary.json  fold-mean ± SD and pooled macro-F1, confusion matrix
results/rf_seed<k>/...                                      nested RF, seed k
results/deep_learning/...                                   deep-learning baselines
tables/                                                     tables of the paper, confidence intervals, fold definitions
figures/                                                    Figs. 5–12
VERIFICATION_REPORT.md                                      result of the verify stage
```

[`docs/RESULTS_MAPPING.csv`](docs/RESULTS_MAPPING.csv) lists, for every table, figure and number of the paper,
the stage, the function and the output file it comes from.

## Verification

`python run.py --stage verify` compares every run with the archived run of the same name
(`reference/reference_results.zip`: record-level predictions, folds, selected band sets and hyperparameters,
macro-F1), compares the recomputed confidence intervals with the archived ones, and checks 306 numbers
printed in the paper ([`reference/paper_numbers.yaml`](reference/paper_numbers.yaml)). The result is
**PASSED** (everything checked, nothing differs), **PARTIAL** (nothing differs, but some analyses were not
run, e.g. with `--fast`) or **FAILED** (something differs). A full run on the
computer that produced the published results reproduced all 306 numbers. [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)
describes the fixed settings, the software versions and the differences that can be expected on other
computers.

## Repository layout

```
run.py                  single entry point (stages: audit, features, classic, analyses,
                        deep-learning, report, verify, all)
config.yaml             all settings of the paper
src/core.py             settings, data reading, features and baseline referencing, LR/RF models,
                        evaluation protocols with nested selection and record-level decisions
src/experiments.py      every analysis of the paper
src/deep_learning.py    deep-learning baselines
src/report.py           tables, cluster-bootstrap confidence intervals, figures, verification
reference/              archived results of the published analysis (one zip), numbers of the paper,
                        data checksums
docs/                   reproducibility notes, mapping of results to code
run_windows.bat         one-click run on Windows
```

## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)) and the dataset
(Tominaga et al., 2025, DOI 10.5281/zenodo.15741561).

## Licence

Code: see [`LICENSE`](LICENSE). The dataset has its own licence (see the dataset repository).
