# EEG Fatigue Monitoring

An EEG signal-processing and fatigue-classification pipeline with subject-grouped cross-validation, robustness and calibration analyses, and a three-state monitoring replay module. The pipeline is tested on synthetic multi-channel EEG and evaluated on a public CC BY 4.0 driving-simulator dataset (11 subjects, 2,022 epochs).

![Accelerated EEG epoch replay](results/streaming/epoch_replay_demo.gif)

## Overview

EEG windows from the same person are strongly correlated, so random window-level splits leak subject identity between train and test sets. Every model in this repository is evaluated at the subject level using `GroupKFold` or leave-one-subject-out (LOSO) cross-validation.

The pipeline covers four stages:

1. **Preprocessing:** Optional peak-to-peak amplitude artifact rejection and 1–40 Hz fourth-order Butterworth band-pass filtering via MNE-Python.
2. **Feature extraction:** Welch PSD estimates yielding 10 channel-agnostic features per epoch — relative delta/theta/alpha/beta band power, theta/beta and (theta+alpha)/beta ratios, spatial dispersion of theta and alpha power, spectral entropy, and RMS amplitude.
3. **Subject-grouped evaluation:** Standardized logistic regression and a fixed random forest compared against a prior-only dummy baseline, logging per-fold metrics and out-of-fold predictions.
4. **Monitoring state machine:** A hysteresis wrapper (`NORMAL`, `DROWSY`, `DATA_FAULT`) with missing-channel median imputation and single-epoch latency benchmarking.

## Quick Start

Install the package and run the synthetic EEG pipeline:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
eeg-fatigue-study --config configs/default.yaml --output results
```

Run lint, unit tests, and an end-to-end synthetic check:

```bash
bash scripts/verify.sh
```

Download the checksum-pinned Figshare v3 dataset (172 MiB, not redistributed in this repo) and run the public-data benchmarks:

```bash
eeg-fatigue-download
bash scripts/verify_figshare.sh
bash scripts/verify_robustness.sh
bash scripts/verify_streaming.sh
```

## Public Dataset Results

The public benchmark uses the [Figshare EEG driver drowsiness dataset v3](data/README.md) (2,022 balanced alert/drowsy three-second epochs at 128 Hz across 30 unnamed channels and 11 subjects, labeled from reaction times in a sustained-attention driving simulator). Because the published subset is already filtered and artifact-processed, the baseline evaluation uses all 2,022 finite samples directly under 11-fold LOSO cross-validation.

| Model | Balanced accuracy | F1 | ROC AUC |
|---|---:|---:|---:|
| Prior-only dummy | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| Logistic regression | 0.635 ± 0.099 | 0.619 ± 0.142 | 0.689 ± 0.109 |
| Random forest | **0.685 ± 0.099** | **0.685 ± 0.119** | **0.767 ± 0.103** |

Scores are unweighted mean ± population standard deviation across the 11 held-out subjects. Individual random-forest balanced accuracy spans 0.559 (subject 7) to 0.882 (subject 9). See [docs/phase2_results.md](docs/phase2_results.md) for per-subject details and comparison notes.

![Leave-one-subject-out performance](results/figshare/subject_performance.png)

## Robustness & Calibration

Keeping the 11-subject LOSO loop as the outer evaluation boundary:

- **Artifact-threshold sensitivity:** Random-forest balanced accuracy stays between 0.678 and 0.685 across no rejection and 1,000 / 500 / 200 µV peak-to-peak thresholds. At 200 µV, more drowsy epochs (103) are dropped than alert epochs (52), so the unrejected balanced subset remains the primary baseline.
- **Feature ablation:** Using all 10 features (0.685 balanced accuracy for random forest) outperforms relative band powers only (0.584), fatigue ratios only (0.567), and the 7-feature spectral core (0.610).
- **Subject-level uncertainty:** Resampling across the 11 subject folds gives a 95% bootstrap interval of [0.629, 0.746] for random forest, with an exact sign-flip `p = 0.00098` against 0.5.
- **Cross-fitted calibration:** Training-fold-only Platt scaling slightly improves mean Brier loss (0.2102 → 0.2092), log loss (0.6150 → 0.6082), and ECE (0.1571 → 0.1445), though individual subject folds vary.
- **Nested hyperparameter tuning:** Selecting logistic-regression `C` via inner 5-fold `GroupKFold` lowers mean LOSO balanced accuracy from 0.635 to 0.619, so fixed `C = 1` is kept.

See [docs/phase3_robustness.md](docs/phase3_robustness.md) for full tables and protocol details.

![Cross-fitted calibration](results/robustness/calibration_curve.png)

## Epoch Replay & Missing-Channel Handling

Out-of-subject random-forest probabilities are fed into a three-state monitor (`NORMAL`, `DROWSY`, `DATA_FAULT`) with configurable hysteresis (default: enter `DROWSY` after 3 consecutive epochs ≥ 0.65, exit after 2 consecutive epochs ≤ 0.35; missing or non-finite inputs immediately trigger `DATA_FAULT`).

To test channel-loss sensitivity, seeded random channel subsets are dropped per epoch and imputed sample-wise with the median of the remaining channels up to 8 missing channels; exceeding 8 missing channels triggers `DATA_FAULT` without inference:

| Missing channels per epoch | Policy | RF balanced accuracy |
|---:|---|---:|
| 0 | no imputation | 0.6853 |
| 1 | median across available channels | 0.6839 |
| 4 | median across available channels | 0.6832 |
| 8 | median across available channels | 0.6709 |
| 16 | `DATA_FAULT` (no prediction) | — |

![Missing-channel robustness](results/streaming/missing_channel_robustness.png)

Across 150 subject-1 epochs (after 5 warm-up calls), single-epoch Welch feature extraction plus random-forest `predict_proba` measured **26.25 ms median**, **27.00 ms p95**, and **57.55 ms max** on an Ubuntu workstation. See [docs/phase4_streaming.md](docs/phase4_streaming.md) for details.

## Cross-Subject Euclidean Alignment & Conformal Abstention

To address inter-subject spatial covariance shifts and emit uncertainty-aware decisions without leaking test labels or pooling across subjects, `src/eeg_fatigue/adaptation.py` implements two additions:

1. **Per-Subject Euclidean Alignment (`euclidean_align_subjects`):** Following He & Wu (IEEE TBME, 2020), each subject's unlabeled epochs are whitened independently by $\bar{R}_s^{-1/2}$, where $\bar{R}_s = \frac{1}{N_s}\sum_i \frac{1}{T} X_{s,i} X_{s,i}^T$ with trace-scaled Tikhonov regularization.
2. **Split Conformal Abstention (`ConformalAbstainer`):** Calibrated strictly on held-out training subjects within each outer LOSO fold using nonconformity scores $s_i = 1 - \hat{p}(y_i \mid x_i)$ and finite-sample quantile $\hat{q}_{1-\alpha}$. Singleton prediction sets emit `ALERT` or `DROWSY`; ambiguous (`|C| = 2`) or empty (`|C| = 0`) sets abstain as `UNCERTAIN`.

Evaluated on a deterministic **domain-shifted synthetic cohort** (12 subjects, 1,440 epochs, per-subject channel-impedance scaling, SPD volume-conduction mixing, and spatially localized background interference) under 12-fold LOSO cross-validation:

| Pipeline | Logistic regression (Bal. Acc / ROC AUC) | Random forest (Bal. Acc / ROC AUC) |
|---|---:|---:|
| Unaligned | 0.780 ± 0.042 / 0.889 | 0.760 ± 0.038 / 0.871 |
| Euclidean Alignment (EA) | **0.819 ± 0.039 / 0.914** | **0.830 ± 0.033 / 0.910** |

Applying split conformal abstention to the EA-aligned LOSO logistic-regression probabilities (unselective accuracy **0.818**):

| Target $\alpha$ | Target coverage ($1 - \alpha$) | Empirical set coverage | Decision coverage | Selective accuracy |
|---:|---:|---:|---:|---:|
| 0.05 | 0.950 | 0.946 | 62.5% | **0.913** |
| 0.10 | 0.900 | 0.901 | 81.0% | **0.878** |
| 0.15 | 0.850 | 0.847 | 93.7% | 0.836 |
| 0.20 | 0.800 | 0.800 | 95.3% | 0.831 |

![Euclidean Alignment and split conformal abstention](results/domain_adaptation_conformal.png)

Reproduce the study and figure:

```bash
PYTHONPATH=src python -m eeg_fatigue.adaptation --output results
```

## Project Layout

```text
configs/          YAML configs for synthetic, Figshare, robustness, and replay runs
data/             Dataset metadata, checksums, and citation notes (raw .mat is gitignored)
docs/             Methodology, per-experiment writeups, and limitations
results/          Compact JSON/CSV summaries and representative figures
scripts/          Shell helpers for verification and reproducing each study
src/eeg_fatigue/  Core package and CLI entry points
tests/            Unit and integration tests
```

## Limitations

- This is a research prototype, not a clinical or safety-critical driver-monitoring system.
- The Figshare dataset is a pre-balanced, reaction-time-labeled simulator subset with 30 unnamed channels, so results reflect cross-subject signal in this subset rather than real-world prevalence or scalp-region biomarkers.
- The published MATLAB file contains independent 3-second epochs rather than a continuous recording, so the replay GIF demonstrates state-machine behavior in published epoch order rather than real-time detection delay.
- Latency numbers cover Python feature extraction and inference only, excluding EEG acquisition, transport, I/O, and OS scheduling.

Full methodology and limitations are documented in [docs/methodology.md](docs/methodology.md) and [docs/limitations.md](docs/limitations.md).

## License

MIT. External datasets retain their original licenses; see [data/README.md](data/README.md) for dataset attribution and required citations, and [CITATION.cff](CITATION.cff) for software citation metadata.
