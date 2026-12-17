"""Cross-subject Euclidean Alignment and split conformal abstention for EEG fatigue."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_fatigue.evaluation import EvaluationResult, evaluate_models
from eeg_fatigue.features import extract_features, feature_columns
from eeg_fatigue.models import EvaluationConfig
from eeg_fatigue.synthetic import CHANNEL_NAMES, EpochDataset

DEFAULT_ALPHAS = tuple(np.round(np.linspace(0.05, 0.35, 13), 4).tolist())


def generate_domain_shifted_dataset(
    n_subjects: int = 12,
    epochs_per_class: int = 60,
    sampling_rate_hz: float = 128.0,
    epoch_duration_s: float = 3.0,
    random_seed: int = 42,
) -> EpochDataset:
    """Generate multi-subject synthetic EEG with strong inter-subject spatial covariance shifts.

    Each subject receives an independent channel-impedance gain profile, a symmetric
    positive-definite volume-conduction mixing matrix, and a spatially localized background
    source so that unaligned cross-subject features suffer realistic covariate shift.
    """
    rng = np.random.default_rng(random_seed)
    n_channels = len(CHANNEL_NAMES)
    n_samples = int(round(sampling_rate_hz * epoch_duration_s))
    time_s = np.arange(n_samples, dtype=float) / sampling_rate_hz

    frontal = np.array([1.3, 1.3, 1.0, 1.0, 0.75, 0.75, 0.55, 0.55])
    posterior = frontal[::-1]
    uniform = np.ones(n_channels)

    epochs: list[NDArray[np.float64]] = []
    labels: list[int] = []
    subjects: list[int] = []
    epoch_ids: list[int] = []
    epoch_id = 0

    for subject in range(n_subjects):
        channel_gains = rng.lognormal(mean=0.0, sigma=0.85, size=n_channels)
        raw_mix = rng.normal(0.0, 0.4, size=(n_channels, n_channels))
        sym_mix = 0.5 * (raw_mix + raw_mix.T)
        eigvals, eigvecs = np.linalg.eigh(sym_mix)
        spatial_corr = (eigvecs * np.exp(0.65 * eigvals)) @ eigvecs.T
        mixing = np.diag(channel_gains) @ spatial_corr

        bg_direction = rng.normal(0.0, 1.0, size=n_channels)
        bg_direction /= np.linalg.norm(bg_direction)
        bg_freq = float(rng.uniform(4.5, 24.0))
        bg_amp = float(rng.uniform(8.0, 18.0))
        subject_freq_shift = float(rng.normal(0.0, 0.35))

        for label in (0, 1):
            for _ in range(epochs_per_class):
                if label == 0:
                    theta_uv = max(1.0, float(rng.normal(4.8, 1.9)))
                    alpha_uv = max(1.0, float(rng.normal(8.0, 2.0)))
                    beta_uv = max(1.0, float(rng.normal(6.6, 1.9)))
                else:
                    theta_uv = max(1.0, float(rng.normal(7.6, 2.1)))
                    alpha_uv = max(1.0, float(rng.normal(9.0, 2.2)))
                    beta_uv = max(1.0, float(rng.normal(4.2, 1.7)))

                signal = np.zeros((n_channels, n_samples), dtype=np.float64)
                for center_hz, amp_uv, weights in (
                    (6.0 + subject_freq_shift, theta_uv, frontal),
                    (10.0, alpha_uv, posterior),
                    (20.0, beta_uv, uniform),
                ):
                    freq = center_hz + float(rng.normal(0.0, 0.4))
                    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
                    signal += (
                        amp_uv
                        * 1e-6
                        * weights[:, None]
                        * np.sin(2.0 * np.pi * freq * time_s[None, :] + phases)
                    )

                bg_phase = float(rng.uniform(0.0, 2.0 * np.pi))
                bg_carrier = np.sin(
                    2.0 * np.pi * (bg_freq + float(rng.normal(0.0, 0.5))) * time_s + bg_phase
                )
                signal += (bg_amp * 1e-6) * bg_direction[:, None] * bg_carrier[None, :]
                signal += rng.normal(0.0, 4.5e-6, size=signal.shape)

                epochs.append(mixing @ signal)
                labels.append(label)
                subjects.append(subject)
                epoch_ids.append(epoch_id)
                epoch_id += 1

    return EpochDataset(
        data_v=np.stack(epochs),
        labels=np.asarray(labels, dtype=np.int64),
        subjects=np.asarray(subjects, dtype=np.int64),
        epoch_ids=np.asarray(epoch_ids, dtype=np.int64),
        artifact_truth=np.zeros(len(labels), dtype=np.bool_),
        sampling_rate_hz=sampling_rate_hz,
    )


def euclidean_align_subjects(dataset: EpochDataset, reg: float = 1e-6) -> EpochDataset:
    """Unsupervised per-subject Euclidean Alignment (He & Wu, IEEE TBME 2020).

    For each subject independently (without using labels or pooling across subjects),
    computes the mean spatial covariance R_bar and whitens each epoch via R_bar^{-1/2} X.
    """
    aligned = np.empty_like(dataset.data_v, dtype=np.float64)
    n_channels = dataset.data_v.shape[1]
    n_times = dataset.data_v.shape[2]
    eye = np.eye(n_channels, dtype=np.float64)

    for subject in np.unique(dataset.subjects):
        mask = dataset.subjects == subject
        x_subj = dataset.data_v[mask]
        covariances = np.einsum("nct,ndt->ncd", x_subj, x_subj) / float(n_times)
        mean_cov = covariances.mean(axis=0)
        trace_scale = float(np.trace(mean_cov)) / float(n_channels)
        reg_cov = mean_cov + reg * max(trace_scale, 1e-30) * eye
        eigvals, eigvecs = np.linalg.eigh(reg_cov)
        inv_sqrt = (eigvecs * (1.0 / np.sqrt(np.maximum(eigvals, 1e-30)))) @ eigvecs.T
        aligned[mask] = np.einsum("cd,ndt->nct", inv_sqrt, x_subj)

    return EpochDataset(
        data_v=aligned,
        labels=dataset.labels,
        subjects=dataset.subjects,
        epoch_ids=dataset.epoch_ids,
        artifact_truth=dataset.artifact_truth,
        sampling_rate_hz=dataset.sampling_rate_hz,
        channel_names=dataset.channel_names,
    )


def _as_binary_probs(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim == 1:
        p1 = np.clip(probs, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])
    return np.clip(probs, 0.0, 1.0)


@dataclass
class ConformalAbstainer:
    """Split conformal prediction abstention policy for binary fatigue classification."""

    alpha: float = 0.1
    quantile: float = 1.0
    n_calibration: int = 0

    def fit(
        self,
        probabilities: NDArray[np.float64],
        labels: NDArray[np.int64],
        alpha: float | None = None,
    ) -> ConformalAbstainer:
        if alpha is not None:
            self.alpha = float(alpha)
        probs = _as_binary_probs(probabilities)
        y = np.asarray(labels, dtype=np.int64)
        n = len(y)
        scores = 1.0 - probs[np.arange(n), y]
        sorted_scores = np.sort(scores)
        rank = math.ceil((n + 1) * (1.0 - self.alpha))
        if rank > n:
            self.quantile = 1.0
        elif rank <= 0:
            self.quantile = 0.0
        else:
            self.quantile = float(sorted_scores[rank - 1])
        self.n_calibration = n
        return self

    def predict_sets(self, probabilities: NDArray[np.float64]) -> NDArray[np.bool_]:
        probs = _as_binary_probs(probabilities)
        return (1.0 - probs) <= (self.quantile + 1e-12)

    def predict_decisions(self, probabilities: NDArray[np.float64]) -> list[str]:
        pred_sets = self.predict_sets(probabilities)
        decisions: list[str] = []
        for row in pred_sets:
            if row[0] and not row[1]:
                decisions.append("ALERT")
            elif row[1] and not row[0]:
                decisions.append("DROWSY")
            else:
                decisions.append("UNCERTAIN")
        return decisions

    def evaluate(
        self,
        probabilities: NDArray[np.float64],
        labels: NDArray[np.int64],
    ) -> dict[str, float]:
        probs = _as_binary_probs(probabilities)
        y = np.asarray(labels, dtype=np.int64)
        pred_sets = self.predict_sets(probs)
        set_sizes = pred_sets.sum(axis=1)
        covered = pred_sets[np.arange(len(y)), y]

        singleton_mask = set_sizes == 1
        base_preds = (probs[:, 1] >= 0.5).astype(np.int64)
        base_acc = float(np.mean(base_preds == y))

        if np.any(singleton_mask):
            singleton_preds = pred_sets[singleton_mask, 1].astype(np.int64)
            singleton_y = y[singleton_mask]
            sel_acc = float(np.mean(singleton_preds == singleton_y))
            if np.unique(singleton_y).size == 2:
                sel_bal_acc = float(balanced_accuracy_score(singleton_y, singleton_preds))
            else:
                sel_bal_acc = sel_acc
        else:
            sel_acc = float("nan")
            sel_bal_acc = float("nan")

        return {
            "alpha": self.alpha,
            "target_coverage": 1.0 - self.alpha,
            "quantile": self.quantile,
            "empirical_coverage": float(np.mean(covered)),
            "selective_coverage": float(np.mean(singleton_mask)),
            "abstention_rate": float(1.0 - np.mean(singleton_mask)),
            "ambiguous_rate": float(np.mean(set_sizes == 2)),
            "empty_rate": float(np.mean(set_sizes == 0)),
            "selective_accuracy": sel_acc,
            "selective_balanced_accuracy": sel_bal_acc,
            "base_accuracy": base_acc,
        }


def evaluate_conformal_loso(
    features: pd.DataFrame,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    cal_fraction: float = 0.25,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Run strict out-of-subject split conformal prediction across LOSO folds.

    Within each outer fold (one held-out test subject), the remaining subjects are partitioned
    into disjoint proper-training subjects and calibration subjects so that neither the
    classifier nor the conformal quantile ever sees test-subject data.
    """
    columns = feature_columns(features)
    x = features[columns].to_numpy()
    y = features["label"].to_numpy(dtype=np.int64)
    groups = features["subject"].to_numpy(dtype=np.int64)

    base_estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=random_seed),
    )
    splitter = LeaveOneGroupOut()
    rng = np.random.default_rng(random_seed)

    fold_records: dict[float, list[tuple[NDArray[np.bool_], NDArray[np.int64]]]] = {
        float(a): [] for a in alphas
    }
    base_correct: list[NDArray[np.bool_]] = []

    for train_idx, test_idx in splitter.split(x, y, groups):
        train_subjects = np.unique(groups[train_idx])
        n_cal = max(2, int(round(len(train_subjects) * cal_fraction)))
        perm = rng.permutation(train_subjects)
        cal_subjects = set(perm[:n_cal].tolist())

        cal_mask = np.isin(groups[train_idx], list(cal_subjects))
        proper_idx = train_idx[~cal_mask]
        cal_idx = train_idx[cal_mask]

        fitted = clone(base_estimator).fit(x[proper_idx], y[proper_idx])
        cal_probs = fitted.predict_proba(x[cal_idx])
        test_probs = fitted.predict_proba(x[test_idx])
        test_y = y[test_idx]
        base_correct.append((test_probs[:, 1] >= 0.5).astype(np.int64) == test_y)

        for alpha in alphas:
            abstainer = ConformalAbstainer(alpha=float(alpha)).fit(cal_probs, y[cal_idx])
            pred_sets = abstainer.predict_sets(test_probs)
            fold_records[float(alpha)].append((pred_sets, test_y))

    base_accuracy = float(np.mean(np.concatenate(base_correct)))
    rows: list[dict[str, float]] = []
    for alpha in alphas:
        alpha_f = float(alpha)
        all_sets = np.vstack([entry[0] for entry in fold_records[alpha_f]])
        all_y = np.concatenate([entry[1] for entry in fold_records[alpha_f]])
        set_sizes = all_sets.sum(axis=1)
        covered = all_sets[np.arange(len(all_y)), all_y]
        singleton_mask = set_sizes == 1
        if np.any(singleton_mask):
            singleton_preds = all_sets[singleton_mask, 1].astype(np.int64)
            sel_acc = float(np.mean(singleton_preds == all_y[singleton_mask]))
            sel_bal_acc = float(balanced_accuracy_score(all_y[singleton_mask], singleton_preds))
        else:
            sel_acc = float("nan")
            sel_bal_acc = float("nan")

        rows.append(
            {
                "alpha": alpha_f,
                "target_coverage": 1.0 - alpha_f,
                "empirical_coverage": float(np.mean(covered)),
                "selective_coverage": float(np.mean(singleton_mask)),
                "abstention_rate": float(1.0 - np.mean(singleton_mask)),
                "ambiguous_rate": float(np.mean(set_sizes == 2)),
                "empty_rate": float(np.mean(set_sizes == 0)),
                "selective_accuracy": sel_acc,
                "selective_balanced_accuracy": sel_bal_acc,
                "base_accuracy": base_accuracy,
            }
        )
    return pd.DataFrame(rows)


def plot_adaptation_and_conformal(
    unaligned: EvaluationResult,
    aligned: EvaluationResult,
    conformal_curve: pd.DataFrame,
    output_path: str | Path,
    model_name: str = "logistic_regression",
) -> None:
    """Save a 2-panel figure comparing EA domain adaptation and conformal abstention."""
    raw_folds = (
        unaligned.fold_metrics[unaligned.fold_metrics["model"] == model_name]
        .assign(subject=lambda df: df["held_out_subjects"].astype(int))
        .sort_values("subject")
    )
    ea_folds = (
        aligned.fold_metrics[aligned.fold_metrics["model"] == model_name]
        .assign(subject=lambda df: df["held_out_subjects"].astype(int))
        .sort_values("subject")
    )

    subjects = raw_folds["subject"].to_numpy()
    raw_scores = raw_folds["balanced_accuracy"].to_numpy()
    ea_scores = ea_folds["balanced_accuracy"].to_numpy()
    raw_mean = float(raw_scores.mean())
    ea_mean = float(ea_scores.mean())
    delta_pp = 100.0 * (ea_mean - raw_mean)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    width = 0.36
    x = np.arange(len(subjects))
    ax_left.bar(
        x - width / 2,
        raw_scores,
        width,
        color="#7f8c8d",
        alpha=0.85,
        label=f"Unaligned (mean {raw_mean:.3f})",
    )
    ax_left.bar(
        x + width / 2,
        ea_scores,
        width,
        color="#1f77b4",
        alpha=0.9,
        label=f"Euclidean Alignment (mean {ea_mean:.3f}, {delta_pp:+.1f} pp)",
    )
    ax_left.axhline(raw_mean, color="#555555", linestyle="--", linewidth=1.1)
    ax_left.axhline(ea_mean, color="#1f77b4", linestyle="--", linewidth=1.1)
    ax_left.axhline(0.5, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    ax_left.set_xticks(x, [f"S{s}" for s in subjects])
    ax_left.set_ylim(0.45, 1.05)
    ax_left.set_xlabel("Held-out subject (LOSO)")
    ax_left.set_ylabel("Balanced accuracy")
    ax_left.set_title("Per-Subject Euclidean Alignment (Domain-Shifted EEG)")
    ax_left.grid(axis="y", alpha=0.25)
    ax_left.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    alphas = conformal_curve["alpha"].to_numpy()
    ax_right.plot(
        alphas,
        conformal_curve["selective_accuracy"],
        marker="o",
        color="#2ca02c",
        linewidth=2.0,
        label="Selective accuracy (singletons)",
    )
    ax_right.plot(
        alphas,
        conformal_curve["empirical_coverage"],
        marker="s",
        color="#1f77b4",
        linewidth=1.8,
        label="Empirical set coverage",
    )
    ax_right.plot(
        alphas,
        conformal_curve["target_coverage"],
        linestyle="--",
        color="black",
        linewidth=1.2,
        label=r"Target coverage ($1 - \alpha$)",
    )
    ax_right.plot(
        alphas,
        conformal_curve["selective_coverage"],
        marker="^",
        color="#d62728",
        linewidth=1.6,
        linestyle="-.",
        label="Decision coverage (non-abstained)",
    )
    base_acc = float(conformal_curve["base_accuracy"].iloc[0])
    ax_right.axhline(
        base_acc,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.1,
        alpha=0.8,
        label=f"Unselective accuracy ({base_acc:.3f})",
    )
    ax_right.set_xlim(float(alphas.min()) - 0.01, float(alphas.max()) + 0.01)
    ax_right.set_ylim(0.25, 1.03)
    ax_right.set_xlabel(r"Target miscoverage level $\alpha$")
    ax_right.set_ylabel("Accuracy / Coverage")
    ax_right.set_title("Split Conformal Abstention (EA-Aligned LOSO)")
    ax_right.grid(alpha=0.25)
    ax_right.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def run_adaptation_study(
    output_dir: str | Path = "results",
    n_subjects: int = 12,
    epochs_per_class: int = 60,
    random_seed: int = 42,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> dict[str, object]:
    """Run the domain-shifted EA comparison and split conformal abstention sweep."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    raw_dataset = generate_domain_shifted_dataset(
        n_subjects=n_subjects,
        epochs_per_class=epochs_per_class,
        random_seed=random_seed,
    )
    aligned_dataset = euclidean_align_subjects(raw_dataset)

    eval_config = EvaluationConfig(
        strategy="leave_one_subject_out",
        n_splits=min(5, n_subjects),
        random_seed=random_seed,
    )
    raw_features = extract_features(raw_dataset)
    aligned_features = extract_features(aligned_dataset)

    raw_eval = evaluate_models(raw_features, eval_config)
    aligned_eval = evaluate_models(aligned_features, eval_config)
    conformal_df = evaluate_conformal_loso(
        aligned_features,
        alphas=alphas,
        random_seed=random_seed,
    )

    figure_path = output / "domain_adaptation_conformal.png"
    plot_adaptation_and_conformal(raw_eval, aligned_eval, conformal_df, figure_path)

    conformal_csv = output / "conformal_sweep.csv"
    conformal_df.to_csv(conformal_csv, index=False, lineterminator="\n")

    summary: dict[str, object] = {
        "data_source": (
            "deterministic domain-shifted synthetic EEG (spatial mixing + impedance shift)"
        ),
        "n_subjects": n_subjects,
        "epochs_per_subject": 2 * epochs_per_class,
        "total_epochs": int(len(raw_dataset.labels)),
        "unaligned": raw_eval.summary,
        "euclidean_aligned": aligned_eval.summary,
        "conformal_operating_points": [
            {
                key: round(float(row[key]), 4)
                for key in (
                    "alpha",
                    "target_coverage",
                    "empirical_coverage",
                    "selective_coverage",
                    "abstention_rate",
                    "selective_accuracy",
                    "base_accuracy",
                )
            }
            for _, row in conformal_df[
                conformal_df["alpha"].isin([0.05, 0.1, 0.15, 0.2, 0.3])
            ].iterrows()
        ],
        "artifacts": {
            "figure": str(figure_path.as_posix()),
            "conformal_csv": str(conformal_csv.as_posix()),
        },
    }
    summary_path = output / "adaptation_summary.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run cross-subject Euclidean Alignment and split conformal abstention study."
    )
    parser.add_argument(
        "--output", default="results", help="Output directory for figures and JSON."
    )
    parser.add_argument("--n-subjects", type=int, default=12, help="Number of synthetic subjects.")
    parser.add_argument(
        "--epochs-per-class", type=int, default=60, help="Epochs per class per subject."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args(argv)

    summary = run_adaptation_study(
        output_dir=args.output,
        n_subjects=args.n_subjects,
        epochs_per_class=args.epochs_per_class,
        random_seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
