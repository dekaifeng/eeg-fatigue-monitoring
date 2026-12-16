from dataclasses import replace

import numpy as np

from eeg_fatigue.adaptation import (
    ConformalAbstainer,
    euclidean_align_subjects,
    evaluate_conformal_loso,
    generate_domain_shifted_dataset,
)
from eeg_fatigue.evaluation import evaluate_models
from eeg_fatigue.features import extract_features
from eeg_fatigue.models import EvaluationConfig


def test_euclidean_align_subjects_whitens_covariance_without_leakage():
    dataset = generate_domain_shifted_dataset(n_subjects=4, epochs_per_class=20, random_seed=7)
    aligned = euclidean_align_subjects(dataset, reg=1e-6)

    n_channels = aligned.data_v.shape[1]
    n_times = aligned.data_v.shape[2]
    eye = np.eye(n_channels)
    for subject in np.unique(aligned.subjects):
        x_subj = aligned.data_v[aligned.subjects == subject]
        mean_cov = np.einsum("nct,ndt->ncd", x_subj, x_subj).mean(axis=0) / float(n_times)
        assert np.allclose(mean_cov, eye, atol=5e-3)

    flipped = replace(dataset, labels=1 - dataset.labels)
    aligned_flipped = euclidean_align_subjects(flipped, reg=1e-6)
    assert np.array_equal(aligned.data_v, aligned_flipped.data_v)

    perturbed_data = dataset.data_v.copy()
    perturbed_data[dataset.subjects == 1] *= 5.0
    perturbed = replace(dataset, data_v=perturbed_data)
    aligned_perturbed = euclidean_align_subjects(perturbed, reg=1e-6)
    assert np.array_equal(
        aligned.data_v[dataset.subjects == 0],
        aligned_perturbed.data_v[dataset.subjects == 0],
    )


def test_euclidean_alignment_improves_cross_subject_accuracy_under_spatial_shift():
    raw = generate_domain_shifted_dataset(n_subjects=8, epochs_per_class=40, random_seed=42)
    aligned = euclidean_align_subjects(raw)
    config = EvaluationConfig(strategy="leave_one_subject_out", n_splits=5, random_seed=42)

    raw_result = evaluate_models(extract_features(raw), config)
    aligned_result = evaluate_models(extract_features(aligned), config)

    assert (
        aligned_result.summary["logistic_regression"]["balanced_accuracy_mean"]
        > raw_result.summary["logistic_regression"]["balanced_accuracy_mean"]
    )
    assert (
        aligned_result.summary["random_forest"]["balanced_accuracy_mean"]
        > raw_result.summary["random_forest"]["balanced_accuracy_mean"]
    )


def test_conformal_abstainer_coverage_and_monotonic_tradeoff():
    rng = np.random.default_rng(123)
    n_cal, n_test = 600, 1200

    def _sample_probs_and_labels(n: int):
        logits = rng.normal(0.0, 2.0, size=n)
        probs = 1.0 / (1.0 + np.exp(-logits))
        labels = rng.binomial(1, probs).astype(np.int64)
        return probs, labels

    cal_probs, cal_labels = _sample_probs_and_labels(n_cal)
    test_probs, test_labels = _sample_probs_and_labels(n_test)

    metrics_by_alpha = {}
    for alpha in (0.05, 0.10, 0.15):
        abstainer = ConformalAbstainer(alpha=alpha).fit(cal_probs, cal_labels)
        metrics = abstainer.evaluate(test_probs, test_labels)
        metrics_by_alpha[alpha] = metrics

        assert metrics["empirical_coverage"] >= 1.0 - alpha - 0.03
        decisions = abstainer.predict_decisions(test_probs)
        assert set(decisions).issubset({"ALERT", "DROWSY", "UNCERTAIN"})
        singleton_count = sum(d in {"ALERT", "DROWSY"} for d in decisions)
        assert np.isclose(singleton_count / n_test, metrics["selective_coverage"])

    assert (
        metrics_by_alpha[0.05]["selective_coverage"]
        <= metrics_by_alpha[0.10]["selective_coverage"]
        <= metrics_by_alpha[0.15]["selective_coverage"]
    )
    assert (
        metrics_by_alpha[0.05]["selective_accuracy"]
        >= metrics_by_alpha[0.10]["selective_accuracy"]
        >= metrics_by_alpha[0.15]["selective_accuracy"]
    )


def test_evaluate_conformal_loso_coverage_guarantee():
    raw = generate_domain_shifted_dataset(n_subjects=8, epochs_per_class=30, random_seed=42)
    features = extract_features(euclidean_align_subjects(raw))
    curve = evaluate_conformal_loso(features, alphas=(0.05, 0.10, 0.20), random_seed=42)

    assert list(curve["alpha"]) == [0.05, 0.10, 0.20]
    for _, row in curve.iterrows():
        assert row["empirical_coverage"] >= row["target_coverage"] - 0.04
    assert curve.loc[curve["alpha"] == 0.05, "selective_accuracy"].iloc[0] > (
        curve["base_accuracy"].iloc[0]
    )
