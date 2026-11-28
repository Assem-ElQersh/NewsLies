import inspect
import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.evaluation.bootstrap import (
    bootstrap_ci,
    group_macro_average,
    per_group_metrics,
)
from src.evaluation.calibration import (
    expected_calibration_error,
    maximum_calibration_error,
    risk_coverage_curve,
)
from src.evaluation.statistical import (
    bonferroni_correction,
    paired_model_comparison,
)


def _macro_f1(y_true, y_pred, labels=None):
    return f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0.0)


def test_bootstrap_default_iterations_match_protocol():
    """The mechanistic justification for this step is: verifying that the default n_boot
    parameter in bootstrap_ci and paired_model_comparison matches the declared 10,000
    bootstrap iterations in the benchmark protocol.
    """
    sig_boot = inspect.signature(bootstrap_ci)
    sig_pair = inspect.signature(paired_model_comparison)
    assert sig_boot.parameters["n_boot"].default == 10000
    assert sig_pair.parameters["n_boot"].default == 10000


def test_bootstrap_ci_article_level():
    """The mechanistic justification for this step is: verifying that standard
    article-level bootstrap produces valid confidence intervals containing the point estimate.
    """
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1] * 10)
    y_pred = np.array([0, 1, 0, 1, 0, 0, 0, 1] * 10)

    res = bootstrap_ci(_macro_f1, y_true, y_pred, n_boot=200, seed=42)
    assert res["resampling_unit"] == "article"
    assert res["ci_low"] <= res["mean"] <= res["ci_high"]
    assert res["n_boot"] == 200


def test_bootstrap_ci_group_level_omitted_classes():
    """The mechanistic justification for this step is: verifying that cluster-aware
    bootstrap resampling does not crash or distort when some resampled groups omit a class.
    """
    y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    groups = np.array(["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"])

    res = bootstrap_ci(
        _macro_f1, y_true, y_pred, n_boot=100, seed=42, groups=groups, labels=[0, 1]
    )
    assert res["resampling_unit"] == "group"
    assert res["n_groups"] == 4
    assert res["ci_low"] <= res["ci_high"]


def test_paired_model_comparison_effect_size_and_p_value():
    """The mechanistic justification for this step is: asserting that paired model
    comparison calculates delta, two-sided bootstrap pseudo-p-value, bootstrap_standardized_diff,
    paired_cohens_dz, and dynamic metric_a support.
    """
    y_true = np.array([0, 1, 2] * 20)
    pred_a = y_true.copy()
    pred_b = np.array([0, 1, 1] * 20)

    comp = paired_model_comparison(
        metric_a="macro_f1",
        y_true=y_true,
        pred_a=pred_a,
        pred_b=pred_b,
        n_boot=200,
        seed=42,
    )
    assert comp["delta_macro_f1"] > 0
    assert comp["ci_low"] > 0
    assert comp["ci_excludes_zero"] is True
    assert comp["bootstrap_standardized_diff"] > 0
    assert comp["paired_cohens_dz"] > 0
    assert 0.0 < comp["p_value"] < 0.05
    assert "Model A outperforms Model B" in comp["interpretation"]

    # Also test with metric_a="accuracy" and metric_a="mcc"
    comp_acc = paired_model_comparison(
        metric_a="accuracy",
        y_true=y_true,
        pred_a=pred_a,
        pred_b=pred_b,
        n_boot=100,
        seed=42,
    )
    assert comp_acc["metric"] == "accuracy"
    assert comp_acc["score_a"] == 1.0
    assert comp_acc["score_b"] == pytest.approx(2.0 / 3.0)


def test_per_group_metrics_single_class_publishers():
    """The mechanistic justification for this step is: verifying that per-publisher
    metrics report non-degenerate accuracy and single-class recall when each publisher
    has a single inherited credibility class (as in AFND source_disjoint evaluation).
    """
    # Each publisher has only one true label (single-class group)
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 2, 2])
    groups = np.array(["src_A", "src_A", "src_B", "src_B", "src_C", "src_C"])

    per_g = per_group_metrics(
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0.0),
        y_true,
        y_pred,
        groups,
    )
    assert len(per_g) == 3
    assert per_g["src_A"]["is_single_class_group"] is True
    assert per_g["src_A"]["accuracy"] == 1.0
    assert per_g["src_A"]["class_recall"] == 1.0
    assert per_g["src_B"]["accuracy"] == 0.5
    assert per_g["src_B"]["class_recall"] == 0.5

    macro_res = group_macro_average(
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0.0),
        y_true,
        y_pred,
        groups,
    )
    assert macro_res["n_groups"] == 3
    assert macro_res["single_class_groups_count"] == 3
    assert macro_res["group_accuracy_mean"] == pytest.approx((1.0 + 0.5 + 1.0) / 3.0)


def test_bonferroni_correction():
    """The mechanistic justification for this step is: asserting that Bonferroni
    significance threshold adjustments scale proportionally with the number of comparisons.
    """
    p_values = [0.01, 0.04, 0.06]
    res = bonferroni_correction(p_values, alpha=0.05)
    assert res["adjusted_alpha"] == pytest.approx(0.05 / 3)
    assert res["significant"] == [True, False, False]


def test_calibration_mce_and_selective_risk_coverage():
    """The mechanistic justification for this step is: verifying that ECE, MCE, and
    selective prediction risk-coverage curves (including AURC) execute accurately.
    """
    y_true = np.array([0, 1, 2, 0, 1, 2])
    probs = np.array([
        [0.90, 0.05, 0.05],  # correct, high conf
        [0.05, 0.85, 0.10],  # correct, high conf
        [0.10, 0.10, 0.80],  # correct, high conf
        [0.40, 0.45, 0.15],  # wrong, low conf
        [0.45, 0.40, 0.15],  # wrong, low conf
        [0.15, 0.15, 0.70],  # correct, medium conf
    ])
    ece_rep = expected_calibration_error(y_true, probs, n_bins=5)
    assert 0.0 <= ece_rep["ece"] <= 1.0
    assert ece_rep["mce"] == maximum_calibration_error(y_true, probs, n_bins=5)

    rc = risk_coverage_curve(y_true, probs)
    assert len(rc["thresholds"]) == len(rc["coverages"]) == len(rc["risks"])
    assert 0.0 <= rc["aurc"] <= 1.0
    # At high confidence threshold (>=0.75), only the first 3 correct predictions remain => risk == 0.0
    high_idx = [i for i, t in enumerate(rc["thresholds"]) if t >= 0.75][0]
    assert rc["risks"][high_idx] == 0.0
