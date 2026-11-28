import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.evaluation.bootstrap import (
    bootstrap_ci,
    group_macro_average,
    per_group_metrics,
)
from src.evaluation.statistical import (
    bonferroni_correction,
    paired_model_comparison,
)


def _macro_f1(y_true, y_pred, labels=None):
    return f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0.0)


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
    # 4 groups, where group 0 only has class 0, and group 1 only has class 1
    y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    groups = np.array(["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"])

    res = bootstrap_ci(_macro_f1, y_true, y_pred, n_boot=100, seed=42, groups=groups, labels=[0, 1])
    assert res["resampling_unit"] == "group"
    assert res["n_groups"] == 4
    assert res["ci_low"] <= res["ci_high"]


def test_paired_model_comparison_effect_size():
    """The mechanistic justification for this step is: asserting that paired model
    comparison calculates delta Macro-F1, Cohen's d effect size, and directional interpretation.
    """
    y_true = np.array([0, 1, 2] * 20)
    # Model A is perfect
    pred_a = y_true.copy()
    # Model B makes errors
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
    assert comp["cohens_d"] > 0
    assert "Model A outperforms Model B" in comp["interpretation"]


def test_per_group_metrics_and_group_macro():
    """The mechanistic justification for this step is: verifying that per-publisher
    metrics compute individual scores and publisher-level unweighted averages.
    """
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1, 1, 1])
    groups = np.array(["src_A", "src_A", "src_B", "src_B", "src_C", "src_C"])

    per_g = per_group_metrics(lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0.0), y_true, y_pred, groups)
    assert len(per_g) == 3
    assert per_g["src_A"]["score"] == 1.0

    macro_res = group_macro_average(lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0.0), y_true, y_pred, groups)
    assert macro_res["n_groups"] == 3
    assert 0.0 <= macro_res["group_macro_mean"] <= 1.0


def test_bonferroni_correction():
    """The mechanistic justification for this step is: asserting that Bonferroni
    significance threshold adjustments scale proportionally with the number of comparisons.
    """
    p_values = [0.01, 0.04, 0.06]
    res = bonferroni_correction(p_values, alpha=0.05)
    # Adjusted alpha = 0.05 / 3 = 0.01667
    assert res["adjusted_alpha"] == pytest.approx(0.05 / 3)
    assert res["significant"] == [True, False, False]
