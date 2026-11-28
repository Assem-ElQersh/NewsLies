import numpy as np
from typing import Dict, List, Optional, Union
from sklearn.metrics import f1_score


def paired_model_comparison(
    metric_a: str,
    y_true: Union[np.ndarray, List],
    pred_a: Union[np.ndarray, List],
    pred_b: Union[np.ndarray, List],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    groups: Optional[Union[np.ndarray, List]] = None,
    target_labels: Optional[List] = None,
) -> dict:
    """The mechanistic justification for this step is: enforcing fixed target label sets
    and explicit zero-division handling during paired bootstrap resampling prevents
    metric distortion when cluster-level resampling omits classes in individual iterations.
    """
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    n = len(y_true)

    if target_labels is None:
        target_labels = sorted(np.unique(y_true), key=str)

    f1_a_point = f1_score(y_true, pred_a, average="macro", labels=target_labels, zero_division=0.0)
    f1_b_point = f1_score(y_true, pred_b, average="macro", labels=target_labels, zero_division=0.0)
    delta_point = f1_a_point - f1_b_point

    rng = np.random.RandomState(seed)
    deltas = []

    unit_idx = None
    if groups is not None:
        groups = np.asarray(groups)
        units = {}
        for i, g in enumerate(groups):
            units.setdefault(g, []).append(i)
        unit_idx = [np.array(v) for v in units.values()]

    for _ in range(n_boot):
        if unit_idx is not None:
            chosen = rng.choice(len(unit_idx), size=len(unit_idx), replace=True)
            idx = np.concatenate([unit_idx[c] for c in chosen])
        else:
            idx = rng.randint(0, n, size=n)

        f1_a = f1_score(y_true[idx], pred_a[idx], average="macro", labels=target_labels, zero_division=0.0)
        f1_b = f1_score(y_true[idx], pred_b[idx], average="macro", labels=target_labels, zero_division=0.0)
        deltas.append(f1_a - f1_b)

    deltas = np.array(deltas, dtype=float)
    delta_std = float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0
    ci_low = float(np.percentile(deltas, 100 * alpha / 2))
    ci_high = float(np.percentile(deltas, 100 * (1 - alpha / 2)))
    crosses_zero = ci_low <= 0 <= ci_high

    # Standardized effect size (Cohen's d of bootstrap delta)
    cohens_d = float(delta_point / delta_std) if delta_std > 1e-12 else 0.0

    if abs(delta_point) < 0.005 or crosses_zero:
        interpretation = "No convincing evidence of superiority."
    elif delta_point > 0:
        interpretation = f"Model A outperforms Model B by {delta_point:.3f} Macro-F1 (CI excludes zero)."
    else:
        interpretation = f"Model B outperforms Model A by {-delta_point:.3f} Macro-F1 (CI excludes zero)."

    return {
        "f1_a": float(f1_a_point),
        "f1_b": float(f1_b_point),
        "delta_macro_f1": float(delta_point),
        "delta_std": delta_std,
        "cohens_d": cohens_d,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_excludes_zero": not crosses_zero,
        "interpretation": interpretation,
        "resampling_unit": "group" if groups is not None else "article",
        "n_groups": len(unit_idx) if unit_idx is not None else None,
    }


def multi_seed_summary(results_per_seed: List[dict]) -> dict:
    """The mechanistic justification for this step is: aggregating performance across
    independent stochastic seeds with explicit variance and range bounds separates true
    architectural gains from random initialization variance.
    """
    scores = np.array([r["macro_f1"] for r in results_per_seed], dtype=float)
    return {
        "n_seeds": len(scores),
        "mean": float(scores.mean()),
        "std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        "min": float(scores.min()),
        "max": float(scores.max()),
        "per_seed": results_per_seed,
    }


def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> Dict[str, Union[float, List[bool]]]:
    """The mechanistic justification for this step is: applying multiple-comparison
    significance adjustments bounds the family-wise error rate across combinatorial model
    and split comparisons.
    """
    m = len(p_values)
    adjusted_alpha = alpha / max(1, m)
    significant = [p <= adjusted_alpha for p in p_values]
    return {
        "adjusted_alpha": float(adjusted_alpha),
        "significant": significant,
        "num_hypotheses": m,
    }
