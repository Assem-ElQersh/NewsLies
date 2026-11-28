import argparse
import glob
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)

from src.evaluation.bootstrap import bootstrap_ci, group_macro_average


def _resolve_metric_fn(
    metric: Union[str, Callable],
    target_labels: Optional[List] = None,
) -> Tuple[str, Callable]:
    """Resolve a metric name or callable into (metric_name, callable(y_true, y_pred))."""
    if callable(metric):
        name = getattr(metric, "__name__", "custom_metric")

        def _wrapped(yt, yp):
            try:
                return float(metric(yt, yp, labels=target_labels))
            except TypeError:
                return float(metric(yt, yp))

        return name, _wrapped

    m_name = str(metric).lower().strip()
    if m_name in ("macro_f1", "f1_macro", "f1"):
        return (
            "macro_f1",
            lambda yt, yp: float(
                f1_score(yt, yp, average="macro", labels=target_labels, zero_division=0.0)
            ),
        )
    if m_name in ("weighted_f1", "f1_weighted"):
        return (
            "weighted_f1",
            lambda yt, yp: float(
                f1_score(yt, yp, average="weighted", labels=target_labels, zero_division=0.0)
            ),
        )
    if m_name in ("accuracy", "acc"):
        return ("accuracy", lambda yt, yp: float(accuracy_score(yt, yp)))
    if m_name in ("balanced_accuracy", "bacc"):
        return ("balanced_accuracy", lambda yt, yp: float(balanced_accuracy_score(yt, yp)))
    if m_name == "mcc":
        return ("mcc", lambda yt, yp: float(matthews_corrcoef(yt, yp)))
    raise ValueError(
        f"Unsupported metric '{metric}'. Supported: 'macro_f1', 'weighted_f1', "
        "'accuracy', 'balanced_accuracy', 'mcc', or a callable."
    )


def _compute_paired_cohens_dz(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: Optional[np.ndarray] = None,
) -> float:
    """Compute true paired Cohen's d_z = mean(d) / std(d, ddof=1) over paired units.
    When groups are provided, units are publisher groups (paired group accuracy differences);
    otherwise units are paired article correctness differences.
    """
    if groups is not None:
        unit_diffs = []
        for g in np.unique(groups):
            mask = groups == g
            acc_a = float((y_true[mask] == pred_a[mask]).mean())
            acc_b = float((y_true[mask] == pred_b[mask]).mean())
            unit_diffs.append(acc_a - acc_b)
        diffs = np.array(unit_diffs, dtype=float)
    else:
        corr_a = (y_true == pred_a).astype(float)
        corr_b = (y_true == pred_b).astype(float)
        diffs = corr_a - corr_b

    if len(diffs) <= 1:
        return 0.0
    sd = float(diffs.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(diffs.mean() / sd)


def paired_model_comparison(
    metric_a: Union[str, Callable],
    y_true: Union[np.ndarray, List],
    pred_a: Union[np.ndarray, List],
    pred_b: Union[np.ndarray, List],
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    groups: Optional[Union[np.ndarray, List]] = None,
    target_labels: Optional[List] = None,
) -> dict:
    """The mechanistic justification for this step is: computing the requested metric_a
    dynamically, returning a two-sided bootstrap pseudo-p-value, and separating the
    bootstrap standardized difference (delta / sigma_boot) from true paired Cohen's d_z
    aligns the statistical software with the declared benchmark protocol.
    """
    y_true_arr = np.asarray(y_true)
    pred_a_arr = np.asarray(pred_a)
    pred_b_arr = np.asarray(pred_b)
    n = len(y_true_arr)

    if target_labels is None:
        target_labels = sorted(np.unique(y_true_arr).tolist(), key=str)

    metric_name, metric_fn = _resolve_metric_fn(metric_a, target_labels=target_labels)

    score_a_point = metric_fn(y_true_arr, pred_a_arr)
    score_b_point = metric_fn(y_true_arr, pred_b_arr)
    delta_point = score_a_point - score_b_point

    rng = np.random.RandomState(seed)
    deltas = []

    unit_idx = None
    groups_arr = None
    if groups is not None:
        groups_arr = np.asarray(groups)
        units: Dict[str, List[int]] = {}
        for i, g in enumerate(groups_arr):
            units.setdefault(str(g), []).append(i)
        unit_idx = [np.array(v) for v in units.values()]

    for _ in range(n_boot):
        if unit_idx is not None:
            chosen = rng.choice(len(unit_idx), size=len(unit_idx), replace=True)
            idx = np.concatenate([unit_idx[c] for c in chosen])
        else:
            idx = rng.randint(0, n, size=n)

        sa = metric_fn(y_true_arr[idx], pred_a_arr[idx])
        sb = metric_fn(y_true_arr[idx], pred_b_arr[idx])
        deltas.append(sa - sb)

    deltas_arr = np.array(deltas, dtype=float)
    delta_std = float(deltas_arr.std(ddof=1)) if len(deltas_arr) > 1 else 0.0
    ci_low = float(np.percentile(deltas_arr, 100 * alpha / 2))
    ci_high = float(np.percentile(deltas_arr, 100 * (1 - alpha / 2)))
    crosses_zero = ci_low <= 0 <= ci_high

    # Two-sided bootstrap pseudo-p-value with finite-sample +1 correction
    p_le = (1.0 + float(np.sum(deltas_arr <= 0.0))) / (n_boot + 1.0)
    p_ge = (1.0 + float(np.sum(deltas_arr >= 0.0))) / (n_boot + 1.0)
    p_value = float(min(1.0, 2.0 * min(p_le, p_ge)))

    # Effect sizes:
    # 1. bootstrap_standardized_diff = delta_point / sigma_bootstrap
    # 2. paired_cohens_dz = mean(d_unit) / std(d_unit)
    bootstrap_standardized_diff = float(delta_point / delta_std) if delta_std > 1e-12 else 0.0
    paired_cohens_dz = _compute_paired_cohens_dz(y_true_arr, pred_a_arr, pred_b_arr, groups=groups_arr)

    if abs(delta_point) < 0.005 or crosses_zero:
        interpretation = "No convincing evidence of superiority."
    elif delta_point > 0:
        interpretation = f"Model A outperforms Model B by {delta_point:.3f} {metric_name} (CI excludes zero)."
    else:
        interpretation = f"Model B outperforms Model A by {-delta_point:.3f} {metric_name} (CI excludes zero)."

    return {
        "metric": metric_name,
        "score_a": float(score_a_point),
        "score_b": float(score_b_point),
        "delta_point": float(delta_point),
        "f1_a": float(score_a_point),
        "f1_b": float(score_b_point),
        "delta_macro_f1": float(delta_point),
        "delta_std": delta_std,
        "p_value": p_value,
        "bootstrap_standardized_diff": bootstrap_standardized_diff,
        "paired_cohens_dz": paired_cohens_dz,
        "cohens_d": bootstrap_standardized_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_excludes_zero": not crosses_zero,
        "n_boot": int(n_boot),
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
        "mean": float(scores.mean()) if len(scores) > 0 else 0.0,
        "std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        "min": float(scores.min()) if len(scores) > 0 else 0.0,
        "max": float(scores.max()) if len(scores) > 0 else 0.0,
        "per_seed": results_per_seed,
    }


def bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
) -> Dict[str, Union[float, List[bool], int]]:
    """The mechanistic justification for this step is: applying multiple-comparison
    significance adjustments bounds the family-wise error rate across combinatorial model
    and split comparisons.
    """
    m = len(p_values)
    adjusted_alpha = alpha / max(1, m)
    significant = [bool(p <= adjusted_alpha) for p in p_values]
    return {
        "adjusted_alpha": float(adjusted_alpha),
        "significant": significant,
        "num_hypotheses": m,
    }


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """CLI entry point for `python -m src.evaluation.statistical`."""
    parser = argparse.ArgumentParser(
        description="Run cluster-aware bootstrap CIs, paired comparisons, and Bonferroni corrections."
    )
    parser.add_argument(
        "--predictions_dir",
        default="experiments",
        help="Directory containing *_predictions.npz files.",
    )
    parser.add_argument(
        "--bootstrap_n",
        type=int,
        default=10000,
        help="Number of bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level alpha (default: 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap resampling.",
    )
    parser.add_argument(
        "--metric",
        default="macro_f1",
        help="Evaluation metric name (macro_f1, weighted_f1, accuracy, balanced_accuracy, mcc).",
    )
    parser.add_argument(
        "--output_report",
        default="results/statistical_summary.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args(argv)

    npz_files = sorted(glob.glob(os.path.join(args.predictions_dir, "*_predictions.npz")))
    _, metric_fn = _resolve_metric_fn(args.metric, target_labels=[0, 1, 2])

    model_summaries: Dict[str, Any] = {}
    loaded_runs: List[Dict[str, Any]] = []

    for fpath in npz_files:
        tag = os.path.basename(fpath).replace("_predictions.npz", "")
        data = np.load(fpath, allow_pickle=True)
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        groups = data["groups"] if "groups" in data.files else None
        ci = bootstrap_ci(
            lambda yt, yp, labels=None: f1_score(yt, yp, average="macro", labels=labels or [0, 1, 2], zero_division=0.0),
            y_true,
            y_pred,
            n_boot=args.bootstrap_n,
            alpha=args.alpha,
            seed=args.seed,
            groups=groups,
            labels=[0, 1, 2],
        )
        grp_summary = (
            group_macro_average(metric_fn, y_true, y_pred, groups, labels=[0, 1, 2])
            if groups is not None
            else None
        )
        model_summaries[tag] = {
            "bootstrap_ci": ci,
            "group_summary": grp_summary,
        }
        loaded_runs.append({"tag": tag, "y_true": y_true, "y_pred": y_pred, "groups": groups})

    pairwise: List[Dict[str, Any]] = []
    p_vals: List[float] = []
    for i in range(len(loaded_runs)):
        for j in range(i + 1, len(loaded_runs)):
            ra, rb = loaded_runs[i], loaded_runs[j]
            if len(ra["y_true"]) == len(rb["y_true"]) and np.array_equal(ra["y_true"], rb["y_true"]):
                comp = paired_model_comparison(
                    metric_a=args.metric,
                    y_true=ra["y_true"],
                    pred_a=ra["y_pred"],
                    pred_b=rb["y_pred"],
                    n_boot=args.bootstrap_n,
                    seed=args.seed,
                    alpha=args.alpha,
                    groups=ra["groups"],
                    target_labels=[0, 1, 2],
                )
                comp["model_a"] = ra["tag"]
                comp["model_b"] = rb["tag"]
                pairwise.append(comp)
                p_vals.append(comp["p_value"])

    bonf = bonferroni_correction(p_vals, alpha=args.alpha) if p_vals else None
    if bonf and pairwise:
        for comp, is_sig in zip(pairwise, bonf["significant"]):
            comp["bonferroni_significant"] = is_sig
            comp["bonferroni_adjusted_alpha"] = bonf["adjusted_alpha"]

    summary = {
        "bootstrap_n": args.bootstrap_n,
        "alpha": args.alpha,
        "metric": args.metric,
        "models_evaluated": len(model_summaries),
        "model_summaries": model_summaries,
        "pairwise_comparisons": pairwise,
        "bonferroni": bonf,
    }

    os.makedirs(os.path.dirname(args.output_report) or ".", exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Wrote statistical summary ({len(model_summaries)} runs) to {args.output_report}")
    return summary


if __name__ == "__main__":
    main()
