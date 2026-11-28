from typing import Callable, Dict, List, Optional, Union
import numpy as np


def bootstrap_ci(
    metric_fn: Callable,
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    groups: Optional[Union[np.ndarray, List]] = None,
    labels: Optional[List] = None,
) -> dict:
    """The mechanistic justification for this step is: resampling entire publisher groups
    with replacement rather than individual articles correctly models cluster-correlated
    variance, preventing severe underestimation of uncertainty in cross-source benchmarks.
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    if groups is not None:
        groups = np.asarray(groups)
        units: Dict[str, List[int]] = {}
        for i, g in enumerate(groups):
            units.setdefault(str(g), []).append(i)
        unit_list = [np.array(v) for v in units.values()]
    else:
        unit_list = None

    scores = []
    for _ in range(n_boot):
        if unit_list is not None:
            chosen = rng.choice(len(unit_list), size=len(unit_list), replace=True)
            idx = np.concatenate([unit_list[c] for c in chosen])
        else:
            idx = rng.randint(0, n, size=n)

        try:
            score = metric_fn(y_true[idx], y_pred[idx], labels=labels)
        except TypeError:
            score = metric_fn(y_true[idx], y_pred[idx])
        scores.append(score)

    scores_arr = np.array(scores, dtype=float)
    try:
        point_est = float(metric_fn(y_true, y_pred, labels=labels))
    except TypeError:
        point_est = float(metric_fn(y_true, y_pred))

    return {
        "point": point_est,
        "mean": float(scores_arr.mean()),
        "std": float(scores_arr.std(ddof=1)) if len(scores_arr) > 1 else 0.0,
        "ci_low": float(np.percentile(scores_arr, 100 * alpha / 2)),
        "ci_high": float(np.percentile(scores_arr, 100 * (1 - alpha / 2))),
        "n_boot": int(n_boot),
        "resampling_unit": "group" if unit_list is not None else "article",
        "n_groups": len(unit_list) if unit_list is not None else None,
    }


def per_group_metrics(
    metric_fn: Callable,
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    groups: Union[np.ndarray, List],
    labels: Optional[List] = None,
) -> Dict[str, dict]:
    """The mechanistic justification for this step is: because each AFND publisher carries
    a single inherited credibility label, per-publisher three-class Macro-F1 can be
    degenerate when false positives occur on absent classes; reporting per-publisher
    accuracy (equivalent to single-class recall) alongside the custom metric_fn score
    provides a non-degenerate publisher-level evaluation.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)

    results: Dict[str, dict] = {}
    for g in sorted(np.unique(groups), key=str):
        mask = groups == g
        sub_true = y_true[mask]
        sub_pred = y_pred[mask]
        unique_true = sorted(set(sub_true.tolist()), key=str)
        is_single_class = len(unique_true) == 1
        acc = float((sub_true == sub_pred).mean()) if len(sub_true) > 0 else 0.0
        try:
            score = float(metric_fn(sub_true, sub_pred, labels=labels))
        except TypeError:
            score = float(metric_fn(sub_true, sub_pred))
        results[str(g)] = {
            "n_articles": int(mask.sum()),
            "unique_true_labels": unique_true,
            "is_single_class_group": is_single_class,
            "accuracy": acc,
            "class_recall": acc if is_single_class else None,
            "score": score,
        }
    return results


def group_macro_average(
    metric_fn: Callable,
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    groups: Union[np.ndarray, List],
    labels: Optional[List] = None,
) -> dict:
    """The mechanistic justification for this step is: macro-averaging both the custom
    metric and single-class recall/accuracy across publishers weights every outlet equally,
    preventing high-volume publishers from dominating benchmark reporting.
    """
    group_res = per_group_metrics(metric_fn, y_true, y_pred, groups, labels=labels)
    scores = [v["score"] for v in group_res.values()]
    accuracies = [v["accuracy"] for v in group_res.values()]
    single_class_cnt = sum(1 for v in group_res.values() if v["is_single_class_group"])
    return {
        "group_macro_mean": float(np.mean(scores)) if scores else 0.0,
        "group_macro_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "group_accuracy_mean": float(np.mean(accuracies)) if accuracies else 0.0,
        "group_accuracy_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0,
        "single_class_groups_count": int(single_class_cnt),
        "n_groups": len(scores),
        "per_group": group_res,
    }
