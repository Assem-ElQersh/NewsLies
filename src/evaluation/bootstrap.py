import numpy as np
from typing import Callable, Dict, List, Optional, Union


def bootstrap_ci(
    metric_fn: Callable,
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    n_boot: int = 1000,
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
        units = {}
        for i, g in enumerate(groups):
            units.setdefault(g, []).append(i)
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

        # Call metric_fn safely with labels if accepted
        try:
            score = metric_fn(y_true[idx], y_pred[idx], labels=labels)
        except TypeError:
            score = metric_fn(y_true[idx], y_pred[idx])
        scores.append(score)

    scores = np.array(scores, dtype=float)
    return {
        "mean": float(scores.mean()),
        "std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        "ci_low": float(np.percentile(scores, 100 * alpha / 2)),
        "ci_high": float(np.percentile(scores, 100 * (1 - alpha / 2))),
        "n_boot": n_boot,
        "resampling_unit": "group" if unit_list is not None else "article",
        "n_groups": len(unit_list) if unit_list is not None else None,
    }


def per_group_metrics(
    metric_fn: Callable,
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    groups: Union[np.ndarray, List],
) -> Dict[str, dict]:
    """The mechanistic justification for this step is: evaluating classification metrics
    individually per publisher uncovers extreme publisher sensitivity and identifies
    whether overall macro-F1 is driven by performance on a minority of dominant sources.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)

    results = {}
    for g in np.unique(groups):
        mask = groups == g
        sub_true = y_true[mask]
        sub_pred = y_pred[mask]
        results[str(g)] = {
            "n_articles": int(mask.sum()),
            "score": float(metric_fn(sub_true, sub_pred)),
        }
    return results


def group_macro_average(
    metric_fn: Callable,
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    groups: Union[np.ndarray, List],
) -> dict:
    """The mechanistic justification for this step is: macro-averaging scores across
    publishers rather than pooling articles weights each publisher equally, directly
    preventing high-volume outlets from dominating benchmark reporting.
    """
    group_res = per_group_metrics(metric_fn, y_true, y_pred, groups)
    scores = [v["score"] for v in group_res.values()]
    return {
        "group_macro_mean": float(np.mean(scores)),
        "group_macro_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "n_groups": len(scores),
        "per_group": group_res,
    }
