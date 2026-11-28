import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def expected_calibration_error(y_true, probs, n_bins: int = 15) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    rows: List[Dict[str, Any]] = []
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = float(conf[mask].mean())
        bin_acc = float(correct[mask].mean())
        gap = abs(bin_conf - bin_acc)
        ece += float(mask.mean()) * gap
        if gap > mce:
            mce = gap
        rows.append({
            "bin_low": float(lo),
            "bin_high": float(hi),
            "count": int(mask.sum()),
            "confidence": bin_conf,
            "accuracy": bin_acc,
            "gap": float(gap),
        })
    return {"ece": float(ece), "mce": float(mce), "bins": rows}


def maximum_calibration_error(y_true, probs, n_bins: int = 15) -> float:
    return float(expected_calibration_error(y_true, probs, n_bins=n_bins)["mce"])


def brier_score(y_true, probs) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    n_classes = probs.shape[1]
    onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def risk_coverage_curve(
    y_true,
    probs,
    thresholds: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """The mechanistic justification for this step is: evaluating selective classification
    error as a function of confidence-based abstention thresholds quantifies whether a
    credibility model can bound its risk on ambiguous or out-of-distribution inputs.
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=float)
    if len(y_true) == 0:
        return {
            "thresholds": [],
            "coverages": [],
            "risks": [],
            "accuracies": [],
            "aurc": 0.0,
        }

    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    errors = (pred != y_true).astype(float)

    if thresholds is None:
        # Evaluate across 21 evenly spaced confidence thresholds plus unique quantiles
        thresholds = sorted(set(np.round(np.linspace(0.0, 0.99, 21), 4).tolist()))

    out_thresholds: List[float] = []
    coverages: List[float] = []
    risks: List[float] = []
    accuracies: List[float] = []

    for tau in thresholds:
        keep = conf >= tau
        cov = float(keep.mean())
        if keep.sum() == 0:
            risk = 0.0
            acc = 1.0
        else:
            risk = float(errors[keep].mean())
            acc = float(1.0 - risk)
        out_thresholds.append(float(tau))
        coverages.append(cov)
        risks.append(risk)
        accuracies.append(acc)

    # Sort by coverage ascending to integrate Area Under the Risk-Coverage Curve (AURC)
    order = np.argsort(coverages)
    cov_sorted = np.array(coverages)[order]
    risk_sorted = np.array(risks)[order]
    aurc = float(np.trapezoid(risk_sorted, cov_sorted)) if hasattr(np, "trapezoid") else float(np.trapz(risk_sorted, cov_sorted))

    return {
        "thresholds": out_thresholds,
        "coverages": coverages,
        "risks": risks,
        "accuracies": accuracies,
        "aurc": aurc,
    }


def fit_temperature(logits, labels, max_iter: int = 200) -> float:
    """Fit a single temperature on VALIDATION logits by NLL minimization.
    Never call this with test data.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logits_t = torch.as_tensor(np.asarray(logits), dtype=torch.float64, device=device)
    labels_t = torch.as_tensor(np.asarray(labels), dtype=torch.long, device=device)
    log_T = torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_T).clamp(1e-2, 100.0)
        loss = torch.nn.functional.cross_entropy(logits_t / T, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_T).clamp(1e-2, 100.0).item())


def reliability_diagram(
    y_true,
    probs,
    out_path: str,
    title: str = "Reliability Diagram",
    n_bins: int = 15,
) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = expected_calibration_error(y_true, probs, n_bins)
    rows = report["bins"]
    centers = [(r["bin_low"] + r["bin_high"]) / 2 for r in rows]
    accs = [r["accuracy"] for r in rows]
    counts = [r["count"] for r in rows]

    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.bar(centers, accs, width=1 / n_bins, edgecolor="0.3", alpha=0.8, label="Accuracy")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"{title}\nECE = {report['ece']:.4f} | MCE = {report['mce']:.4f}")
    ax.legend(fontsize=8)

    ax2 = ax.twinx()
    ax2.bar(centers, counts, width=1 / n_bins, alpha=0.18, color="gray")
    ax2.set_yscale("log")
    ax2.set_ylabel("Count (log)")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return report


def calibration_report(
    y_true,
    probs,
    val_logits=None,
    val_labels=None,
    out_dir: Optional[str] = None,
    prefix: str = "",
) -> Dict[str, Any]:
    """Full calibration and selective risk-coverage analysis; optional temperature scaling fitted on val."""
    ece_before = expected_calibration_error(y_true, probs)
    rc_before = risk_coverage_curve(y_true, probs)
    out: Dict[str, Any] = {
        "before": {
            "ece": ece_before,
            "mce": ece_before["mce"],
            "brier": brier_score(y_true, probs),
            "risk_coverage": rc_before,
        },
    }
    if val_logits is not None and val_labels is not None:
        T = fit_temperature(val_logits, val_labels)
        scaled = softmax_np(np.asarray(probs_to_logits(probs)) / T)
        ece_after = expected_calibration_error(y_true, scaled)
        rc_after = risk_coverage_curve(y_true, scaled)
        out["temperature"] = T
        out["after"] = {
            "ece": ece_after,
            "mce": ece_after["mce"],
            "brier": brier_score(y_true, scaled),
            "risk_coverage": rc_after,
        }
        out["calibrated_probs"] = scaled
    else:
        out["after"] = None

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        reliability_diagram(
            y_true, probs, os.path.join(out_dir, f"{prefix}reliability_before.png")
        )
        if out.get("after") is not None:
            reliability_diagram(
                y_true,
                out["calibrated_probs"],
                os.path.join(out_dir, f"{prefix}reliability_after.png"),
                title="After temperature scaling",
            )
            with open(os.path.join(out_dir, "calibration.json"), "w", encoding="utf-8") as f:
                json.dump({"temperature": out["temperature"]}, f, indent=2)
    return {k: v for k, v in out.items() if k != "calibrated_probs"}


def probs_to_logits(probs, eps: float = 1e-12):
    probs = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    return np.log(probs)


def softmax_np(logits):
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
