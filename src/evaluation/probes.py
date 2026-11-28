import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.data.loader import parse_dates_utc


def resolve_target_column(
    df: pd.DataFrame,
    target_variable: str,
    aliases: Optional[Dict[str, str]] = None,
) -> str:
    """The mechanistic justification for this step is: resolving 'publisher_id' and
    'publisher' aliases to the canonical AFND 'source' column prevents schema key errors
    between declarative probe configs and ingested DataFrames.
    """
    if target_variable in df.columns:
        return target_variable
    default_aliases = {
        "publisher_id": "source",
        "publisher": "source",
        "source_id": "source",
    }
    if aliases:
        default_aliases.update(aliases)
    mapped = default_aliases.get(target_variable)
    if mapped and mapped in df.columns:
        return mapped
    raise KeyError(
        f"Target variable '{target_variable}' (mapped={mapped!r}) not found in DataFrame columns {list(df.columns)}."
    )


def derive_publication_quarters(
    df: pd.DataFrame,
    date_col: str = "published_date",
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return (valid_mask, quarter_str_series, quarter_ordinal_series) from date_col."""
    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' not found in DataFrame.")
    parsed = parse_dates_utc(df[date_col])
    valid_mask = parsed.notna()
    valid_dates = parsed[valid_mask]
    years = valid_dates.dt.year
    quarters = valid_dates.dt.quarter
    q_labels = pd.Series(
        [f"{y}Q{q}" for y, q in zip(years, quarters)],
        index=valid_dates.index,
        dtype=object,
    )
    q_ordinals = pd.Series(
        [int(y) * 4 + (int(q) - 1) for y, q in zip(years, quarters)],
        index=valid_dates.index,
        dtype=int,
    )
    return valid_mask, q_labels, q_ordinals


def run_publisher_probe(
    train_features: np.ndarray,
    train_sources: Union[np.ndarray, List, pd.Series],
    eval_features: np.ndarray,
    eval_sources: Union[np.ndarray, List, pd.Series],
    C: float = 1.0,
    max_iter: int = 1000,
    seed: int = 42,
    scale_features: bool = True,
) -> Dict[str, Any]:
    """The mechanistic justification for this step is: evaluating closed-set publisher
    identifiability strictly on held-out articles from publishers observed in the probe
    training partition prevents the invalid methodological error of testing a fixed-class
    publisher classifier on disjoint unseen publisher IDs.
    """
    X_tr = np.asarray(train_features, dtype=float)
    y_tr = np.asarray(pd.Series(train_sources).astype(str))
    X_ev = np.asarray(eval_features, dtype=float)
    y_ev = np.asarray(pd.Series(eval_sources).astype(str))

    seen_classes = set(np.unique(y_tr))
    if len(seen_classes) < 2:
        raise ValueError("Publisher probe requires at least 2 distinct publishers in train_sources.")

    seen_mask = np.isin(y_ev, list(seen_classes))
    n_eval_total = len(y_ev)
    n_eval_seen = int(seen_mask.sum())
    unseen_fraction = float(1.0 - (n_eval_seen / max(1, n_eval_total)))

    if n_eval_seen == 0:
        raise ValueError(
            "Closed-set publisher identity probe cannot evaluate on 100% unseen publishers "
            "(source_disjoint split). Use held-out articles from known publishers (e.g., random split)."
        )

    X_ev_seen = X_ev[seen_mask]
    y_ev_seen = y_ev[seen_mask]

    if scale_features:
        scaler = StandardScaler(with_mean=not hasattr(train_features, "toarray"))
        X_tr = scaler.fit_transform(X_tr)
        X_ev_seen = scaler.transform(X_ev_seen)

    clf = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver="lbfgs",
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)

    probs = clf.predict_proba(X_ev_seen)
    classes = clf.classes_
    class_to_idx = {c: i for i, c in enumerate(classes)}

    top1_idx = probs.argmax(axis=1)
    top1_pred = classes[top1_idx]
    top1_acc = float((top1_pred == y_ev_seen).mean())

    k = min(5, len(classes))
    topk_indices = np.argsort(-probs, axis=1)[:, :k]
    top5_hits = [
        class_to_idx[true_c] in topk_indices[row_i]
        for row_i, true_c in enumerate(y_ev_seen)
    ]
    top5_acc = float(np.mean(top5_hits))
    macro_f1 = float(f1_score(y_ev_seen, top1_pred, average="macro", zero_division=0.0))
    ce_loss = float(log_loss(y_ev_seen, probs, labels=list(classes)))

    return {
        "probe_id": "text_to_publisher_linear",
        "evaluation_regime": "in_distribution_seen_publishers",
        "top1_accuracy": top1_acc,
        "top5_accuracy": top5_acc,
        "macro_f1": macro_f1,
        "cross_entropy_loss": ce_loss,
        "n_seen_classes": len(classes),
        "chance_accuracy": float(1.0 / len(classes)),
        "eval_total_samples": int(n_eval_total),
        "eval_seen_samples": int(n_eval_seen),
        "unseen_eval_fraction": unseen_fraction,
    }


def run_temporal_probe(
    train_features: np.ndarray,
    train_dates: Union[np.ndarray, List, pd.Series],
    eval_features: np.ndarray,
    eval_dates: Union[np.ndarray, List, pd.Series],
    C: float = 1.0,
    max_iter: int = 1000,
    seed: int = 42,
    scale_features: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate a linear temporal period probe (Ridge + LogisticRegression)."""
    tr_df = pd.DataFrame({"published_date": list(train_dates)})
    ev_df = pd.DataFrame({"published_date": list(eval_dates)})

    tr_mask, tr_q_str, tr_q_ord = derive_publication_quarters(tr_df)
    ev_mask, ev_q_str, ev_q_ord = derive_publication_quarters(ev_df)

    if tr_mask.sum() < 2 or ev_mask.sum() < 1:
        raise ValueError("Temporal probe requires valid parseable timestamps in both train and eval.")

    X_tr = np.asarray(train_features, dtype=float)[tr_mask.to_numpy()]
    X_ev = np.asarray(eval_features, dtype=float)[ev_mask.to_numpy()]
    y_tr_ord = tr_q_ord.to_numpy(dtype=float)
    y_ev_ord = ev_q_ord.to_numpy(dtype=float)
    y_tr_cls = tr_q_str.to_numpy(dtype=str)
    y_ev_cls = ev_q_str.to_numpy(dtype=str)

    if scale_features:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_ev = scaler.transform(X_ev)

    ridge = Ridge(alpha=1.0 / max(1e-6, C), random_state=seed)
    ridge.fit(X_tr, y_tr_ord)
    pred_ord = ridge.predict(X_ev)
    mse = float(mean_squared_error(y_ev_ord, pred_ord))
    r2 = float(r2_score(y_ev_ord, pred_ord)) if len(np.unique(y_ev_ord)) > 1 else 0.0

    unique_tr_q = np.unique(y_tr_cls)
    if len(unique_tr_q) >= 2:
        clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", random_state=seed)
        clf.fit(X_tr, y_tr_cls)
        pred_cls = clf.predict(X_ev)
        acc = float((pred_cls == y_ev_cls).mean())
        mf1 = float(f1_score(y_ev_cls, pred_cls, average="macro", zero_division=0.0))
    else:
        pred_rounded = np.round(pred_ord).astype(int)
        acc = float((pred_rounded == y_ev_ord.astype(int)).mean())
        mf1 = acc

    return {
        "probe_id": "text_to_time_linear",
        "mean_squared_error": mse,
        "r2_score": r2,
        "accuracy": acc,
        "macro_f1": mf1,
        "n_train_dated": int(len(X_tr)),
        "n_eval_dated": int(len(X_ev)),
        "n_train_quarters": int(len(unique_tr_q)),
    }


def extract_features_for_probing(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    checkpoint: Optional[str] = None,
    model_name: Optional[str] = None,
    max_length: int = 128,
    max_tfidf_features: int = 2000,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Extract frozen Transformer CLS embeddings if checkpoint/model_name is available,
    falling back to dense TF-IDF SVD/n-gram features when running without a checkpoint.
    """
    tr_texts = (train_df["title"].fillna("").astype(str) + " " + train_df["text"].fillna("").astype(str)).tolist()
    ev_texts = (eval_df["title"].fillna("").astype(str) + " " + eval_df["text"].fillna("").astype(str)).tolist()

    if checkpoint and os.path.exists(checkpoint) and model_name:
        import torch
        from transformers import AutoTokenizer
        from src.models.transformer_clf import TransformerClassifier
        from src.training.trainer import safe_torch_load

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = TransformerClassifier(model_name, num_classes=3).to(device)
        blob = safe_torch_load(checkpoint, map_location=device)
        model.load_state_dict(blob.get("model_state_dict", blob) if isinstance(blob, dict) else blob)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        def _encode_cls(texts_list: List[str]) -> np.ndarray:
            vecs = []
            with torch.no_grad():
                for i in range(0, len(texts_list), 32):
                    enc = tokenizer(
                        texts_list[i : i + 32],
                        padding="max_length",
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    )
                    out = model.encoder(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                    )
                    vecs.append(out.last_hidden_state[:, 0, :].float().cpu().numpy())
            return np.concatenate(vecs, axis=0)

        return _encode_cls(tr_texts), _encode_cls(ev_texts), "transformer_cls"

    vec = TfidfVectorizer(max_features=max_tfidf_features, ngram_range=(1, 2), sublinear_tf=True)
    X_tr = vec.fit_transform(tr_texts).toarray()
    X_ev = vec.transform(ev_texts).toarray()
    return X_tr, X_ev, "tfidf_linear"


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """CLI entry point for `python -m src.evaluation.probes`."""
    import yaml

    parser = argparse.ArgumentParser(description="Run diagnostic linear probes for publisher identity and temporal period.")
    parser.add_argument("--config", default="configs/probes.yaml", help="Path to probes YAML configuration.")
    parser.add_argument("--checkpoint", default=None, help="Optional trained Transformer checkpoint path.")
    parser.add_argument("--model_name", default=None, help="Optional HuggingFace model name for checkpoint.")
    parser.add_argument("--split_dir", default="data/splits", help="Directory containing split parquets.")
    parser.add_argument("--train_file", default=None, help="Optional explicit train parquet/csv path.")
    parser.add_argument("--eval_file", default=None, help="Optional explicit eval parquet/csv path.")
    parser.add_argument("--target", default="source", help="Target variable: 'source' (or 'publisher_id') or 'publication_quarter' or 'all'.")
    parser.add_argument("--output", default="results/probes_report.json", help="Output JSON report path.")
    args = parser.parse_args(argv)

    cfg: Dict[str, Any] = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    def _read_table(path: str) -> pd.DataFrame:
        return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)

    tr_path = args.train_file or os.path.join(args.split_dir, "train_rand.parquet")
    ev_path = args.eval_file or os.path.join(args.split_dir, "test_rand.parquet")
    if not os.path.exists(tr_path) or not os.path.exists(ev_path):
        raise FileNotFoundError(
            f"Probe split files not found at '{tr_path}' and '{ev_path}'. Run split generation first or pass --train_file / --eval_file."
        )

    train_df = _read_table(tr_path)
    eval_df = _read_table(ev_path)

    X_tr, X_ev, rep_kind = extract_features_for_probing(
        train_df,
        eval_df,
        checkpoint=args.checkpoint,
        model_name=args.model_name,
    )

    pub_cfg = cfg.get("probes", {}).get("publisher_probe", {})
    tmp_cfg = cfg.get("probes", {}).get("temporal_probe", {})
    results: Dict[str, Any] = {"representation": rep_kind, "probes": {}}

    target_req = args.target.lower().strip()
    if target_req in ("source", "publisher_id", "publisher", "all"):
        col = resolve_target_column(
            train_df,
            pub_cfg.get("target_variable", args.target),
            aliases=pub_cfg.get("column_aliases"),
        )
        results["probes"]["publisher_probe"] = run_publisher_probe(
            X_tr,
            train_df[col],
            X_ev,
            eval_df[col],
            C=float(pub_cfg.get("regularization_c", 1.0)),
            max_iter=int(pub_cfg.get("max_iter", 1000)),
        )

    if target_req in ("publication_quarter", "temporal", "time", "all"):
        date_col = tmp_cfg.get("source_date_column", "published_date")
        if date_col in train_df.columns and date_col in eval_df.columns:
            results["probes"]["temporal_probe"] = run_temporal_probe(
                X_tr,
                train_df[date_col],
                X_ev,
                eval_df[date_col],
                C=float(tmp_cfg.get("regularization_c", 1.0)),
                max_iter=int(tmp_cfg.get("max_iter", 1000)),
            )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved diagnostic probe report to {args.output}")
    return results


if __name__ == "__main__":
    main()
