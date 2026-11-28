import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.data.dataset import ClassicalDataset, build_vocab, map_labels
from src.data.preprocessing import build_preprocessor
from src.evaluation.metrics import compute_metrics
from src.training.registry import configuration_hash, git_commit, log_experiment
from src.training.seed import seed_everything


_SPLIT_ALIASES = {
    "rand": "rand",
    "random": "rand",
    "random_stratified": "rand",
    "src": "src",
    "source_disjoint": "src",
    "tmp": "tmp",
    "temporal": "tmp",
    "st": "st",
    "source_temporal": "st",
}


def resolve_split_frames(
    split_arg: str,
    splits_dir: str = "data/splits",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Resolve a split identifier or file path into (train_df, val_df, test_df, split_kind)
    with canonical label_id mapping applied identically across all three partitions.
    """
    norm_arg = str(split_arg).strip()
    stem = Path(norm_arg).stem
    for prefix in ("train_", "val_", "test_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]

    kind = _SPLIT_ALIASES.get(norm_arg, _SPLIT_ALIASES.get(stem, None))
    base_dir = Path(norm_arg).parent if os.path.sep in norm_arg and Path(norm_arg).parent.exists() else Path(splits_dir)

    if kind is not None:
        tr_p = base_dir / f"train_{kind}.parquet"
        va_p = base_dir / f"val_{kind}.parquet"
        te_p = base_dir / f"test_{kind}.parquet"
        if tr_p.exists() and va_p.exists() and te_p.exists():
            return (
                map_labels(pd.read_parquet(tr_p))[0],
                map_labels(pd.read_parquet(va_p))[0],
                map_labels(pd.read_parquet(te_p))[0],
                kind,
            )

    if os.path.exists(norm_arg):
        df = pd.read_csv(norm_arg) if norm_arg.endswith(".csv") else pd.read_parquet(norm_arg)
        df_mapped, _ = map_labels(df)
        if "split" in df_mapped.columns:
            tr = df_mapped[df_mapped["split"] == "train"].copy()
            va = df_mapped[df_mapped["split"] == "val"].copy()
            te = df_mapped[df_mapped["split"] == "test"].copy()
            if len(tr) > 0 and len(va) > 0 and len(te) > 0:
                return tr, va, te, kind or "custom"
        from src.data.splits import random_split
        tr, va, te = random_split(df_mapped, seed=42)
        return tr, va, te, kind or "custom"

    raise FileNotFoundError(
        f"Could not resolve split frames for '{split_arg}' in '{base_dir}'."
    )


def run_classical_experiment(
    config_path: str,
    split_arg: str = "src",
    seed: int = 42,
    output_dir: str = "experiments",
    splits_dir: str = "data/splits",
    max_train_articles: Optional[int] = None,
    log_to_registry: bool = True,
) -> Dict[str, Any]:
    """The mechanistic justification for this step is: providing an authoritative,
    config-driven runner for E0 (Majority), E1 (TF-IDF + LinearSVC/LogReg), E2 (LSTM),
    and E3 (BiGRU+Attention) baselines guarantees that classical models are trained and
    evaluated under the same canonical label mapping and registry protocol as Transformers.
    """
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    seed = int(seed if seed is not None else cfg.get("seed", 42))
    seed_everything(seed)

    train_df, val_df, test_df, split_kind = resolve_split_frames(split_arg, splits_dir=splits_dir)
    max_tr = max_train_articles or cfg.get("max_train_articles")
    if max_tr and max_tr < len(train_df):
        train_df = train_df.sample(n=int(max_tr), random_state=seed)

    cls_cfg = cfg.get("classical", {})
    prep = build_preprocessor(
        "classical",
        lowercase=bool(cls_cfg.get("lowercase", False)),
        remove_stopwords=bool(cls_cfg.get("remove_stopwords", False)),
        stem=bool(cls_cfg.get("stem", False)),
    )

    def _prepare_texts(d: pd.DataFrame) -> pd.Series:
        s = d["title"].fillna("").astype(str) + " " + d["text"].fillna("").astype(str)
        return s.map(prep)

    tr_texts = _prepare_texts(train_df)
    va_texts = _prepare_texts(val_df)
    te_texts = _prepare_texts(test_df)

    y_tr = train_df["label_id"].to_numpy(dtype=int)
    y_va = val_df["label_id"].to_numpy(dtype=int)
    y_te = test_df["label_id"].to_numpy(dtype=int)

    model_type = str(cfg.get("model", "tfidf_linear_svc")).lower()
    exp_base = cfg.get("experiment_id", model_type)
    tag = f"{exp_base}_{split_kind}_seed{seed}"
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if "majority" in model_type:
        majority_cls = int(pd.Series(y_tr).mode().iloc[0])
        val_preds = np.full_like(y_va, majority_cls)
        test_preds = np.full_like(y_te, majority_cls)
        val_m = compute_metrics(y_va, val_preds)
        test_m = compute_metrics(y_te, test_preds)
        best_val = val_m["macro_f1"]

    elif "tfidf" in model_type:
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC

        vec_cfg = cfg.get("vectorizer", {})
        w_cfg = vec_cfg.get("word", {})
        c_cfg = vec_cfg.get("char", {})

        word_vec = TfidfVectorizer(
            max_features=int(w_cfg.get("max_features", 30000)),
            ngram_range=tuple(w_cfg.get("ngram_range", [1, 2])),
            sublinear_tf=bool(w_cfg.get("sublinear_tf", True)),
        )
        char_vec = TfidfVectorizer(
            max_features=int(c_cfg.get("max_features", 50000)),
            analyzer=str(c_cfg.get("analyzer", "char_wb")),
            ngram_range=tuple(c_cfg.get("ngram_range", [3, 5])),
            sublinear_tf=bool(c_cfg.get("sublinear_tf", True)),
        )

        X_tr = hstack([word_vec.fit_transform(tr_texts), char_vec.fit_transform(tr_texts)]).tocsr()
        X_va = hstack([word_vec.transform(va_texts), char_vec.transform(va_texts)]).tocsr()
        X_te = hstack([word_vec.transform(te_texts), char_vec.transform(te_texts)]).tocsr()

        clf_cfg = cfg.get("classifier", {})
        clf_name = str(clf_cfg.get("name", "LinearSVC")).lower()
        c_val = float(clf_cfg.get("C", 1.0))
        cw = clf_cfg.get("class_weight", "balanced")
        max_it = int(clf_cfg.get("max_iter", 3000))

        if "logreg" in clf_name or "logistic" in clf_name:
            clf = LogisticRegression(C=c_val, class_weight=cw, max_iter=max_it, random_state=seed)
        else:
            clf = LinearSVC(C=c_val, class_weight=cw, max_iter=max_it, random_state=seed)

        clf.fit(X_tr, y_tr)
        val_preds = clf.predict(X_va)
        test_preds = clf.predict(X_te)
        val_m = compute_metrics(y_va, val_preds)
        test_m = compute_metrics(y_te, test_preds)
        best_val = val_m["macro_f1"]

    elif "lstm" in model_type or "bigru" in model_type:
        import torch
        from torch.utils.data import DataLoader
        from src.models.bigru_attention import BiGRUAttention
        from src.models.lstm import LSTMClassifier
        from src.training.losses import get_loss_fn
        from src.training.trainer import Trainer

        vocab_sz = int(cfg.get("vocab_size", 30000))
        max_len = int(cfg.get("max_length", 256))
        vocab = build_vocab(tr_texts, vocab_size=vocab_sz, seed=seed)
        tr_cfg = cfg.get("training", {})
        bs = int(tr_cfg.get("batch_size", 64))
        lr = float(tr_cfg.get("lr", 1e-3))
        epochs = int(tr_cfg.get("epochs", 5))
        patience = int(tr_cfg.get("patience", 3))
        grad_accum = int(tr_cfg.get("grad_accum_steps", 1))

        mk_loader = lambda txts, lbls, sh: DataLoader(
            ClassicalDataset(txts, pd.Series(lbls), vocab, max_len=max_len),
            batch_size=bs,
            shuffle=sh,
        )
        tr_loader = mk_loader(tr_texts, y_tr, True)
        va_loader = mk_loader(va_texts, y_va, False)
        te_loader = mk_loader(te_texts, y_te, False)

        arch_cfg = cfg.get("architecture", {})
        if "lstm" in model_type:
            model = LSTMClassifier(
                vocab_size=len(vocab),
                embed_dim=int(arch_cfg.get("embed_dim", 100)),
                hidden_dim=int(arch_cfg.get("hidden_dim", 64)),
                num_classes=3,
            )
        else:
            model = BiGRUAttention(
                vocab_size=len(vocab),
                embed_dim=int(arch_cfg.get("embed_dim", 300)),
                hidden_dim=int(arch_cfg.get("hidden_dim", 128)),
                num_classes=3,
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = get_loss_fn(str(tr_cfg.get("loss", "ce")))
        trainer = Trainer(
            model,
            tr_loader,
            va_loader,
            optimizer,
            loss_fn,
            device,
            grad_accum_steps=grad_accum,
        )
        ckpt_path = str(out_path / f"{tag}.pt")
        best_val = trainer.train(epochs=epochs, save_path=ckpt_path, patience=patience)
        test_m = trainer.evaluate(te_loader)
        test_preds = np.asarray(test_m["y_pred"], dtype=int)
    else:
        raise ValueError(f"Unsupported classical model type '{model_type}'.")

    payload = {
        "tag": tag,
        "experiment_id": exp_base,
        "model": model_type,
        "split": split_kind,
        "seed": seed,
        "best_val_macro_f1": float(best_val),
        "metrics": {k: float(v) for k, v in test_m.items() if isinstance(v, (int, float, np.number))},
    }

    np.savez_compressed(
        out_path / f"{tag}_predictions.npz",
        y_true=y_te,
        y_pred=test_preds,
        groups=test_df["source"].to_numpy(),
    )
    with open(out_path / f"{tag}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if log_to_registry:
        log_experiment({
            "experiment_id": tag,
            "model": model_type,
            "dataset": "AFND",
            "split_type": split_kind,
            "split_seed": 42,
            "training_seed": seed,
            "train_size": len(train_df),
            "validation_size": len(val_df),
            "test_size": len(test_df),
            "metrics": payload["metrics"],
            "git_commit": git_commit(),
            "configuration_hash": configuration_hash(payload),
        })

    return payload


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """CLI entry point for `python -m src.models.train_classical`."""
    parser = argparse.ArgumentParser(description="Train and evaluate classical NewsLies baselines.")
    parser.add_argument("--config", default="configs/tfidf.yaml", help="Path to classical model YAML config.")
    parser.add_argument("--split", default="src", help="Split kind (rand, src, tmp, st) or path to split file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output_dir", default="experiments", help="Output directory for predictions and metrics.")
    parser.add_argument("--splits_dir", default="data/splits", help="Directory containing split parquets.")
    parser.add_argument("--max_train_articles", type=int, default=None, help="Optional cap on training articles.")
    parser.add_argument("--no_registry", action="store_true", help="Disable logging to experiments/registry.json.")
    args = parser.parse_args(argv)

    return run_classical_experiment(
        config_path=args.config,
        split_arg=args.split,
        seed=args.seed,
        output_dir=args.output_dir,
        splits_dir=args.splits_dir,
        max_train_articles=args.max_train_articles,
        log_to_registry=not args.no_registry,
    )


if __name__ == "__main__":
    main()
