import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.models.train_classical import _SPLIT_ALIASES


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """The mechanistic justification for this step is: providing a declarative YAML-driven
    CLI entry point for Transformer training (AraBERT, MARBERT, CAMeLBERT, XLM-RoBERTa)
    that maps configuration files directly to controlled pipeline runs.
    """
    from src.pipelines import train_transformer

    parser = argparse.ArgumentParser(description="Train and evaluate Transformer models from YAML config.")
    parser.add_argument("--config", required=True, help="Path to Transformer YAML configuration (e.g. configs/arabert_v02.yaml).")
    parser.add_argument("--split", default="src", help="Split kind (rand, src, tmp, st) or split file path.")
    parser.add_argument("--max_length", type=int, default=None, help="Override max sequence token length.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--max_train_articles", type=int, default=None, help="Optional cap on training articles.")
    parser.add_argument("--no_registry", action="store_true", help="Skip registry logging.")
    args = parser.parse_args(argv)

    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Transformer config file not found: '{args.config}'")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    hf_model_name = cfg.get("hf_model_name") or cfg.get("encoder")
    if not hf_model_name:
        raise ValueError(f"Config '{args.config}' must define 'hf_model_name' or 'encoder'.")

    tr_cfg = cfg.get("training", {})
    max_len = int(args.max_length or cfg.get("max_length", 128))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    epochs = int(args.epochs or tr_cfg.get("epochs", 3))
    batch_size = int(args.batch_size or tr_cfg.get("batch_size", 16))
    lr = float(args.lr or tr_cfg.get("lr", 2.0e-5))
    grad_accum = int(tr_cfg.get("grad_accum_steps", 1))
    loss_type = str(tr_cfg.get("loss", "ce"))
    max_tr = args.max_train_articles or cfg.get("max_train_articles")

    raw_split = str(args.split).strip()
    stem = Path(raw_split).stem
    for prefix in ("train_", "val_", "test_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
    split_kind = _SPLIT_ALIASES.get(raw_split, _SPLIT_ALIASES.get(stem, raw_split))

    if os.path.sep in raw_split and Path(raw_split).parent.exists():
        os.environ["NEWLIES_SPLITS_DIR"] = str(Path(raw_split).parent)

    exp_id = cfg.get("experiment_id", hf_model_name.split("/")[-1])
    save_tag = f"{exp_id}_{split_kind}_len{max_len}_seed{seed}"

    return train_transformer(
        model_name=hf_model_name,
        split_kind=split_kind,
        max_length=max_len,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        grad_accum=grad_accum,
        loss_type=loss_type,
        max_train_articles=max_tr,
        save_tag=save_tag,
        log_registry=not args.no_registry,
    )


if __name__ == "__main__":
    main()
