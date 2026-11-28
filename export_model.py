"""Export a trained NewsLies model to the deployment bundle under docs/.

Examples:
    python export_model.py --checkpoint experiments/student_bigru.pt --arch bigru \
        --vocab-size 30000 --out docs --calibration experiments/calibration/calibration.json
    python export_model.py --checkpoint experiments/arabert_v02_rand_len128_seed42.pt \
        --arch transformer --model-name aubmindlab/bert-base-arabertv02 --out docs
"""
import argparse
import hashlib
import json
import os
import shutil

import torch

from src.data.dataset import LABEL_ORDER, LABEL_TO_ID
from src.training.trainer import safe_torch_load


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bigru(checkpoint: str, vocab_size: int, out_dir: str, max_len: int = 128) -> str:
    import pandas as pd
    from src.data.dataset import build_vocab
    from src.models.bigru_attention import BiGRUAttention

    model = BiGRUAttention(vocab_size=vocab_size, num_classes=3)
    blob = safe_torch_load(checkpoint, map_location="cpu", weights_only=True)
    state = blob.get("model_state_dict", blob) if isinstance(blob, dict) else blob
    model.load_state_dict(state)
    model.eval()

    vocab = blob.get("vocab") if isinstance(blob, dict) else None
    if vocab is None and os.path.exists("data/splits/train_rand.parquet"):
        train_df = pd.read_parquet("data/splits/train_rand.parquet")
        vocab = build_vocab(
            train_df["title"].fillna("") + " " + train_df["text"].fillna(""),
            vocab_size=vocab_size,
        )
    if vocab is not None:
        with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as vf:
            json.dump({"word2idx": vocab}, vf, ensure_ascii=False)

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = model
            self.max_len = max_len

        def forward(self, input_ids):
            return self.net(input_ids)

    dummy = torch.zeros((1, max_len), dtype=torch.long)
    path = os.path.join(out_dir, "model.onnx")
    torch.onnx.export(
        Wrapper(),
        (dummy,),
        path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
    )
    return path


def export_transformer(checkpoint: str, model_name: str, out_dir: str, max_len: int = 128) -> str:
    from transformers import AutoTokenizer
    from src.models.transformer_clf import TransformerClassifier

    model = TransformerClassifier(model_name, num_classes=3)
    blob = safe_torch_load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(blob.get("model_state_dict", blob) if isinstance(blob, dict) else blob)
    model.eval()

    tok = AutoTokenizer.from_pretrained(model_name)
    dummy = tok(
        "نص تجريبي",
        truncation=True,
        max_length=max_len,
        padding="max_length",
        return_tensors="pt",
    )

    path = os.path.join(out_dir, "model.onnx")
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=14,
    )
    tok.save_pretrained(out_dir)
    return path


def write_deployment_manifest(
    out_dir: str,
    model_path: str,
    arch: str,
    model_name: str = None,
    max_len: int = 128,
    hf_repo: str = "AZZOMA/newslies",
    hf_revision: str = "1b49c021d3f39ce11267b7e6cdcb4e68473cefe9",
    temperature: float = 1.0,
) -> str:
    """Write deployment_manifest.json with pinned revision and SHA-256 digests."""
    vocab_path = os.path.join(out_dir, "vocab.json")
    stopwords_path = os.path.join(out_dir, "stopwords.json")
    manifest = {
        "schema_version": 1,
        "artifact_type": "onnx_credibility_classifier",
        "architecture": arch,
        "model_file": os.path.basename(model_path),
        "model_sha256": _sha256_file(model_path),
        "vocab_file": "vocab.json" if os.path.exists(vocab_path) else None,
        "vocab_sha256": _sha256_file(vocab_path) if os.path.exists(vocab_path) else None,
        "stopwords_file": "stopwords.json" if os.path.exists(stopwords_path) else None,
        "stopwords_sha256": _sha256_file(stopwords_path) if os.path.exists(stopwords_path) else None,
        "calibration_file": "calibration.json",
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "base_checkpoint": model_name or "aubmindlab/bert-base-arabertv02",
        "max_length": int(max_len),
        "num_classes": 3,
        "label_classes": list(LABEL_ORDER),
        "label_to_id": dict(LABEL_TO_ID),
        "temperature": float(temperature),
    }
    manifest_path = os.path.join(out_dir, "deployment_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", choices=["bigru", "transformer"], required=True)
    parser.add_argument("--model-name", default=None, help="HF checkpoint for --arch transformer")
    parser.add_argument("--vocab-size", type=int, default=30000)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--out", default="docs")
    parser.add_argument("--calibration", default=None, help="calibration.json containing fitted temperature")
    parser.add_argument("--hf-repo", default="AZZOMA/newslies")
    parser.add_argument("--hf-revision", default="1b49c021d3f39ce11267b7e6cdcb4e68473cefe9")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.arch == "bigru":
        path = export_bigru(args.checkpoint, args.vocab_size, args.out, args.max_len)
    else:
        if not args.model_name:
            raise SystemExit("--model-name is required for --arch transformer")
        path = export_transformer(args.checkpoint, args.model_name, args.out, args.max_len)

    size_mb = os.path.getsize(path) / 1e6
    print(f"Exported {path} ({size_mb:.2f} MB)")

    calib_src = args.calibration or os.path.join("experiments", "calibration", "calibration.json")
    calib_dst = os.path.join(args.out, "calibration.json")
    temperature = 1.0
    if os.path.exists(calib_src):
        shutil.copy(calib_src, calib_dst)
        with open(calib_dst, encoding="utf-8") as cf:
            temperature = float(json.load(cf).get("temperature", 1.0))
        print(f"Copied calibration from {calib_src}")
    else:
        with open(calib_dst, "w", encoding="utf-8") as f:
            json.dump(
                {"temperature": 1.0, "note": "default; fit on validation data via 13_calibration"},
                f,
                indent=2,
            )
        print("No calibration found; wrote temperature=1.0 placeholder")

    manifest_path = write_deployment_manifest(
        out_dir=args.out,
        model_path=path,
        arch=args.arch,
        model_name=args.model_name,
        max_len=args.max_len,
        hf_repo=args.hf_repo,
        hf_revision=args.hf_revision,
        temperature=temperature,
    )
    print(f"Wrote deployment manifest to {manifest_path}")


if __name__ == "__main__":
    main()
