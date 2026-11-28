import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.data.dataset import LABEL_ORDER, LABEL_TO_ID


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_deployment_manifest(manifest: Dict[str, Any], model_dir: str) -> Dict[str, Any]:
    """The mechanistic justification for this step is: validating the deployment manifest's
    class ordering, context length, and cryptographic SHA-256 digest against the on-disk
    ONNX artifact prevents silent execution of mismatched or corrupted model weights.
    """
    if not isinstance(manifest, dict):
        raise ValueError("Deployment manifest must be a JSON object.")
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported deployment manifest schema_version: {manifest.get('schema_version')}")
    if manifest.get("num_classes") != 3:
        raise ValueError(f"Deployment manifest num_classes must be 3, got {manifest.get('num_classes')}")
    if manifest.get("label_classes") != LABEL_ORDER:
        raise ValueError(
            f"Deployment manifest label_classes {manifest.get('label_classes')} "
            f"does not match canonical LABEL_ORDER {LABEL_ORDER}."
        )
    if manifest.get("label_to_id") != LABEL_TO_ID:
        raise ValueError(
            f"Deployment manifest label_to_id {manifest.get('label_to_id')} "
            f"does not match canonical LABEL_TO_ID {LABEL_TO_ID}."
        )
    max_len = manifest.get("max_length")
    if not isinstance(max_len, int) or max_len <= 0:
        raise ValueError(f"Invalid max_length in deployment manifest: {max_len}")

    model_file = manifest.get("model_file", "model.onnx")
    model_path = os.path.join(model_dir, model_file)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact '{model_path}' declared in manifest does not exist.")

    expected_sha = manifest.get("model_sha256")
    if not expected_sha or not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError("Deployment manifest is missing a valid 64-character model_sha256.")
    actual_sha = _sha256_file(model_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"ONNX model SHA-256 mismatch for '{model_path}': "
            f"expected {expected_sha}, got {actual_sha}."
        )

    hf_rev = manifest.get("hf_revision")
    if hf_rev == "main":
        raise ValueError("Deployment manifest must not reference mutable 'main' hf_revision.")
    return manifest


class CredibilityPipeline:
    """ONNX-browser-parity inference pipeline for the deployed student model.

    Validates deployment_manifest.json (if present or required), supports both
    HuggingFace tokenizers and classical vocab.json bundles, and applies
    validation-fitted temperature scaling.
    """

    def __init__(
        self,
        model_dir: str = "docs",
        max_length: int = 128,
        providers: Optional[List[str]] = None,
        require_manifest: bool = True,
    ):
        import onnxruntime as ort

        self.model_dir = model_dir
        manifest_path = os.path.join(model_dir, "deployment_manifest.json")
        self.manifest = None
        if os.path.exists(manifest_path):
            with open(manifest_path, encoding="utf-8") as f:
                self.manifest = validate_deployment_manifest(json.load(f), model_dir)
            self.max_length = int(self.manifest["max_length"])
            model_file = self.manifest.get("model_file", "model.onnx")
        elif require_manifest:
            raise FileNotFoundError(
                f"deployment_manifest.json is required in '{model_dir}' when require_manifest=True."
            )
        else:
            self.max_length = max_length
            model_file = "model.onnx"

        so = ort.SessionOptions()
        self.session = ort.InferenceSession(
            os.path.join(model_dir, model_file),
            sess_options=so,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

        self.tokenizer = None
        self.vocab: Optional[Dict[str, int]] = None

        vocab_path = os.path.join(
            model_dir,
            self.manifest.get("vocab_file", "vocab.json") if self.manifest else "vocab.json",
        )
        tokenizer_json_path = os.path.join(model_dir, "tokenizer.json")
        tokenizer_cfg_path = os.path.join(model_dir, "tokenizer_config.json")

        if os.path.exists(tokenizer_cfg_path) or os.path.exists(tokenizer_json_path):
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            except Exception:
                from tokenizers import Tokenizer
                self.tokenizer = Tokenizer.from_file(tokenizer_json_path)
        elif os.path.exists(vocab_path):
            with open(vocab_path, encoding="utf-8") as vf:
                vdata = json.load(vf)
            self.vocab = vdata.get("word2idx", vdata) if isinstance(vdata, dict) else {}
        else:
            raise FileNotFoundError(
                f"No valid tokenizer or vocab.json found in '{model_dir}'."
            )

        calib_file = (
            self.manifest.get("calibration_file", "calibration.json")
            if self.manifest
            else "calibration.json"
        )
        calib_path = os.path.join(model_dir, calib_file)
        self.temperature = (
            float(self.manifest.get("temperature", 1.0)) if self.manifest else 1.0
        )
        if os.path.exists(calib_path):
            with open(calib_path, encoding="utf-8") as f:
                self.temperature = float(json.load(f)["temperature"])

    @staticmethod
    def softmax(x):
        e = np.exp(x - x.max())
        return e / e.sum()

    def _encode(self, text: str):
        if self.tokenizer is not None:
            if hasattr(self.tokenizer, "__call__"):
                enc = self.tokenizer(text, truncation=True, max_length=self.max_length)
                ids = list(enc["input_ids"])[: self.max_length]
            else:
                enc = self.tokenizer.encode(text)
                ids = list(enc.ids)[: self.max_length]
        elif self.vocab is not None:
            words = str(text).split()[: self.max_length]
            unk_id = self.vocab.get("<UNK>", 1)
            ids = [int(self.vocab.get(w, unk_id)) for w in words]
        else:
            raise RuntimeError("No tokenizer or vocabulary loaded.")

        mask = [1] * len(ids)
        pad = self.max_length - len(ids)
        if pad > 0:
            ids += [0] * pad
            mask += [0] * pad
        return ids, mask

    def predict(self, text: str) -> dict:
        ids, mask = self._encode(text)

        feed = {}
        if "input_ids" in self.input_names:
            feed["input_ids"] = np.array([ids], dtype=np.int64)
        if "attention_mask" in self.input_names:
            feed["attention_mask"] = np.array([mask], dtype=np.int64)
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros((1, self.max_length), dtype=np.int64)

        logits = self.session.run(None, feed)[0][0]
        probs = self.softmax(logits / self.temperature)

        entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
        max_entropy = float(np.log(len(probs)))
        pred_idx = int(probs.argmax())
        return {
            "probs": probs.tolist(),
            "predicted_class": pred_idx,
            "predicted_label": LABEL_ORDER[pred_idx],
            "confidence": float(probs.max()),
            "uncertainty": entropy / max_entropy,
            "temperature": self.temperature,
        }

    def benchmark(self, texts, warmup: int = 5) -> dict:
        for t in texts[:warmup]:
            self.predict(t)
        latencies = []
        for t in texts:
            start = time.perf_counter()
            self.predict(t)
            latencies.append((time.perf_counter() - start) * 1000)
        latencies_arr = np.array(latencies)
        size_mb = os.path.getsize(os.path.join(self.model_dir, "model.onnx")) / 1e6
        data_path = os.path.join(self.model_dir, "model.onnx.data")
        if os.path.exists(data_path):
            size_mb += os.path.getsize(data_path) / 1e6
        return {
            "model_size_mb": round(size_mb, 2),
            "latency_ms_mean": round(float(latencies_arr.mean()), 2),
            "latency_ms_p50": round(float(np.percentile(latencies_arr, 50)), 2),
            "latency_ms_p95": round(float(np.percentile(latencies_arr, 95)), 2),
            "n_texts": len(texts),
            "providers": self.session.get_providers(),
        }
