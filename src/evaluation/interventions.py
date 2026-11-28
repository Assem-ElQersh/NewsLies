import argparse
import csv
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

DEFAULT_PUBLISHER_PATTERNS = [
    r"(?:رويترز|أ ف ب|سبوتنيك|اليوم السابع|الجزيرة|العربية|بي بي سي|وكالة أنباء|وكالة الأنباء|سانا|واس|بترا|كونا|قنا|وام|مينا)",
    r"(?:كتب|تقرير|متابعة|تصوير|تحرير|متابعات|خاص)[:\s]+[\u0600-\u06FF\s]{1,35}",
]

DEFAULT_BOILERPLATE_PATTERNS = [
    r"(?:تابعونا|حمل تطبيق|اشترك الآن|تابعنا على|المزيد من الأخبار|إقرأ أيضا|اقرأ أيضاً)[^.\n]*",
]

# Built-in deterministic Arabic NER gazetteer + morphological cues for offline execution
_ARABIC_ENTITY_GAZETTEER = {
    "PERS": [
        "عبد المجيد تبون", "مصطفى الكاظمي", "عبد العزيز جراد", "صبري بوقدوم",
        "عبد الفتاح السيسي", "محمد بن سلمان", "محمد بن زايد", "قيس سعيد",
    ],
    "ORG": [
        "مجلس الوزراء", "وزارة المالية", "وزارة الخارجية", "الأمم المتحدة",
        "جامعة الدول العربية", "البرلمان", "الحكومة العراقية", "رئاسة الجمهورية",
    ],
    "LOC": [
        "القاهرة", "بغداد", "الرياض", "الجزائر", "دمشق", "بيروت", "عمان",
        "الخرطوم", "تونس", "الرباط", "الدوحة", "أبوظبي", "الكويت",
    ],
}

_TASHKEEL_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
_ALEF_RE = re.compile(r"[أإآٱ]")
_YA_RE = re.compile(r"ى")
_TA_MARBUTA_RE = re.compile(r"ة\b")


def strip_publisher_markers(
    text: str,
    patterns: Optional[Sequence[str]] = None,
    replace_token: str = "[STRIPPED_SOURCE]",
) -> str:
    """The mechanistic justification for this step is: stripping explicit news agency
    names, datelines, and editorial bylines tests whether classification predictions
    depend on overt publisher self-identification tokens.
    """
    out = str(text)
    pats = patterns if patterns is not None else DEFAULT_PUBLISHER_PATTERNS
    for pat in pats:
        out = re.sub(pat, f" {replace_token} ", out)
    return " ".join(out.split())


def strip_boilerplate(
    text: str,
    patterns: Optional[Sequence[str]] = None,
    replace_token: str = " ",
) -> str:
    """Strip recurring social media prompts and footer boilerplate."""
    out = str(text)
    pats = patterns if patterns is not None else DEFAULT_BOILERPLATE_PATTERNS
    for pat in pats:
        out = re.sub(pat, replace_token, out)
    return " ".join(out.split())


def mask_named_entities(
    text: str,
    ner_fn: Optional[Callable[[str], List[Dict[str, str]]]] = None,
    target_entity_types: Sequence[str] = ("PERS", "ORG", "LOC"),
    mask_token: str = "[MASK]",
) -> str:
    """The mechanistic justification for this step is: replacing person, organization,
    and location mentions with category or mask tokens evaluates whether credibility
    classifiers rely on entity co-occurrence shortcuts rather than assertion structure.
    """
    out = str(text)
    target_set = {t.upper() for t in target_entity_types}

    if ner_fn is not None:
        entities = ner_fn(out)
        for ent in entities:
            etype = str(ent.get("entity_group") or ent.get("type") or "").upper()
            word = str(ent.get("word") or ent.get("text") or "")
            if etype in target_set and word:
                out = out.replace(word, mask_token)
        return " ".join(out.split())

    for etype in ("PERS", "ORG", "LOC"):
        if etype in target_set:
            for phrase in _ARABIC_ENTITY_GAZETTEER.get(etype, []):
                out = out.replace(phrase, mask_token)
    return " ".join(out.split())


def normalize_arabic_orthography(
    text: str,
    normalize_alef: bool = True,
    normalize_ya: bool = True,
    normalize_ta_marbuta: bool = True,
    strip_tashkeel: bool = True,
) -> str:
    """Standardize Arabic orthographic variants and strip diacritics."""
    out = str(text)
    if strip_tashkeel:
        out = _TASHKEEL_RE.sub("", out)
    if normalize_alef:
        out = _ALEF_RE.sub("ا", out)
    if normalize_ya:
        out = _YA_RE.sub("ي", out)
    if normalize_ta_marbuta:
        out = _TA_MARBUTA_RE.sub("ه", out)
    return " ".join(out.split())


def load_sentiment_lexicon(
    lexicon_path: str = "data/lexicons/arabic_sentiment_lexicon.tsv",
) -> List[Dict[str, str]]:
    """Load the tracked Arabic sentiment and assertion polarity lexicon."""
    if not os.path.exists(lexicon_path):
        raise FileNotFoundError(
            f"Arabic sentiment lexicon not found at '{lexicon_path}'."
        )
    entries: List[Dict[str, str]] = []
    with open(lexicon_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("term"):
                entries.append(row)
    if not entries:
        raise ValueError(f"Sentiment lexicon at '{lexicon_path}' is empty.")
    return entries


def apply_polarity_intervention(
    text: str,
    lexicon_path: str = "data/lexicons/arabic_sentiment_lexicon.tsv",
    action: str = "invert",
    mask_token: str = "[NEUTRAL]",
) -> str:
    """The mechanistic justification for this step is: perturbing assertion verbs and
    loaded evaluative terms via lexicon-driven antonym inversion or neutral masking
    measures classifier sensitivity to semantic polarity shifts vs. emotional framing.
    """
    if action not in ("invert", "mask", "neutralize"):
        raise ValueError(f"Unsupported polarity action '{action}'. Choose 'invert', 'mask', or 'neutralize'.")

    entries = load_sentiment_lexicon(lexicon_path)
    term_map: Dict[str, str] = {}
    for row in entries:
        term = row["term"].strip()
        if action == "invert":
            repl = row.get("antonym", "").strip() or mask_token
        elif action == "neutralize":
            repl = row.get("neutral_replacement", "").strip() or mask_token
        else:
            repl = mask_token
        term_map[term] = repl

    tokens = str(text).split()
    transformed = [term_map.get(tok, tok) for tok in tokens]

    # If action == 'invert' and no lexicon token matched, invert negation particles
    if action == "invert" and transformed == tokens:
        negations = {"لم": "", "لن": "", "لا": "", "ليس": ""}
        if any(t in negations for t in tokens):
            transformed = [t for t in tokens if t not in negations]
        elif tokens:
            transformed = ["لم"] + tokens

    return " ".join(transformed)


def apply_structural_ablation(
    title: str,
    body: str,
    mode: str = "full_text",
    lead_max_words: int = 100,
) -> str:
    """Isolate specific structural segments of an article (headline, lead, body-without-lead, full)."""
    t_str = str(title or "").strip()
    b_str = str(body or "").strip()
    b_words = b_str.split()

    if mode == "headline_only":
        return t_str
    if mode == "lead_paragraph_only":
        return " ".join(b_words[:lead_max_words])
    if mode == "body_without_lead":
        rem = b_words[lead_max_words:]
        return " ".join(rem) if rem else b_str
    if mode == "full_text":
        return f"{t_str} {b_str}".strip()
    raise ValueError(
        f"Unsupported structural ablation mode '{mode}'. "
        "Supported: 'headline_only', 'lead_paragraph_only', 'body_without_lead', 'full_text'."
    )


def evaluate_interventions(
    df: pd.DataFrame,
    predict_fn: Callable[[List[str]], np.ndarray],
    config_path: str = "configs/interventions.yaml",
    target_labels: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run all configured interventions on a DataFrame and compute Macro-F1 deltas and flip rates."""
    import yaml
    from src.data.dataset import map_labels

    cfg: Dict[str, Any] = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    int_cfg = cfg.get("interventions", {})

    if "label_id" not in df.columns:
        df_mapped, _ = map_labels(df)
    else:
        df_mapped = df
    y_true = df_mapped["label_id"].to_numpy(dtype=int)
    labels = target_labels or [0, 1, 2]

    titles = df_mapped["title"].fillna("").astype(str).tolist()
    bodies = df_mapped["text"].fillna("").astype(str).tolist()
    base_texts = [f"{t} {b}".strip() for t, b in zip(titles, bodies)]

    base_preds = np.asarray(predict_fn(base_texts), dtype=int)
    base_f1 = float(f1_score(y_true, base_preds, average="macro", labels=labels, zero_division=0.0))

    variants: Dict[str, List[str]] = {}

    pub_c = int_cfg.get("publisher_stripping", {})
    if pub_c.get("enabled", True):
        variants["publisher_stripping"] = [
            strip_publisher_markers(
                txt,
                patterns=pub_c.get("regex_patterns"),
                replace_token=pub_c.get("replace_token", "[STRIPPED_SOURCE]"),
            )
            for txt in base_texts
        ]

    bp_c = int_cfg.get("boilerplate_stripping", {})
    if bp_c.get("enabled", True):
        variants["boilerplate_stripping"] = [
            strip_boilerplate(
                txt,
                patterns=bp_c.get("regex_patterns"),
                replace_token=bp_c.get("replace_token", " "),
            )
            for txt in base_texts
        ]

    ner_c = int_cfg.get("named_entity_masking", {})
    if ner_c.get("enabled", True):
        variants["named_entity_masking"] = [
            mask_named_entities(
                txt,
                target_entity_types=ner_c.get("target_entity_types", ("PERS", "ORG", "LOC")),
                mask_token=ner_c.get("mask_token", "[MASK]"),
            )
            for txt in base_texts
        ]

    ortho_c = int_cfg.get("orthographic_normalization", {})
    if ortho_c.get("enabled", True):
        variants["orthographic_normalization"] = [
            normalize_arabic_orthography(txt) for txt in base_texts
        ]

    pol_c = int_cfg.get("polarity_inversion", {})
    if pol_c.get("enabled", True):
        lex_path = pol_c.get("lexicon_path", "data/lexicons/arabic_sentiment_lexicon.tsv")
        variants["polarity_inversion"] = [
            apply_polarity_intervention(
                txt,
                lexicon_path=lex_path,
                action=pol_c.get("action", "invert"),
                mask_token=pol_c.get("mask_token", "[NEUTRAL]"),
            )
            for txt in base_texts
        ]

    struct_c = int_cfg.get("structural_ablations", {})
    if struct_c.get("enabled", True):
        max_w = int(struct_c.get("lead_paragraph_max_words", 100))
        for mode in struct_c.get("modes", ["headline_only", "lead_paragraph_only", "body_without_lead"]):
            if mode == "full_text":
                continue
            variants[f"structural_{mode}"] = [
                apply_structural_ablation(t, b, mode=mode, lead_max_words=max_w)
                for t, b in zip(titles, bodies)
            ]

    report_items: Dict[str, Any] = {}
    for vname, vtexts in variants.items():
        vpreds = np.asarray(predict_fn(vtexts), dtype=int)
        vf1 = float(f1_score(y_true, vpreds, average="macro", labels=labels, zero_division=0.0))
        flip_rate = float((vpreds != base_preds).mean()) if len(base_preds) > 0 else 0.0
        report_items[vname] = {
            "macro_f1": vf1,
            "delta_macro_f1": float(vf1 - base_f1),
            "prediction_flip_rate": flip_rate,
        }

    return {
        "n_samples": len(df_mapped),
        "baseline_macro_f1": base_f1,
        "interventions": report_items,
    }


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """CLI entry point for `python -m src.evaluation.interventions`."""
    parser = argparse.ArgumentParser(description="Evaluate model sensitivity under controlled feature interventions.")
    parser.add_argument("--config", default="configs/interventions.yaml", help="Path to interventions YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Optional model checkpoint (.pt or ONNX dir).")
    parser.add_argument("--model_name", default=None, help="Optional HuggingFace model name if checkpoint is a Transformer .pt.")
    parser.add_argument("--split", default="data/splits/test_src.parquet", help="Path to evaluation split parquet or csv.")
    parser.add_argument("--output", default="results/interventions_report.json", help="Output JSON report path.")
    args = parser.parse_args(argv)

    if not os.path.exists(args.split):
        raise FileNotFoundError(f"Evaluation split file not found: '{args.split}'")

    df = pd.read_csv(args.split) if args.split.endswith(".csv") else pd.read_parquet(args.split)

    if args.checkpoint and os.path.exists(args.checkpoint) and args.model_name:
        import torch
        from transformers import AutoTokenizer
        from src.models.transformer_clf import TransformerClassifier
        from src.training.trainer import safe_torch_load

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = TransformerClassifier(args.model_name, num_classes=3).to(device)
        blob = safe_torch_load(args.checkpoint, map_location=device)
        model.load_state_dict(blob.get("model_state_dict", blob) if isinstance(blob, dict) else blob)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)

        def _predict_fn(texts: List[str]) -> np.ndarray:
            preds = []
            with torch.no_grad():
                for i in range(0, len(texts), 32):
                    enc = tokenizer(
                        texts[i : i + 32],
                        padding="max_length",
                        truncation=True,
                        max_length=128,
                        return_tensors="pt",
                    )
                    logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                    preds.extend(logits.argmax(dim=1).cpu().tolist())
            return np.array(preds, dtype=int)

    elif os.path.exists(os.path.join("docs", "model.onnx")) and os.path.exists(os.path.join("docs", "deployment_manifest.json")):
        from src.inference.pipeline import CredibilityPipeline

        pipe = CredibilityPipeline("docs")

        def _predict_fn(texts: List[str]) -> np.ndarray:
            return np.array([pipe.predict(t)["predicted_class"] for t in texts], dtype=int)

    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from src.data.dataset import map_labels

        df_m, _ = map_labels(df)
        base_t = (df_m["title"].fillna("").astype(str) + " " + df_m["text"].fillna("").astype(str)).tolist()
        vec = TfidfVectorizer(max_features=2000)
        X = vec.fit_transform(base_t)
        clf = LogisticRegression(max_iter=500).fit(X, df_m["label_id"].to_numpy())

        def _predict_fn(texts: List[str]) -> np.ndarray:
            return clf.predict(vec.transform(texts))

    res = evaluate_interventions(df, _predict_fn, config_path=args.config)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved interventions evaluation report to {args.output}")
    return res


if __name__ == "__main__":
    main()
