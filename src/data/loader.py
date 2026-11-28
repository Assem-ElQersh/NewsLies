import hashlib
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data.dataset import LABEL_ORDER, LABEL_TO_ID

_SAFE_SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _candidate_paths() -> List[str]:
    return [
        "data/AFND/AFND",
        "/kaggle/input/arabic-fake-news-dataset-afnd",
        "/kaggle/input/arabic-fake-news-dataset-afnd/AFND",
        "/kaggle/input/datasets/murtadhayaseen/arabic-fake-news-dataset-afnd/AFND",
    ]


def get_dataset_path(base_path: Optional[str] = None) -> str:
    """Locate the AFND root (directory containing sources.json), trying known layouts."""
    candidates = [base_path] if base_path else _candidate_paths()
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "sources.json")):
            return cand
    if not base_path and os.path.isdir("/kaggle/input"):
        for dirpath, dirnames, files in os.walk("/kaggle/input"):
            if "sources.json" in files:
                return dirpath
    raise FileNotFoundError(
        "AFND not found. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + " -- pass base_path explicitly or place the dataset under data/AFND/AFND."
    )


def validate_source_id(source_id: Any, dataset_root: Optional[str] = None) -> str:
    """The mechanistic justification for this step is: validating source identifiers
    against a strict alphanumeric whitelist and verifying canonical path containment
    prevents directory traversal and malformed path construction during ingestion.
    """
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError(f"Source identifier must be a non-empty string, got: {source_id!r}")
    if not _SAFE_SOURCE_ID_RE.match(source_id):
        raise ValueError(
            f"Invalid source identifier '{source_id}': must match ^[A-Za-z0-9_-]+$"
        )
    if dataset_root is not None:
        root_real = os.path.realpath(dataset_root)
        target_real = os.path.realpath(os.path.join(dataset_root, source_id, "scraped_articles.json"))
        if not (target_real == root_real or target_real.startswith(root_real + os.sep)):
            raise ValueError(
                f"Path traversal detected for source_id '{source_id}' outside {root_real}"
            )
    return source_id


def validate_sources_mapping(sources_mapping: Any) -> Dict[str, str]:
    """The mechanistic justification for this step is: enforcing an explicit JSON schema
    contract on sources.json ensures that all publishers map to valid canonical credibility
    labels before any article ingestion begins.
    """
    if not isinstance(sources_mapping, dict) or len(sources_mapping) == 0:
        raise ValueError("sources.json must contain a non-empty JSON object mapping source_id -> label.")
    validated: Dict[str, str] = {}
    for raw_src, raw_lbl in sources_mapping.items():
        src = validate_source_id(raw_src)
        if not isinstance(raw_lbl, str) or raw_lbl not in LABEL_TO_ID:
            raise ValueError(
                f"Source '{src}' has invalid label '{raw_lbl}'. Allowed labels: {LABEL_ORDER}"
            )
        validated[src] = raw_lbl
    return validated


def validate_articles_payload(data: Any, source_id: str) -> List[Dict[str, Any]]:
    """Validate structure of a per-source scraped_articles.json payload."""
    if isinstance(data, dict):
        if "articles" not in data or not isinstance(data["articles"], list):
            raise ValueError(
                f"scraped_articles.json for '{source_id}' must contain an 'articles' list."
            )
        articles = data["articles"]
    elif isinstance(data, list):
        articles = data
    else:
        raise ValueError(
            f"scraped_articles.json for '{source_id}' must be a JSON object or array."
        )
    for idx, item in enumerate(articles):
        if not isinstance(item, dict):
            raise ValueError(
                f"Article index {idx} in source '{source_id}' is not a JSON object."
            )
    return articles


def parse_dates_utc(series: pd.Series) -> pd.Series:
    """Parse timestamps into UTC without triggering dateutil format fallback warnings."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC")
    try:
        return pd.to_datetime(series, format="ISO8601", errors="coerce", utc=True)
    except (ValueError, TypeError):
        return pd.to_datetime(series, format="mixed", errors="coerce", utc=True)


def validate_corpus_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """The mechanistic justification for this step is: enforcing an explicit data contract
    on corpus DataFrames verifies required schema columns, canonical label values, and
    non-empty source identifiers prior to downstream splitting or training.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    required_cols = {"source", "label", "title", "text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Corpus DataFrame is missing required columns: {sorted(missing)}")
    if len(df) > 0:
        if df["source"].isna().any():
            raise ValueError("Corpus DataFrame contains null source identifiers.")
        for s in df["source"].astype(str).unique():
            validate_source_id(s)
        if df["label"].isna().any():
            raise ValueError("Corpus DataFrame contains null labels.")
        invalid_labels = set(df["label"].astype(str).unique()) - set(LABEL_TO_ID.keys())
        if invalid_labels:
            raise ValueError(
                f"Corpus DataFrame contains non-canonical labels: {sorted(invalid_labels)}"
            )
    return df


def load_afnd(base_path: Optional[str] = None) -> pd.DataFrame:
    """Load AFND preserving all raw fields present in the article objects and
    attaching deterministic article_id identifiers.
    """
    base = get_dataset_path(base_path)
    with open(os.path.join(base, "sources.json"), encoding="utf-8") as f:
        raw_mapping = json.load(f)
    sources_mapping = validate_sources_mapping(raw_mapping)
    dataset_root = os.path.join(base, "Dataset")

    records = []
    missing_sources = 0
    label_counts = Counter()
    key_variants = Counter()

    for source_id, label in sources_mapping.items():
        validate_source_id(source_id, dataset_root=dataset_root)
        label_counts[label] += 1
        articles_file = os.path.join(dataset_root, source_id, "scraped_articles.json")
        if not os.path.exists(articles_file):
            missing_sources += 1
            continue
        with open(articles_file, encoding="utf-8") as f:
            data = json.load(f)
        articles = validate_articles_payload(data, source_id)

        for idx, article in enumerate(articles):
            date_raw = article.get("published date")
            if date_raw is None:
                date_raw = article.get("published_date")
                if date_raw is not None:
                    key_variants["published_date_fallback"] += 1
            key_variants[
                "published date"
                if "published date" in article
                else ("published_date" if "published_date" in article else "no_date_field")
            ] += 1
            title_val = article.get("title")
            text_val = article.get("text")
            content_sig = hashlib.sha256(
                f"{source_id}\t{idx}\t{title_val or ''}\t{text_val or ''}".encode("utf-8", errors="replace")
            ).hexdigest()[:12]
            article_id = article.get("article_id") or f"{source_id}_{idx:06d}_{content_sig}"
            records.append({
                "article_id": str(article_id),
                "source": str(source_id),
                "label": label,
                "title": title_val,
                "text": text_val,
                "published_date": date_raw,
            })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df["published_date"] = parse_dates_utc(df["published_date"])
        validate_corpus_dataframe(df)

    n = len(df)
    print(f"Base path: {base}")
    print(f"Articles: {n}")
    print(f"Sources in mapping: {len(sources_mapping)} | source dirs missing: {missing_sources}")
    if n > 0:
        print(f"Sources loaded: {df['source'].nunique()}")
        print(f"Articles per label: {df['label'].value_counts().to_dict()}")
        print(f"Missing title: {df['title'].isna().sum()} ({df['title'].isna().mean():.2%})")
        print(f"Missing text: {df['text'].isna().sum()} ({df['text'].isna().mean():.2%})")
        print(f"Missing/unparseable published_date: {df['published_date'].isna().sum()} ({df['published_date'].isna().mean():.2%})")
        valid_dates = df["published_date"].dropna()
        print(f"Unique dates: {valid_dates.nunique()}")
        if len(valid_dates):
            print(f"Date range: {valid_dates.min()} -> {valid_dates.max()}")
    print(f"Raw key variants observed: {dict(key_variants)}")
    return df


if __name__ == "__main__":
    load_afnd()
