from typing import Dict, Iterable, Optional, Tuple
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_ORDER = ["credible", "not credible", "undecided"]
LABEL_TO_ID: Dict[str, int] = {
    "credible": 0,
    "not credible": 1,
    "undecided": 2,
}
ID_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_ID.items()}


def build_label_map(labels: Optional[Iterable] = None) -> Dict[str, int]:
    """The mechanistic justification for this step is: enforcing a single canonical,
    partition-invariant mapping from class names to integer IDs prevents label index
    shifting when validation or test splits omit one or more credibility classes.
    """
    if labels is not None:
        for lbl in labels:
            if pd.isna(lbl):
                raise ValueError("Null/NaN label encountered while validating label map.")
            s_lbl = str(lbl)
            if s_lbl not in LABEL_TO_ID:
                raise ValueError(
                    f"Unexpected label '{s_lbl}'. Allowed labels: {LABEL_ORDER}"
                )
    return dict(LABEL_TO_ID)


def map_labels(df: pd.DataFrame, label_col: str = "label") -> Tuple[pd.DataFrame, Dict[int, str]]:
    """The mechanistic justification for this step is: applying the canonical global
    LABEL_TO_ID dictionary identically across train, validation, and test DataFrames
    guarantees that class indices remain invariant under arbitrary class omission.
    """
    if label_col not in df.columns:
        raise ValueError(f"Column '{label_col}' is missing from DataFrame.")
    if df[label_col].isna().any():
        raise ValueError("DataFrame contains null/NaN labels.")

    str_labels = df[label_col].astype(str)
    invalid = sorted(set(str_labels.unique()) - set(LABEL_TO_ID.keys()))
    if invalid:
        raise ValueError(
            f"Unexpected label values {invalid}. Allowed canonical labels: {LABEL_ORDER}"
        )

    out = df.copy()
    out["label_id"] = str_labels.map(LABEL_TO_ID).astype(int)
    return out, dict(ID_TO_LABEL)


class ClassicalDataset(Dataset):
    """Dataset for LSTM and BiGRU baselines."""

    def __init__(self, texts, labels, vocab: Dict[str, int], max_len: int = 256):
        self.texts = pd.Series(texts).reset_index(drop=True)
        self.labels = pd.Series(labels).reset_index(drop=True)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def encode_text(self, text: str) -> Tuple[list, list]:
        words = str(text).split()[: self.max_len]
        unk_id = self.vocab.get("<UNK>", 1)
        pad_id = self.vocab.get("<PAD>", 0)
        token_ids = [self.vocab.get(w, unk_id) for w in words]
        mask = [1] * len(token_ids)
        if len(token_ids) < self.max_len:
            pad_len = self.max_len - len(token_ids)
            token_ids += [pad_id] * pad_len
            mask += [0] * pad_len
        return token_ids, mask

    def __getitem__(self, idx):
        token_ids, _ = self.encode_text(self.texts.iloc[idx])
        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(int(self.labels.iloc[idx]), dtype=torch.long),
        )


class TransformerDataset(Dataset):
    """Dataset for AraBERT / CAMeLBERT / MARBERT / XLM-R fine-tuning."""

    def __init__(self, texts, labels, tokenizer, max_len: int = 512):
        self.texts = pd.Series(texts).reset_index(drop=True)
        self.labels = pd.Series(labels).reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts.iloc[idx]),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels.iloc[idx]), dtype=torch.long),
        }


class PairedDistillationDataset(Dataset):
    """The mechanistic justification for this step is: providing separate, native token-ID
    views for the pretrained Transformer teacher and the vocabulary-indexed BiGRU/classical
    student prevents vocabulary index collisions and embedding out-of-range faults during
    knowledge distillation.
    """

    def __init__(
        self,
        texts,
        labels,
        teacher_tokenizer,
        student_vocab: Dict[str, int],
        teacher_max_len: int = 128,
        student_max_len: int = 128,
        student_texts=None,
    ):
        self.teacher_texts = pd.Series(texts).reset_index(drop=True)
        self.student_texts = (
            pd.Series(student_texts).reset_index(drop=True)
            if student_texts is not None
            else self.teacher_texts
        )
        self.labels = pd.Series(labels).reset_index(drop=True)
        if len(self.teacher_texts) != len(self.labels) or len(self.student_texts) != len(self.labels):
            raise ValueError("Texts and labels must have identical lengths in PairedDistillationDataset.")
        self.teacher_tokenizer = teacher_tokenizer
        self.student_vocab = student_vocab
        self.teacher_max_len = teacher_max_len
        self.student_max_len = student_max_len

    def __len__(self):
        return len(self.labels)

    def _encode_student(self, text: str) -> Tuple[list, list]:
        words = str(text).split()[: self.student_max_len]
        unk_id = self.student_vocab.get("<UNK>", 1)
        pad_id = self.student_vocab.get("<PAD>", 0)
        token_ids = [self.student_vocab.get(w, unk_id) for w in words]
        mask = [1] * len(token_ids)
        if len(token_ids) < self.student_max_len:
            pad_len = self.student_max_len - len(token_ids)
            token_ids += [pad_id] * pad_len
            mask += [0] * pad_len
        return token_ids, mask

    def __getitem__(self, idx):
        t_enc = self.teacher_tokenizer(
            str(self.teacher_texts.iloc[idx]),
            max_length=self.teacher_max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        s_ids, s_mask = self._encode_student(self.student_texts.iloc[idx])
        return {
            "teacher_input_ids": t_enc["input_ids"].squeeze(0),
            "teacher_attention_mask": t_enc["attention_mask"].squeeze(0),
            "student_input_ids": torch.tensor(s_ids, dtype=torch.long),
            "student_attention_mask": torch.tensor(s_mask, dtype=torch.long),
            "labels": torch.tensor(int(self.labels.iloc[idx]), dtype=torch.long),
        }


def build_vocab(texts, vocab_size: int = 30000, seed: int = 42, sample_n: int = 100000) -> Dict[str, int]:
    from collections import Counter

    texts_series = pd.Series(texts)
    if sample_n and len(texts_series) > sample_n:
        texts_series = texts_series.sample(n=sample_n, random_state=seed)
    words = " ".join(texts_series.astype(str)).split()
    most_common = Counter(words).most_common(max(0, vocab_size - 2))
    vocab = {w: i + 2 for i, (w, _) in enumerate(most_common)}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    return vocab
