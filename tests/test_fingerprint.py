import json
import numpy as np
import pandas as pd
import pytest

from src.data.splits import fingerprint_partitions, split_fingerprint
from src.pipelines import generate_splits


def test_fingerprint_identical_partitions():
    """The mechanistic justification for this step is: confirming that identical
    partition assignments and configurations evaluate to bitwise-identical 64-character
    (256-bit) SHA-256 fingerprints.
    """
    df = pd.DataFrame({
        "article_id": ["art_1", "art_2", "art_3", "art_4"],
        "source": ["s1", "s1", "s2", "s2"],
        "label": ["credible", "not credible", "credible", "not credible"],
        "split": ["train", "train", "val", "test"],
    })
    extra = {"seed": 42, "ratios": {"train": 0.5, "val": 0.25, "test": 0.25}}

    fp1 = split_fingerprint(df, extra=extra)
    fp2 = split_fingerprint(df.copy(), extra=extra)
    assert fp1 == fp2
    assert len(fp1) == 64


def test_fingerprint_reordered_rows_invariant():
    """The mechanistic justification for this step is: verifying that arbitrary row
    order permutations do not alter the fingerprint because canonical lexicographic
    sorting is enforced.
    """
    df1 = pd.DataFrame({
        "article_id": ["art_1", "art_2", "art_3"],
        "split": ["train", "val", "test"],
        "label": ["credible", "not credible", "undecided"],
    })
    df2 = df1.sample(frac=1.0, random_state=99).reset_index(drop=True)

    fp1 = split_fingerprint(df1)
    fp2 = split_fingerprint(df2)
    assert fp1 == fp2, "Fingerprint must be invariant to row permutation."


def test_fingerprint_changed_article_membership():
    """The mechanistic justification for this step is: verifying that substituting
    an article with another produces a strictly distinct cryptographic fingerprint.
    """
    df1 = pd.DataFrame({
        "article_id": ["art_1", "art_2", "art_3"],
        "split": ["train", "val", "test"],
        "label": ["credible", "not credible", "undecided"],
    })
    df2 = df1.copy()
    df2.at[0, "article_id"] = "art_999"

    fp1 = split_fingerprint(df1)
    fp2 = split_fingerprint(df2)
    assert fp1 != fp2, "Fingerprint must change when article ID changes."


def test_fingerprint_swapped_split_membership():
    """The mechanistic justification for this step is: verifying that swapping split
    assignments between two articles alters the fingerprint, preventing partition drift.
    """
    df1 = pd.DataFrame({
        "article_id": ["art_1", "art_2"],
        "split": ["train", "test"],
        "label": ["credible", "credible"],
        "source": ["s1", "s1"],
    })
    df2 = pd.DataFrame({
        "article_id": ["art_1", "art_2"],
        "split": ["test", "train"],
        "label": ["credible", "credible"],
        "source": ["s1", "s1"],
    })

    fp1 = split_fingerprint(df1)
    fp2 = split_fingerprint(df2)
    assert fp1 != fp2, "Fingerprint must change when split assignments are swapped."


def test_fingerprint_changed_configuration():
    """The mechanistic justification for this step is: verifying that differing
    preprocessing or split configuration metadata changes the resulting fingerprint.
    """
    df = pd.DataFrame({
        "article_id": ["art_1", "art_2"],
        "split": ["train", "val"],
        "label": ["credible", "not credible"],
    })

    fp1 = split_fingerprint(df, extra={"seed": 42})
    fp2 = split_fingerprint(df, extra={"seed": 43})
    assert fp1 != fp2, "Fingerprint must change when configuration metadata changes."


def test_fingerprint_fallback_content_hash():
    """The mechanistic justification for this step is: verifying that DataFrames lacking
    explicit article IDs compute deterministic content-based fingerprints from title and text.
    """
    df1 = pd.DataFrame({
        "title": ["عنوان الخبر الأول", "عنوان الخبر الثاني"],
        "text": ["المحتوى الأول", "المحتوى الثاني"],
        "split": ["train", "test"],
        "label": ["credible", "not credible"],
    })
    df2 = pd.DataFrame({
        "title": ["عنوان الخبر الأول", "عنوان الخبر الثاني المعدل"],
        "text": ["المحتوى الأول", "المحتوى الثاني"],
        "split": ["train", "test"],
        "label": ["credible", "not credible"],
    })

    fp1 = split_fingerprint(df1)
    fp2 = split_fingerprint(df2)
    assert fp1 != fp2, "Fingerprint must detect textual changes when article_id is absent."


def test_fingerprint_requires_split_column_when_enforced():
    """The mechanistic justification for this step is: ensuring that manifest builders
    cannot accidentally fingerprint a DataFrame missing explicit split labels.
    """
    df = pd.DataFrame({"article_id": ["art_1", "art_2"], "label": ["credible", "not credible"]})
    with pytest.raises(ValueError, match="explicit 'split' column"):
        split_fingerprint(df, require_split_col=True)


def test_generate_splits_manifest_encodes_all_partitions(tmp_path):
    """The mechanistic justification for this step is: testing the full generate_splits()
    pipeline end-to-end and verifying that split_manifest.json fingerprints encode all
    three partitions (train, val, and test) rather than only train or unlabelled concatenations.
    """
    n = 180
    base_date = pd.Timestamp("2023-01-01", tz="UTC")
    labels_cycle = ["credible", "not credible", "undecided"]
    sources = [f"source_{(i % 18) + 1}" for i in range(n)]
    # Each source maps deterministically to one label
    src_to_lbl = {f"source_{s}": labels_cycle[(s - 1) % 3] for s in range(1, 19)}
    df = pd.DataFrame({
        "article_id": [f"art_{i:04d}" for i in range(n)],
        "source": sources,
        "label": [src_to_lbl[s] for s in sources],
        "title": [f"عنوان خبر رقم {i}" for i in range(n)],
        "text": [f"نص تفصيلي للخبر رقم {i} لاختبار التجزئة الكاملة." for i in range(n)],
        "published_date": [base_date + pd.Timedelta(days=i) for i in range(n)],
        "dup_group_id": [None] * n,
        "near_duplicate_cluster_id": [-1] * n,
    })
    annotated_file = tmp_path / "_annotated_full.parquet"
    df.to_parquet(annotated_file, index=False)

    manifest = generate_splits(
        seed=42,
        out_dir=str(tmp_path),
        num_candidates=200,
        class_tolerance=0.15,
        annotated_path=str(annotated_file),
        as_of_timestamp="2026-01-01T00:00:00Z",
    )

    manifest_file = tmp_path / "split_manifest.json"
    metadata_file = tmp_path / "split_metadata.json"
    assert manifest_file.exists()
    assert metadata_file.exists()
    saved_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    for family, short in [
        ("random", "rand"),
        ("source_disjoint", "src"),
        ("temporal", "tmp"),
        ("source_temporal", "st"),
    ]:
        tr = pd.read_parquet(tmp_path / f"train_{short}.parquet")
        va = pd.read_parquet(tmp_path / f"val_{short}.parquet")
        te = pd.read_parquet(tmp_path / f"test_{short}.parquet")
        expected_fp = fingerprint_partitions(
            tr, va, te, extra=saved_manifest[family]["extra"]
        )
        actual_fp = saved_manifest[family]["fingerprint"]
        assert len(actual_fp) == 64
        assert actual_fp == expected_fp, f"Manifest fingerprint mismatch for {family}"

        # Swapping one row between val and test MUST change the fingerprint
        va_mut = va.copy()
        te_mut = te.copy()
        row_va = va_mut.iloc[[0]].copy()
        row_te = te_mut.iloc[[0]].copy()
        va_mut.iloc[0] = row_te.iloc[0]
        te_mut.iloc[0] = row_va.iloc[0]
        mutated_fp = fingerprint_partitions(
            tr, va_mut, te_mut, extra=saved_manifest[family]["extra"]
        )
        assert mutated_fp != actual_fp, (
            f"Swapping val and test membership failed to alter {family} fingerprint!"
        )
