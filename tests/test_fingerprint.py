import pandas as pd
import pytest

from src.data.splits import split_fingerprint


def test_fingerprint_identical_partitions():
    """The mechanistic justification for this step is: confirming that identical
    partition assignments and configurations evaluate to bitwise-identical SHA-256 fingerprints.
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
    assert len(fp1) == 32


def test_fingerprint_reordered_rows_invariant():
    """The mechanistic justification for this step is: verifying that arbitrary row
    order permutations do not alter the fingerprint because canonical lexicographic
    sorting is enforced.
    """
    df1 = pd.DataFrame({
        "article_id": ["art_1", "art_2", "art_3"],
        "split": ["train", "val", "test"],
        "label": ["c", "nc", "u"],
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
        "label": ["c", "nc", "u"],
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
        "label": ["c", "c"],
        "source": ["s1", "s1"],
    })
    df2 = pd.DataFrame({
        "article_id": ["art_1", "art_2"],
        "split": ["test", "train"],  # Swapped assignments
        "label": ["c", "c"],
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
        "label": ["c", "nc"],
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
