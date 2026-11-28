import numpy as np
import pandas as pd
import pytest

from src.data.dataset import (
    ID_TO_LABEL,
    LABEL_ORDER,
    LABEL_TO_ID,
    build_label_map,
    map_labels,
)
from src.data.loader import (
    validate_articles_payload,
    validate_corpus_dataframe,
    validate_source_id,
    validate_sources_mapping,
)
from src.pipelines import _load_splits


def test_canonical_label_constants():
    """The mechanistic justification for this step is: verifying that the global canonical
    label mapping assigns fixed IDs (credible=0, not credible=1, undecided=2) independent
    of runtime data.
    """
    assert LABEL_ORDER == ["credible", "not credible", "undecided"]
    assert LABEL_TO_ID == {"credible": 0, "not credible": 1, "undecided": 2}
    assert ID_TO_LABEL == {0: "credible", 1: "not credible", 2: "undecided"}
    assert build_label_map() == LABEL_TO_ID


@pytest.mark.parametrize(
    "present_labels",
    [
        ["credible"],
        ["not credible"],
        ["undecided"],
        ["credible", "not credible"],
        ["credible", "undecided"],
        ["not credible", "undecided"],
        ["undecided", "not credible", "credible"],
    ],
)
def test_missing_class_combinations_preserve_canonical_ids(present_labels):
    """The mechanistic justification for this step is: testing every possible 1-class,
    2-class, and permuted 3-class subset to guarantee that omitted classes never shift
    remaining class indices.
    """
    df = pd.DataFrame({
        "source": [f"source_{i + 1}" for i in range(len(present_labels))],
        "label": present_labels,
        "title": [f"title {i}" for i in range(len(present_labels))],
        "text": [f"text {i}" for i in range(len(present_labels))],
    })
    mapped_df, id_to_label = map_labels(df)
    assert id_to_label == ID_TO_LABEL
    for idx, lbl in enumerate(present_labels):
        assert int(mapped_df["label_id"].iloc[idx]) == LABEL_TO_ID[lbl]


def test_unexpected_and_null_labels_rejected():
    """The mechanistic justification for this step is: ensuring unknown or null labels
    fail fast with a ValueError rather than producing NaN or corrupted label IDs.
    """
    bad_df = pd.DataFrame({"label": ["credible", "fabricated_class"]})
    with pytest.raises(ValueError, match="Unexpected label"):
        map_labels(bad_df)

    null_df = pd.DataFrame({"label": ["credible", None]})
    with pytest.raises(ValueError, match="null/NaN"):
        map_labels(null_df)

    with pytest.raises(ValueError, match="Unexpected label"):
        build_label_map(["credible", "unknown_label"])


def test_load_splits_preserves_canonical_ids_across_partitions(tmp_path):
    """The mechanistic justification for this step is: verifying that _load_splits()
    assigns identical class IDs across train, val, and test even when val and test omit
    classes present in train.
    """
    train_df = pd.DataFrame({
        "source": ["source_1", "source_2", "source_3"],
        "label": ["credible", "not credible", "undecided"],
        "title": ["t1", "t2", "t3"],
        "text": ["b1", "b2", "b3"],
    })
    val_df = pd.DataFrame({
        "source": ["source_4", "source_5"],
        "label": ["not credible", "undecided"],
        "title": ["t4", "t5"],
        "text": ["b4", "b5"],
    })
    test_df = pd.DataFrame({
        "source": ["source_6"],
        "label": ["undecided"],
        "title": ["t6"],
        "text": ["b6"],
    })

    train_df.to_parquet(tmp_path / "train_src.parquet", index=False)
    val_df.to_parquet(tmp_path / "val_src.parquet", index=False)
    test_df.to_parquet(tmp_path / "test_src.parquet", index=False)

    loaded = _load_splits(tmp_path, kinds=("src",))
    tr_m, va_m, te_m = loaded["src"]

    assert tr_m["label_id"].tolist() == [0, 1, 2]
    assert va_m["label_id"].tolist() == [1, 2]
    assert te_m["label_id"].tolist() == [2]


def test_loader_data_contracts_and_path_traversal_guard(tmp_path):
    """The mechanistic justification for this step is: verifying that source identifiers
    and JSON payloads are validated against path traversal and malformed schemas.
    """
    assert validate_source_id("source_101", dataset_root=str(tmp_path)) == "source_101"

    for bad_id in ["../etc/passwd", "source_1/../../secret", "", "source with spaces", "src$1"]:
        with pytest.raises(ValueError):
            validate_source_id(bad_id, dataset_root=str(tmp_path))

    valid_map = validate_sources_mapping({"source_1": "credible", "source_2": "not credible"})
    assert valid_map["source_1"] == "credible"

    with pytest.raises(ValueError, match="invalid label"):
        validate_sources_mapping({"source_1": "invalid_label"})

    with pytest.raises(ValueError, match="non-empty JSON object"):
        validate_sources_mapping({})

    articles = validate_articles_payload({"articles": [{"title": "t", "text": "b"}]}, "source_1")
    assert len(articles) == 1

    with pytest.raises(ValueError):
        validate_articles_payload({"wrong_key": []}, "source_1")

    valid_df = pd.DataFrame({
        "source": ["source_1"],
        "label": ["credible"],
        "title": ["عنوان"],
        "text": ["نص الخبر"],
    })
    validate_corpus_dataframe(valid_df)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_corpus_dataframe(pd.DataFrame({"source": ["source_1"]}))
