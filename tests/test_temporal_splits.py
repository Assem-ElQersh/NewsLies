import pandas as pd
import pytest

from src.data.splits import (
    source_temporal_split,
    temporal_split,
    validate_split_invariants,
)


def _make_temporal_dataset(n: int = 100) -> pd.DataFrame:
    base_date = pd.Timestamp("2023-01-01", tz="UTC")
    dates = [base_date + pd.Timedelta(days=i) for i in range(n)]
    sources = [f"source_{i % 6 + 1}" for i in range(n)]
    labels_cycle = ["credible", "not credible", "undecided"]
    labels = [labels_cycle[(i % 6) % 3] for i in range(n)]
    return pd.DataFrame({
        "article_id": [f"art_{i:04d}" for i in range(n)],
        "source": sources,
        "label": labels,
        "published_date": dates,
        "title": [f"عنوان {i}" for i in range(n)],
        "text": [f"نص المقال {i}" for i in range(n)],
        "dup_group_id": [None] * n,
        "near_duplicate_cluster_id": [-1] * n,
    })


def test_temporal_split_chronological_boundaries():
    """The mechanistic justification for this step is: asserting that train, val,
    and test strictly respect temporal ordering without future data leaking into train.
    """
    df = _make_temporal_dataset(100)
    train, val, test = temporal_split(df, min_coverage=0.5, as_of_timestamp="2026-01-01T00:00:00Z")

    assert train["published_date"].max() <= val["published_date"].min()
    assert val["published_date"].max() <= test["published_date"].min()
    assert len(train) + len(val) + len(test) == 100


def test_temporal_attrition_reporting_and_filtering(capsys):
    """The mechanistic justification for this step is: verifying that missing,
    unparseable, and future dates are accurately counted against a deterministic
    as_of_timestamp and that true retention percentage is reported without warnings.
    """
    df = _make_temporal_dataset(100)
    df["published_date"] = df["published_date"].astype(object)
    # Inject 20 missing dates
    df.loc[0:19, "published_date"] = None
    # Inject 10 unparseable dates
    df.loc[20:29, "published_date"] = "not_a_real_date_string"
    # Inject 10 future dates relative to 2026-01-01T00:00:00Z
    future_date = pd.Timestamp("2028-06-01", tz="UTC")
    df.loc[30:39, "published_date"] = future_date

    # 40 invalid rows, 60 valid rows => 60.0% retention
    train_st, val_st, test_st = source_temporal_split(
        df, seed=42, min_coverage=0.40, as_of_timestamp="2026-01-01T00:00:00Z"
    )
    captured = capsys.readouterr().out

    assert "Original sample count: 100" in captured
    assert "Missing-date count: 20" in captured
    assert "Invalid-date count: 10" in captured
    assert "Future-date count: 10" in captured
    assert "Retained sample count: 60 (60.00%)" in captured
    assert len(train_st) > 0 and len(val_st) > 0 and len(test_st) > 0

    train_t, val_t, test_t = temporal_split(
        df, min_coverage=0.40, as_of_timestamp="2026-01-01T00:00:00Z"
    )
    assert len(train_t) + len(val_t) + len(test_t) == 60


def test_temporal_split_rejection_low_coverage():
    """The mechanistic justification for this step is: asserting that temporal splitting
    fails fast with an informative ValueError when usable date coverage is below threshold.
    """
    df = _make_temporal_dataset(100)
    df.loc[0:80, "published_date"] = None  # Only 19% valid

    with pytest.raises(ValueError, match="usable dates"):
        temporal_split(df, min_coverage=0.40, as_of_timestamp="2026-01-01T00:00:00Z")


def test_source_temporal_publisher_disjointness():
    """The mechanistic justification for this step is: verifying that test publishers
    in source_temporal_split are strictly disjoint from train and validation publishers.
    """
    df = _make_temporal_dataset(100)
    train, val, test = source_temporal_split(
        df, seed=42, min_coverage=0.40, as_of_timestamp="2026-01-01T00:00:00Z"
    )

    train_sources = set(train["source"])
    val_sources = set(val["source"])
    test_sources = set(test["source"])

    assert len(train_sources & test_sources) == 0, "Train and test sources must not overlap."
    assert len(val_sources & test_sources) == 0, "Val and test sources must not overlap."
    assert train["published_date"].max() <= val["published_date"].min()
    assert train["published_date"].max() <= test["published_date"].min()
    assert test["published_date"].min() >= val["published_date"].min()


def test_temporal_split_duplicate_crossing_cutoffs_preserves_chronology():
    """The mechanistic justification for this step is: testing the adversarial case where
    duplicate clusters span across the train/val and val/test temporal cutoffs, verifying
    that both strict chronology (train_max <= val_min and val_max <= test_min) and zero
    duplicate leakage hold simultaneously.
    """
    df = _make_temporal_dataset(100)
    # Cluster 1 spans train (row 10, day 10) and test (row 90, day 90)
    df.loc[[10, 90], "dup_group_id"] = "dup_span_train_test"
    # Cluster 2 spans train (row 20, day 20) and val (row 75, day 75) via near-dup
    df.loc[[20, 75], "near_duplicate_cluster_id"] = 77

    # Under boundary_policy='reject', must fail fast
    with pytest.raises(ValueError, match="duplicate clusters cross chronological cutoffs"):
        temporal_split(
            df,
            min_coverage=0.5,
            as_of_timestamp="2026-01-01T00:00:00Z",
            boundary_policy="reject",
        )

    # Under default boundary_policy='exclude', boundary-spanning clusters are excluded
    # so neither chronology nor duplicate isolation is violated
    train, val, test = temporal_split(
        df,
        min_coverage=0.5,
        as_of_timestamp="2026-01-01T00:00:00Z",
        boundary_policy="exclude",
    )

    assert train["published_date"].max() <= val["published_date"].min()
    assert val["published_date"].max() <= test["published_date"].min()
    assert len(train) + len(val) + len(test) == 96

    inv = validate_split_invariants(
        train, val, test, split_name="temporal", full_df=df, check_chronology=True
    )
    assert inv["duplicate_groups_crossing_splits"] == 0
    assert inv["date_boundary_violations"] == 0


def test_source_temporal_split_duplicate_crossing_cutoffs_preserves_chronology():
    """The mechanistic justification for this step is: verifying that source_temporal_split
    preserves publisher disjointness, duplicate containment, and strict chronological
    ordering even when duplicate clusters span across publishers and time cutoffs.
    """
    df = _make_temporal_dataset(120)
    # Cross-publisher duplicate spanning early (row 5) and late (row 110)
    df.loc[[5, 110], "dup_group_id"] = "dup_cross_src_time"
    # Intra-publisher duplicate spanning train window (row 12) and val window (row 108)
    s_12 = df.loc[12, "source"]
    late_same_src = df[(df["source"] == s_12) & (df.index > 100)].index[0]
    df.loc[[12, late_same_src], "near_duplicate_cluster_id"] = 88

    train, val, test = source_temporal_split(
        df,
        seed=42,
        num_candidates=100,
        min_coverage=0.5,
        as_of_timestamp="2026-01-01T00:00:00Z",
        boundary_policy="exclude",
    )

    assert train["published_date"].max() <= val["published_date"].min()
    assert train["published_date"].max() <= test["published_date"].min()
    assert test["published_date"].min() >= val["published_date"].min()

    inv = validate_split_invariants(
        train,
        val,
        test,
        split_name="source_temporal",
        full_df=df,
        check_source_temporal=True,
    )
    assert inv["duplicate_groups_crossing_splits"] == 0
    assert inv["source_overlap_count"] == 0
    assert inv["date_boundary_violations"] == 0


def test_temporal_splits_deterministic_as_of_timestamp():
    """The mechanistic justification for this step is: confirming that explicit
    as_of_timestamp makes temporal_split and source_temporal_split deterministic across
    executions.
    """
    df = _make_temporal_dataset(100)
    df.loc[95:99, "published_date"] = pd.Timestamp("2025-06-01", tz="UTC")

    # With cutoff in 2024, rows 95..99 are treated as future-dated and excluded (95 retained)
    tr1, va1, te1 = temporal_split(df, as_of_timestamp="2024-01-01T00:00:00Z")
    assert len(tr1) + len(va1) + len(te1) == 95

    # With cutoff in 2026, rows 95..99 are retained (100 retained)
    tr2, va2, te2 = temporal_split(df, as_of_timestamp="2026-01-01T00:00:00Z")
    assert len(tr2) + len(va2) + len(te2) == 100
