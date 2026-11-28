import pandas as pd
import pytest

from src.data.splits import source_temporal_split, temporal_split


def _make_temporal_dataset(n: int = 100) -> pd.DataFrame:
    base_date = pd.Timestamp("2023-01-01", tz="UTC")
    dates = [base_date + pd.Timedelta(days=i) for i in range(n)]
    sources = [f"source_{i % 5 + 1}" for i in range(n)]
    labels = ["credible" if i % 2 == 0 else "not credible" for i in range(n)]
    return pd.DataFrame({
        "article_id": [f"art_{i}" for i in range(n)],
        "source": sources,
        "label": labels,
        "published_date": dates,
        "title": [f"عنوان {i}" for i in range(n)],
        "text": [f"نص المقال {i}" for i in range(n)],
    })


def test_temporal_split_chronological_boundaries():
    """The mechanistic justification for this step is: asserting that train, val,
    and test strictly respect temporal ordering without future data leaking into train.
    """
    df = _make_temporal_dataset(100)
    train, val, test = temporal_split(df, min_coverage=0.5)

    assert train["published_date"].max() <= val["published_date"].min()
    assert val["published_date"].max() <= test["published_date"].min()
    assert len(train) + len(val) + len(test) == 100


def test_temporal_attrition_reporting_and_filtering(capsys):
    """The mechanistic justification for this step is: verifying that missing,
    unparseable, and future dates are accurately counted and that the true retention
    percentage is reported rather than 100%.
    """
    df = _make_temporal_dataset(100)
    # Inject 20 missing dates
    df.loc[0:19, "published_date"] = None
    # Inject 10 unparseable dates
    df.loc[20:29, "published_date"] = "not_a_real_date_string"
    # Inject 10 future dates
    future_date = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=500)
    df.loc[30:39, "published_date"] = future_date

    # 40 invalid rows, 60 valid rows => 60.0% retention
    train_st, val_st, test_st = source_temporal_split(df, seed=42, min_coverage=0.40)
    captured = capsys.readouterr().out

    assert "Original sample count: 100" in captured
    assert "Missing-date count: 20" in captured
    assert "Invalid-date count: 10" in captured
    assert "Future-date count: 10" in captured
    assert "Retained sample count: 60 (60.00%)" in captured
    assert len(train_st) > 0 and len(val_st) > 0 and len(test_st) > 0

    # In pure chronological temporal_split, all 60 valid articles are conserved
    train_t, val_t, test_t = temporal_split(df, min_coverage=0.40)
    assert len(train_t) + len(val_t) + len(test_t) == 60


def test_temporal_split_rejection_low_coverage():
    """The mechanistic justification for this step is: asserting that temporal splitting
    fails fast with an informative ValueError when usable date coverage is below threshold.
    """
    df = _make_temporal_dataset(100)
    df.loc[0:80, "published_date"] = None  # Only 19% valid

    with pytest.raises(ValueError, match="usable dates"):
        temporal_split(df, min_coverage=0.40)


def test_source_temporal_publisher_disjointness():
    """The mechanistic justification for this step is: verifying that test publishers
    in source_temporal_split are strictly disjoint from train and validation publishers.
    """
    df = _make_temporal_dataset(100)
    train, val, test = source_temporal_split(df, seed=42, min_coverage=0.40)

    train_sources = set(train["source"])
    val_sources = set(val["source"])
    test_sources = set(test["source"])

    assert len(train_sources & test_sources) == 0, "Train and test sources must not overlap."
    assert len(val_sources & test_sources) == 0, "Val and test sources must not overlap."
