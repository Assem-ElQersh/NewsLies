import numpy as np
import pandas as pd
import pytest

from src.data.splits import (
    TARGET_RATIOS,
    _assign_units_to_splits,
    _unit_keys,
    random_split,
)


def _make_dummy_dataset(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    sources = [f"source_{rng.randint(1, 10)}" for _ in range(n)]
    labels = [rng.choice(["credible", "not credible", "undecided"]) for _ in range(n)]
    titles = [f"خبر رقم {i}" for i in range(n)]
    texts = [f"تفاصيل الخبر رقم {i} مع نص تجريبي للاختبار." for i in range(n)]
    return pd.DataFrame({
        "source": sources,
        "label": labels,
        "title": titles,
        "text": texts,
    })


def test_exact_duplicates_identical_labels():
    """The mechanistic justification for this step is: verifying that exact-duplicate
    articles with identical labels are assigned to the exact same split partition.
    """
    df = _make_dummy_dataset(60)
    # Assign duplicate group to rows 5, 6, 7 with identical label
    df.loc[[5, 6, 7], "dup_group_id"] = "dup_alpha"
    df.loc[[5, 6, 7], "label"] = "credible"

    train, val, test = random_split(df, seed=42)
    split_membership = {}
    for i in [5, 6, 7]:
        if i in train.index:
            split_membership[i] = "train"
        elif i in val.index:
            split_membership[i] = "val"
        elif i in test.index:
            split_membership[i] = "test"

    assert len(set(split_membership.values())) == 1, (
        f"Exact duplicates with identical labels crossed splits: {split_membership}"
    )


def test_exact_duplicates_conflicting_labels():
    """The mechanistic justification for this step is: verifying that duplicate clusters
    containing conflicting labels (e.g. from weak publisher-level supervision) remain
    strictly indivisible and do not leak across train, validation, or test partitions.
    """
    df = _make_dummy_dataset(80)
    # Rows 10 and 11 share exact duplicate group but have conflicting labels
    df.loc[[10, 11], "dup_group_id"] = "dup_conflict"
    df.at[10, "label"] = "credible"
    df.at[11, "label"] = "not credible"

    for seed in [0, 42, 101, 777]:
        train, val, test = random_split(df, seed=seed)
        split_membership = {}
        for i in [10, 11]:
            if i in train.index:
                split_membership[i] = "train"
            elif i in val.index:
                split_membership[i] = "val"
            elif i in test.index:
                split_membership[i] = "test"

        assert len(set(split_membership.values())) == 1, (
            f"Seed {seed}: Conflicting-label duplicates fragmented across splits: {split_membership}"
        )


def test_near_duplicates_identical_labels():
    """The mechanistic justification for this step is: verifying that near-duplicate
    clusters with identical labels are assigned to a single partition without leakage.
    """
    df = _make_dummy_dataset(60)
    df.loc[[20, 21, 22], "near_duplicate_cluster_id"] = 101
    df.loc[[20, 21, 22], "label"] = "not credible"

    train, val, test = random_split(df, seed=42)
    splits = [
        "train" if i in train.index else ("val" if i in val.index else "test")
        for i in [20, 21, 22]
    ]
    assert len(set(splits)) == 1, f"Near-duplicates fragmented: {splits}"


def test_near_duplicates_conflicting_labels():
    """The mechanistic justification for this step is: verifying that near-duplicate
    clusters with conflicting labels remain together in the same split.
    """
    df = _make_dummy_dataset(80)
    df.loc[[30, 31], "near_duplicate_cluster_id"] = 202
    df.at[30, "label"] = "credible"
    df.at[31, "label"] = "undecided"

    for seed in [13, 42, 99]:
        train, val, test = random_split(df, seed=seed)
        splits = [
            "train" if i in train.index else ("val" if i in val.index else "test")
            for i in [30, 31]
        ]
        assert len(set(splits)) == 1, f"Seed {seed}: Near-duplicates with conflicting labels split: {splits}"


def test_transitive_connected_components():
    """The mechanistic justification for this step is: testing transitive clustering
    where row A connects to row B via exact dup and row B connects to row C via near-dup.
    All three must belong to the same split.
    """
    df = _make_dummy_dataset(70)
    # Row 40 and 41 connected by exact dup
    df.loc[[40, 41], "dup_group_id"] = "dup_transitive"
    # Row 41 and 42 connected by near dup
    df.loc[[41, 42], "near_duplicate_cluster_id"] = 303
    df.at[40, "label"] = "credible"
    df.at[41, "label"] = "not credible"
    df.at[42, "label"] = "undecided"

    train, val, test = random_split(df, seed=42)
    splits = [
        "train" if i in train.index else ("val" if i in val.index else "test")
        for i in [40, 41, 42]
    ]
    assert len(set(splits)) == 1, f"Transitive cluster fragmented: {splits}"


def test_large_duplicate_component():
    """The mechanistic justification for this step is: ensuring that large duplicate
    components (e.g. 15 syndicated articles) are preserved intact without causing
    infinite recursion or breaking stratification limits.
    """
    df = _make_dummy_dataset(150)
    large_cluster_indices = list(range(10, 25))
    df.loc[large_cluster_indices, "dup_group_id"] = "dup_large"

    train, val, test = random_split(df, seed=42)
    splits = [
        "train" if i in train.index else ("val" if i in val.index else "test")
        for i in large_cluster_indices
    ]
    assert len(set(splits)) == 1, f"Large duplicate component fragmented across: {set(splits)}"


def test_missing_duplicate_ids_and_singletons():
    """The mechanistic justification for this step is: confirming that rows with NaN,
    None, or -1 duplicate IDs are treated as independent singletons without grouping errors.
    """
    df = _make_dummy_dataset(50)
    df["dup_group_id"] = None
    df["near_duplicate_cluster_id"] = -1

    units = _unit_keys(df)
    assert units.nunique() == len(df), "Singletons should each receive a unique unit identifier."

    train, val, test = random_split(df, seed=42)
    assert len(train) + len(val) + len(test) == len(df)


def test_repeated_execution_deterministic():
    """The mechanistic justification for this step is: verifying that identical random
    seeds produce bit-for-bit identical split allocations across multiple runs.
    """
    df = _make_dummy_dataset(80)
    df.loc[[5, 6], "dup_group_id"] = "dup_repro"

    train1, val1, test1 = random_split(df, seed=42)
    train2, val2, test2 = random_split(df, seed=42)

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(val1, val2)
    pd.testing.assert_frame_equal(test1, test2)


def test_all_units_indivisible_invariant():
    """The mechanistic justification for this step is: comprehensively asserting that
    for EVERY unit present in the dataset, its member rows share exactly one split.
    """
    df = _make_dummy_dataset(120)
    # Add multiple diverse clusters
    df.loc[[0, 1, 2], "dup_group_id"] = "dup_1"
    df.loc[[10, 11], "dup_group_id"] = "dup_2"
    df.loc[[20, 21, 22, 23], "near_duplicate_cluster_id"] = 10
    df.loc[[30, 31], "near_duplicate_cluster_id"] = 20

    units = _unit_keys(df)
    train, val, test = random_split(df, seed=42)

    split_map = {}
    for idx in train.index:
        split_map[idx] = "train"
    for idx in val.index:
        split_map[idx] = "val"
    for idx in test.index:
        split_map[idx] = "test"

    for u in units.unique():
        member_indices = units[units == u].index
        member_splits = {split_map[i] for i in member_indices}
        assert len(member_splits) == 1, f"Unit {u} partitioned across {member_splits}"


def test_multiple_connected_duplicate_pairs():
    """The mechanistic justification for this step is: verifying that independent
    duplicate pairs across different parts of the dataset each maintain distinct,
    indivisible split containment.
    """
    df = _make_dummy_dataset(80)
    df.loc[[2, 3], "dup_group_id"] = "dup_pair_1"
    df.loc[[14, 15], "dup_group_id"] = "dup_pair_2"
    df.loc[[30, 31], "dup_group_id"] = "dup_pair_3"

    train, val, test = random_split(df, seed=42)
    split_map = {i: "train" for i in train.index}
    split_map.update({i: "val" for i in val.index})
    split_map.update({i: "test" for i in test.index})

    for p in [[2, 3], [14, 15], [30, 31]]:
        assert split_map[p[0]] == split_map[p[1]], f"Pair {p} was split across partitions."


def test_unassigned_duplicate_groups():
    """The mechanistic justification for this step is: asserting that arbitrary
    unassigned string representations (empty string, 'None', 'nan') are not erroneously
    grouped into a massive spurious duplicate cluster.
    """
    df = _make_dummy_dataset(60)
    df.loc[[0, 1, 2], "dup_group_id"] = ""
    df.loc[[3, 4], "dup_group_id"] = "None"
    df.loc[[5, 6], "dup_group_id"] = "nan"

    units = _unit_keys(df)
    # None of rows 0..6 should share a unit key with each other because they lack 'dup_' prefix
    sample_units = [units[i] for i in range(7)]
    assert len(set(sample_units)) == 7, f"Unassigned groups merged into spurious clusters: {sample_units}"

