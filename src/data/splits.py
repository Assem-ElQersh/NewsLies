import hashlib
import json
from typing import Tuple

import numpy as np
import pandas as pd

TARGET_RATIOS = {"train": 0.64, "val": 0.16, "test": 0.20}


class DisjointSetUnion:
    """The mechanistic justification for this step is: maintaining connected components
    of duplicate relations with near-linear time complexity via path compression and union
    by rank guarantees that all pairwise and transitive duplicate linkages are resolved
    into distinct, indivisible clusters.
    """
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, i: int) -> int:
        path = []
        while self.parent[i] != i:
            path.append(i)
            i = self.parent[i]
        for node in path:
            self.parent[node] = i
        return i

    def union(self, i: int, j: int) -> None:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.rank[root_i] < self.rank[root_j]:
                self.parent[root_i] = root_j
            elif self.rank[root_i] > self.rank[root_j]:
                self.parent[root_j] = root_i
            else:
                self.parent[root_j] = root_i
                self.rank[root_i] += 1


def split_fingerprint(
    df: pd.DataFrame,
    split_col: str = None,
    id_col: str = None,
    extra: dict = None,
) -> str:
    """The mechanistic justification for this step is: hashing canonically sorted
    (article_identifier, split_membership) tuples combined with dataset and split
    configuration digests guarantees cryptographic sensitivity to any reassignment
    or substitution of articles across partitions.
    """
    n = len(df)
    if n == 0:
        payload = json.dumps({"n": 0, "extra": extra or {}}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    # Resolve stable article identifiers
    if id_col is not None and id_col in df.columns:
        ids = df[id_col].astype(str).tolist()
    elif "article_id" in df.columns:
        ids = df["article_id"].astype(str).tolist()
    elif "id" in df.columns:
        ids = df["id"].astype(str).tolist()
    elif "title" in df.columns and "text" in df.columns:
        titles = df["title"].fillna("").astype(str).values
        texts = df["text"].fillna("").astype(str).values
        ids = [
            hashlib.sha256(f"{t}\u2016{b}".encode("utf-8", errors="replace")).hexdigest()[:16]
            for t, b in zip(titles, texts)
        ]
    else:
        ids = [f"row_{idx}" for idx in df.index]

    # Resolve split membership
    if split_col is not None and split_col in df.columns:
        splits = df[split_col].astype(str).tolist()
    elif "split" in df.columns:
        splits = df["split"].astype(str).tolist()
    else:
        splits = ["unspecified"] * n

    # Form sorted canonical pairs
    pairs = sorted(zip(ids, splits))
    canonical_pairs_bytes = "\n".join(f"{aid}\t{sp}" for aid, sp in pairs).encode("utf-8")
    pairs_digest = hashlib.sha256(canonical_pairs_bytes).hexdigest()

    # Configuration digest
    extra_payload = extra.copy() if extra else {}
    extra_blob = json.dumps(extra_payload, sort_keys=True, default=str).encode("utf-8")
    config_digest = hashlib.sha256(extra_blob).hexdigest()

    # Marginal distribution summary digest
    marginal = {
        "n": n,
        "sources": df["source"].value_counts().sort_index().to_dict() if "source" in df.columns else {},
        "label_counts": df["label"].value_counts().sort_index().to_dict() if "label" in df.columns else {},
    }
    marginal_digest = hashlib.sha256(json.dumps(marginal, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    composite = f"{pairs_digest}:{config_digest}:{marginal_digest}".encode("utf-8")
    return hashlib.sha256(composite).hexdigest()[:32]


def _unit_keys(df: pd.DataFrame) -> pd.Series:
    """The mechanistic justification for this step is: unifying all exact-duplicate
    groups and near-duplicate cluster identifiers into connected components via
    Disjoint-Set Union (DSU) prevents cluster fragmentation and ensures that every
    group of transitively duplicate articles is assigned a single indivisible unit key.
    """
    n = len(df)
    if n == 0:
        return pd.Series([], index=df.index, dtype=object)

    dsu = DisjointSetUnion(n)
    exact_map = {}
    near_map = {}

    has_dup = "dup_group_id" in df.columns
    has_nd = "near_duplicate_cluster_id" in df.columns

    for i in range(n):
        if has_dup:
            dup = df["dup_group_id"].iloc[i]
            if pd.notna(dup) and str(dup).startswith("dup_"):
                dup_str = str(dup)
                if dup_str in exact_map:
                    dsu.union(exact_map[dup_str], i)
                else:
                    exact_map[dup_str] = i

        if has_nd:
            nd = df["near_duplicate_cluster_id"].iloc[i]
            if pd.notna(nd):
                try:
                    nd_val = int(float(nd))
                    if nd_val >= 0:
                        if nd_val in near_map:
                            dsu.union(near_map[nd_val], i)
                        else:
                            near_map[nd_val] = i
                except (ValueError, TypeError, OverflowError):
                    pass

    unit_labels = [f"unit_{dsu.find(i)}" for i in range(n)]
    return pd.Series(unit_labels, index=df.index)


def _assign_units_to_splits(
    units: pd.Series,
    labels: pd.Series,
    seed: int,
    ratios: dict = TARGET_RATIOS,
) -> pd.Series:
    """The mechanistic justification for this step is: assigning each multi-label
    unit atomically to a single split via greedy multi-class deficit matching ensures
    indivisible duplicate clusters while balancing label proportions across train,
    validation, and test partitions simultaneously without cross-split leakage.
    """
    rng = np.random.RandomState(seed)
    split_names = list(ratios.keys())
    split_ratios = np.array([ratios[s] for s in split_names], dtype=float)
    split_ratios /= split_ratios.sum()

    unique_labels = sorted(labels.unique(), key=str)
    label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    num_labels = len(unique_labels)
    num_splits = len(split_names)

    # Group row indices by unit
    unit_indices = {}
    for idx, u in zip(units.index, units.values):
        unit_indices.setdefault(u, []).append(idx)

    # Compute label profile per unit
    unit_counts = {}
    unit_sizes = {}
    for u, idxs in unit_indices.items():
        counts = np.zeros(num_labels, dtype=np.int64)
        for idx in idxs:
            counts[label_to_idx[labels.at[idx]]] += 1
        unit_counts[u] = counts
        unit_sizes[u] = len(idxs)

    # Total counts per label
    total_per_label = np.zeros(num_labels, dtype=np.int64)
    for counts in unit_counts.values():
        total_per_label += counts
    total_articles = total_per_label.sum()

    # Target counts per split and label
    target_counts = np.outer(split_ratios, total_per_label)
    current_counts = np.zeros((num_splits, num_labels), dtype=np.float64)
    split_article_counts = np.zeros(num_splits, dtype=np.int64)
    target_articles = split_ratios * total_articles

    # Sort units: non-singletons (clusters) first by size descending, then singletons shuffled
    clusters = [u for u, sz in unit_sizes.items() if sz > 1]
    singletons = [u for u, sz in unit_sizes.items() if sz == 1]
    rng.shuffle(clusters)
    clusters.sort(key=lambda u: unit_sizes[u], reverse=True)
    rng.shuffle(singletons)
    ordered_units = clusters + singletons

    assignment_dict = {}
    for u in ordered_units:
        counts = unit_counts[u]
        sz = unit_sizes[u]

        # Benefit = sum(counts * (target_counts - current_counts))
        deficits = target_counts - current_counts
        scores = np.dot(deficits, counts)

        # Secondary tie-breaker: article count deficit
        art_deficits = target_articles - split_article_counts
        combined_scores = scores + 0.01 * art_deficits

        best_split_idx = int(np.argmax(combined_scores))
        chosen_split = split_names[best_split_idx]

        assignment_dict[u] = chosen_split
        current_counts[best_split_idx] += counts
        split_article_counts[best_split_idx] += sz

    assignment = pd.Series(index=units.index, dtype=object)
    for u, idxs in unit_indices.items():
        assignment.loc[idxs] = assignment_dict[u]

    return assignment


def random_split(
    df: pd.DataFrame,
    seed: int = 42,
    ratios: dict = TARGET_RATIOS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mechanistic justification for this step is: constructing duplicate-safe units
    across all exact and near-duplicate clusters before stratified deficit-matched split
    allocation guarantees that no identical or near-identical text leaks across train,
    validation, or test sets.
    """
    units = _unit_keys(df)
    assignment = _assign_units_to_splits(units, df["label"], seed, ratios)
    parts = []
    for name in ("train", "val", "test"):
        part = df[assignment == name].copy()
        part["split"] = name
        parts.append(part)
    train, val, test = parts
    print(f"Random split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return (
        train.drop(columns=["split"]),
        val.drop(columns=["split"]),
        test.drop(columns=["split"]),
    )


def source_disjoint_split(
    df: pd.DataFrame,
    seed: int = 42,
    num_candidates: int = 500,
    class_tolerance: float = 0.03,
    ratios: dict = TARGET_RATIOS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mechanistic justification for this step is: assigning entire publisher source
    domains to mutually exclusive partitions with bounded class-deviation constraints
    enforces zero source overlap between training and evaluation, isolating cross-source
    generalization from publisher identity shortcuts.
    """
    rng_master = np.random.RandomState(seed)
    source_totals = df.groupby("source").size()
    src_label_counts = {}
    for (src, lbl), c in df.groupby(["source", "label"]).size().items():
        src_label_counts.setdefault(src, {})[lbl] = int(c)
    global_label_dist = df["label"].value_counts(normalize=True).to_dict()

    total = int(source_totals.sum())
    n_sources = len(source_totals)

    best_score, best_alloc, n_valid = float("inf"), None, 0
    for _ in range(num_candidates):
        shuffled = list(source_totals.index)
        rng_master.shuffle(shuffled)
        art = {s: 0 for s in ratios}
        nsrc = {s: 0 for s in ratios}
        lc = {s: {} for s in ratios}
        alloc = {}
        for src in shuffled:
            c = int(source_totals[src])
            scored = {}
            for s in ratios:
                cls_dev = sum(
                    abs(lc[s].get(lbl, 0) / max(1, art[s]) - gp) for lbl, gp in global_label_dist.items()
                )
                scored[s] = (
                    ratios[s] - art[s] / total
                    + 0.25 * (ratios[s] - nsrc[s] / n_sources)
                    + 0.5 * cls_dev
                )
            chosen = max(scored, key=scored.get)
            alloc[src] = chosen
            art[chosen] += c
            nsrc[chosen] += 1
            for lbl, cnt in src_label_counts[src].items():
                lc[chosen][lbl] = lc[chosen].get(lbl, 0) + cnt

        valid = all(
            abs(lc[s].get(lbl, 0) / max(1, art[s]) - gp) <= class_tolerance
            for s in ratios for lbl, gp in global_label_dist.items()
        )
        if not valid:
            continue
        n_valid += 1
        art_dev = sum(abs(art[s] / total - ratios[s]) for s in ratios)
        src_dev = sum(abs(nsrc[s] / n_sources - ratios[s]) for s in ratios)
        cls_dev = sum(
            abs(lc[s].get(lbl, 0) / max(1, art[s]) - gp)
            for s in ratios for lbl, gp in global_label_dist.items()
        )
        score = art_dev + 0.25 * src_dev + 0.5 * cls_dev
        if score < best_score:
            best_score, best_alloc = score, dict(alloc)

    if best_alloc is None:
        raise RuntimeError(
            f"No allocation satisfied class_tolerance={class_tolerance}; "
            "relax tolerance or raise num_candidates."
        )
    print(f"Valid allocations: {n_valid}/{num_candidates} | best score: {best_score:.4f}")

    df = df.copy()
    df["split"] = df["source"].map(best_alloc)
    train = df[df["split"] == "train"].drop(columns=["split"])
    val = df[df["split"] == "val"].drop(columns=["split"])
    test = df[df["split"] == "test"].drop(columns=["split"])
    for name, part in (("train", train), ("val", val), ("test", test)):
        dist = part["label"].value_counts(normalize=True).round(3).to_dict()
        print(f"  {name}: {len(part)} articles | {part['source'].nunique()} sources | classes {dist}")
    assert len(set(train["source"]) & set(test["source"])) == 0
    assert len(set(train["source"]) & set(val["source"])) == 0
    return train, val, test


def temporal_split(
    df: pd.DataFrame,
    date_col: str = "published_date",
    ratios=(0.70, 0.10, 0.20),
    min_coverage: float = 0.40,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mechanistic justification for this step is: chronological partitioning on
    the verified dated subset while preventing duplicate cluster leakage across temporal
    boundaries ensures sound out-of-distribution temporal benchmarking.
    """
    n_raw = len(df)
    parsed_dates = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    now = pd.Timestamp.now(tz="UTC")
    valid_mask = parsed_dates.notna() & (parsed_dates <= now + pd.Timedelta(days=1))
    coverage = valid_mask.mean()

    print("--- Temporal Split Summary ---")
    print(f"Raw articles: {n_raw} | Dated valid articles: {int(valid_mask.sum())} ({coverage:.2%})")

    if coverage < min_coverage:
        raise ValueError(
            f"Temporal split rejected: only {coverage:.1%} usable dates (< {min_coverage:.0%})."
        )

    df_dated = df[valid_mask].copy()
    df_dated[date_col] = parsed_dates[valid_mask]
    df_dated = df_dated.sort_values(date_col).reset_index(drop=True)

    n = len(df_dated)
    t1, t2 = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
    split_assign = pd.Series("train", index=df_dated.index)
    split_assign.iloc[t1:t2] = "val"
    split_assign.iloc[t2:] = "test"

    # Enforce duplicate cluster integrity across temporal boundaries
    units = _unit_keys(df_dated)
    unit_splits = df_dated.groupby(units).apply(lambda grp: split_assign.loc[grp.index].unique())
    leaking_units = unit_splits[unit_splits.apply(lambda s: len(set(s)) > 1)]
    if len(leaking_units) > 0:
        print(f"Resolving {len(leaking_units)} duplicate units crossing temporal boundaries...")
        for u in leaking_units.index:
            u_indices = units[units == u].index
            u_active_splits = set(split_assign.loc[u_indices])
            target = "test" if "test" in u_active_splits else ("val" if "val" in u_active_splits else "train")
            split_assign.loc[u_indices] = target

    train = df_dated[split_assign == "train"].copy()
    val = df_dated[split_assign == "val"].copy()
    test = df_dated[split_assign == "test"].copy()

    print(f"Temporal split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print(f"  Boundaries: train max {train[date_col].max()} | val max {val[date_col].max()} | test max {test[date_col].max()}")
    return train, val, test


def source_temporal_split(
    df: pd.DataFrame,
    date_col: str = "published_date",
    seed: int = 42,
    num_candidates: int = 300,
    test_article_target: float = 0.20,
    min_coverage: float = 0.40,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mechanistic justification for this step is: recording initial corpus size
    prior to temporal filtering and computing exact dropped counts (missing,
    unparseable, and future-dated) provides true benchmark attrition transparency,
    while enforcing duplicate-group integrity prevents cross-temporal cluster leakage.
    """
    n_raw = len(df)
    if n_raw == 0:
        raise ValueError("Cannot perform source_temporal_split on an empty DataFrame.")

    df_work = df.copy()
    parsed_dates = pd.to_datetime(df_work[date_col], errors="coerce", utc=True)
    now = pd.Timestamp.now(tz="UTC")

    missing_mask = df_work[date_col].isna()
    unparseable_mask = df_work[date_col].notna() & parsed_dates.isna()
    future_mask = parsed_dates > (now + pd.Timedelta(days=1))
    valid_mask = parsed_dates.notna() & (parsed_dates <= now + pd.Timedelta(days=1))

    n_missing = int(missing_mask.sum())
    n_unparseable = int(unparseable_mask.sum())
    n_future = int(future_mask.sum())
    n_retained = int(valid_mask.sum())
    n_excluded = n_raw - n_retained
    retention_ratio = n_retained / max(1, n_raw)

    print("--- Source+Temporal Audit & Split Summary ---")
    print(f"Original sample count: {n_raw}")
    print(f"Missing-date count: {n_missing} ({n_missing / n_raw:.2%})")
    print(f"Invalid-date count: {n_unparseable} ({n_unparseable / n_raw:.2%})")
    print(f"Future-date count: {n_future} ({n_future / n_raw:.2%})")
    print(f"Excluded sample count: {n_excluded} ({n_excluded / n_raw:.2%})")
    print(f"Retained sample count: {n_retained} ({retention_ratio:.2%})")

    if retention_ratio < min_coverage:
        raise ValueError(
            f"Source+temporal split rejected: only {retention_ratio:.1%} usable dates "
            f"(threshold: {min_coverage:.0%}). Document failure rather than splitting blindly."
        )

    df_work = df_work[valid_mask].copy()
    df_work[date_col] = parsed_dates[valid_mask]
    df_work = df_work.sort_values(date_col).reset_index(drop=True)

    rng = np.random.RandomState(seed)
    source_totals = df_work.groupby("source").size()
    order = list(source_totals.sample(frac=1.0, random_state=rng.randint(2**31 - 1)).sort_values().index)
    total_valid = int(source_totals.sum())

    test_sources, acc = set(), 0
    for src in order:
        if acc / total_valid >= test_article_target:
            break
        test_sources.add(src)
        acc += int(source_totals[src])

    non_test = df_work[~df_work["source"].isin(test_sources)]
    cutoff = non_test[date_col].quantile(0.85)
    train_mask = (~df_work["source"].isin(test_sources)) & (df_work[date_col] < cutoff)
    val_mask = (~df_work["source"].isin(test_sources)) & (df_work[date_col] >= cutoff)
    val_start = df_work.loc[val_mask, date_col].min()
    test_mask = df_work["source"].isin(test_sources) & (df_work[date_col] >= val_start)

    # Enforce duplicate cluster integrity
    units = _unit_keys(df_work)
    split_assign = pd.Series("excluded", index=df_work.index)
    split_assign[train_mask] = "train"
    split_assign[val_mask] = "val"
    split_assign[test_mask] = "test"

    unit_splits = df_work.groupby(units).apply(lambda grp: split_assign.loc[grp.index].unique())
    leaking_units = unit_splits[unit_splits.apply(lambda s: len(set(s) - {"excluded"}) > 1)]
    if len(leaking_units) > 0:
        print(f"Resolving {len(leaking_units)} duplicate units crossing temporal/source boundaries...")
        for u in leaking_units.index:
            u_indices = units[units == u].index
            u_active_splits = set(split_assign.loc[u_indices]) - {"excluded"}
            target = "test" if "test" in u_active_splits else ("val" if "val" in u_active_splits else "train")
            split_assign.loc[u_indices] = target

    train = df_work[split_assign == "train"].copy()
    val = df_work[split_assign == "val"].copy()
    test = df_work[split_assign == "test"].copy()

    print(f"Source+temporal split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print(f"  Test sources: {len(test_sources)} (unseen), val window starts {val_start}")
    print(f"  Class dists: train {train['label'].value_counts(normalize=True).round(3).to_dict()}, "
          f"test {test['label'].value_counts(normalize=True).round(3).to_dict()}")

    assert len(set(train["source"]) & set(test["source"])) == 0
    return train, val, test
