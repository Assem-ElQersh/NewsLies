import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.data.loader import parse_dates_utc

TARGET_RATIOS = {"train": 0.64, "val": 0.16, "test": 0.20}
DEFAULT_AS_OF_TIMESTAMP = "2026-01-01T00:00:00Z"
SPLIT_GENERATOR_VERSION = "2.1.0"
PREPROCESSING_VERSION = "1.0"
DUPLICATE_GROUPING_VERSION = "dsu_connected_components_v2"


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


def _resolve_stable_ids(df: pd.DataFrame, id_col: Optional[str] = None) -> List[str]:
    if id_col is not None and id_col in df.columns:
        return df[id_col].astype(str).tolist()
    if "article_id" in df.columns:
        return df["article_id"].astype(str).tolist()
    if "id" in df.columns:
        return df["id"].astype(str).tolist()
    if "title" in df.columns and "text" in df.columns:
        titles = df["title"].fillna("").astype(str).values
        texts = df["text"].fillna("").astype(str).values
        return [
            hashlib.sha256(f"{t}\u2016{b}".encode("utf-8", errors="replace")).hexdigest()[:16]
            for t, b in zip(titles, texts)
        ]
    return [f"row_{idx}" for idx in df.index]


def _dataset_content_digest(df: pd.DataFrame, ids: List[str]) -> str:
    n = len(df)
    titles = df["title"].fillna("").astype(str).tolist() if "title" in df.columns else [""] * n
    texts = df["text"].fillna("").astype(str).tolist() if "text" in df.columns else [""] * n
    sources = df["source"].fillna("").astype(str).tolist() if "source" in df.columns else [""] * n
    labels = df["label"].fillna("").astype(str).tolist() if "label" in df.columns else [""] * n
    rows = sorted(
        f"{aid}\t{src}\t{lbl}\t"
        + hashlib.sha256(f"{ttl}\u2016{txt}".encode("utf-8", errors="replace")).hexdigest()
        for aid, src, lbl, ttl, txt in zip(ids, sources, labels, titles, texts)
    )
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def split_fingerprint(
    df: pd.DataFrame,
    split_col: Optional[str] = None,
    id_col: Optional[str] = None,
    extra: Optional[dict] = None,
    digest_chars: int = 64,
    require_split_col: bool = False,
) -> str:
    """The mechanistic justification for this step is: hashing canonically sorted
    (article_identifier, split_membership) tuples combined with dataset content digests,
    split configuration metadata, and per-partition marginal distributions into a full
    256-bit (64-hex-character) SHA-256 digest guarantees cryptographic sensitivity to any
    reassignment, substitution, or metadata drift across partitions.
    """
    n = len(df)
    if n == 0:
        payload = json.dumps(
            {
                "n": 0,
                "extra": extra or {},
                "generator_version": SPLIT_GENERATOR_VERSION,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:digest_chars]

    ids = _resolve_stable_ids(df, id_col=id_col)

    if split_col is not None and split_col in df.columns:
        splits = df[split_col].astype(str).tolist()
    elif "split" in df.columns:
        splits = df["split"].astype(str).tolist()
    else:
        if require_split_col:
            raise ValueError(
                "split_fingerprint requires an explicit 'split' column when require_split_col=True."
            )
        splits = ["unspecified"] * n

    pairs = sorted(zip(ids, splits))
    canonical_pairs_bytes = "\n".join(f"{aid}\t{sp}" for aid, sp in pairs).encode("utf-8")
    pairs_digest = hashlib.sha256(canonical_pairs_bytes).hexdigest()

    content_digest = _dataset_content_digest(df, ids)

    extra_payload = dict(extra) if extra else {}
    extra_payload.setdefault("generator_version", SPLIT_GENERATOR_VERSION)
    extra_payload.setdefault("preprocessing_version", PREPROCESSING_VERSION)
    extra_payload.setdefault("duplicate_grouping_version", DUPLICATE_GROUPING_VERSION)
    extra_blob = json.dumps(extra_payload, sort_keys=True, default=str).encode("utf-8")
    config_digest = hashlib.sha256(extra_blob).hexdigest()

    per_split_counts = pd.Series(splits).value_counts().sort_index().to_dict()
    marginal = {
        "n": n,
        "split_counts": per_split_counts,
        "sources": df["source"].value_counts().sort_index().to_dict() if "source" in df.columns else {},
        "label_counts": df["label"].value_counts().sort_index().to_dict() if "label" in df.columns else {},
    }
    marginal_digest = hashlib.sha256(
        json.dumps(marginal, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    composite = f"{pairs_digest}:{content_digest}:{config_digest}:{marginal_digest}".encode("utf-8")
    return hashlib.sha256(composite).hexdigest()[:digest_chars]


def combine_partitions_with_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine train, val, and test DataFrames with an explicit 'split' column."""
    return pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )


def fingerprint_partitions(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    extra: Optional[dict] = None,
    id_col: Optional[str] = None,
    digest_chars: int = 64,
) -> str:
    """The mechanistic justification for this step is: explicitly tagging train, val, and
    test partitions before computing the SHA-256 fingerprint guarantees that all three
    partitions and their exact membership assignments are encoded in the manifest digest.
    """
    combined = combine_partitions_with_split(train_df, val_df, test_df)
    return split_fingerprint(
        combined,
        split_col="split",
        id_col=id_col,
        extra=extra,
        digest_chars=digest_chars,
        require_split_col=True,
    )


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
    exact_map: Dict[str, int] = {}
    near_map: Dict[int, int] = {}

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


def _source_connected_components(df: pd.DataFrame, units: Optional[pd.Series] = None) -> List[List[str]]:
    """The mechanistic justification for this step is: linking publishers that share any
    exact or near-duplicate cluster into connected source components ensures that source-level
    partitioning never separates cross-publisher syndicated duplicate clusters across splits.
    """
    if units is None:
        units = _unit_keys(df)
    unique_sources = sorted(df["source"].astype(str).unique().tolist())
    if not unique_sources:
        return []
    src_to_idx = {s: i for i, s in enumerate(unique_sources)}
    dsu = DisjointSetUnion(len(unique_sources))

    temp = pd.DataFrame({"source": df["source"].astype(str).values, "unit": units.values})
    unit_sizes = temp.groupby("unit").size()
    multi_units = set(unit_sizes[unit_sizes > 1].index)
    if multi_units:
        multi_df = temp[temp["unit"].isin(multi_units)]
        for _, grp in multi_df.groupby("unit"):
            srcs = grp["source"].unique().tolist()
            if len(srcs) > 1:
                first_idx = src_to_idx[srcs[0]]
                for other_src in srcs[1:]:
                    dsu.union(first_idx, src_to_idx[other_src])

    comp_map: Dict[int, List[str]] = {}
    for s, idx in src_to_idx.items():
        root = dsu.find(idx)
        comp_map.setdefault(root, []).append(s)
    return [sorted(v) for v in comp_map.values()]


def validate_split_invariants(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split_name: str = "split",
    full_df: Optional[pd.DataFrame] = None,
    date_col: str = "published_date",
    check_source_disjoint: bool = False,
    check_chronology: bool = False,
    check_source_temporal: bool = False,
    require_all_classes: bool = False,
) -> Dict[str, Any]:
    """The mechanistic justification for this step is: executing a unified post-split
    invariant validator across every split family guarantees that duplicate containment,
    publisher disjointness, chronological boundary ordering, and class coverage are
    jointly verified and reported before any partition is persisted.
    """
    parts = {"train": train_df, "val": val_df, "test": test_df}
    for pname, pdf in parts.items():
        if len(pdf) == 0:
            raise ValueError(f"Split '{split_name}' produced an empty '{pname}' partition.")

    combined = combine_partitions_with_split(train_df, val_df, test_df)
    units = _unit_keys(combined)
    unit_sizes = units.value_counts()
    multi_units = set(unit_sizes[unit_sizes > 1].index)
    duplicate_group_count = len(multi_units)

    unit_to_splits: Dict[str, set] = {}
    for u_val, sp_val in zip(units.values, combined["split"].values):
        if u_val in multi_units:
            unit_to_splits.setdefault(u_val, set()).add(sp_val)

    crossing_units = [u for u, sps in unit_to_splits.items() if len(sps) > 1]
    duplicate_groups_crossing_splits = len(crossing_units)

    has_source = "source" in combined.columns
    if has_source:
        src_sets = {
            pname: set(pdf["source"].astype(str).unique())
            for pname, pdf in parts.items()
        }
        overlap_tr_va = src_sets["train"] & src_sets["val"]
        overlap_tr_te = src_sets["train"] & src_sets["test"]
        overlap_va_te = src_sets["val"] & src_sets["test"]
        if check_source_temporal and not check_source_disjoint:
            # In source_temporal, test sources must be disjoint from train and val
            source_overlap_count = len(overlap_tr_te | overlap_va_te)
        else:
            source_overlap_count = len(overlap_tr_va | overlap_tr_te | overlap_va_te)
        source_count = {
            pname: len(src_sets[pname]) for pname in ("train", "val", "test")
        }
        source_count["total_unique"] = int(combined["source"].nunique())
    else:
        source_overlap_count = 0
        source_count = {"train": 0, "val": 0, "test": 0, "total_unique": 0}

    has_label = "label" in combined.columns
    if has_label:
        label_count = {
            pname: int(pdf["label"].nunique()) for pname, pdf in parts.items()
        }
        per_class_counts = {
            pname: {str(k): int(v) for k, v in pdf["label"].value_counts().sort_index().items()}
            for pname, pdf in parts.items()
        }
        if has_source:
            per_class_sources = {
                pname: {
                    str(lbl): int(grp["source"].nunique())
                    for lbl, grp in pdf.groupby("label")
                }
                for pname, pdf in parts.items()
            }
        else:
            per_class_sources = {}
    else:
        label_count = {"train": 0, "val": 0, "test": 0}
        per_class_counts = {}
        per_class_sources = {}

    date_boundary_violations = 0
    date_coverage = 1.0
    if date_col in combined.columns:
        parsed_all = parse_dates_utc(combined[date_col])
        date_coverage = float(parsed_all.notna().mean()) if len(combined) > 0 else 0.0
        tr_dates = parse_dates_utc(train_df[date_col]).dropna()
        va_dates = parse_dates_utc(val_df[date_col]).dropna()
        te_dates = parse_dates_utc(test_df[date_col]).dropna()

        if check_chronology:
            if len(tr_dates) > 0 and len(va_dates) > 0:
                if tr_dates.max() > va_dates.min():
                    date_boundary_violations += int((tr_dates > va_dates.min()).sum())
            if len(va_dates) > 0 and len(te_dates) > 0:
                if va_dates.max() > te_dates.min():
                    date_boundary_violations += int((va_dates > te_dates.min()).sum())
            if len(tr_dates) > 0 and len(te_dates) > 0:
                if tr_dates.max() > te_dates.min():
                    date_boundary_violations += int((tr_dates > te_dates.min()).sum())
        elif check_source_temporal:
            # In source_temporal, train < val_start and test >= val_start
            if len(tr_dates) > 0 and len(va_dates) > 0:
                if tr_dates.max() > va_dates.min():
                    date_boundary_violations += int((tr_dates > va_dates.min()).sum())
            if len(tr_dates) > 0 and len(te_dates) > 0:
                if tr_dates.max() > te_dates.min():
                    date_boundary_violations += int((tr_dates > te_dates.min()).sum())
            if len(va_dates) > 0 and len(te_dates) > 0:
                if te_dates.min() < va_dates.min():
                    date_boundary_violations += int((te_dates < va_dates.min()).sum())

    total_retained = len(combined)
    raw_total = len(full_df) if full_df is not None else total_retained
    article_attrition = {
        "raw_articles": int(raw_total),
        "retained_articles": int(total_retained),
        "excluded_articles": int(raw_total - total_retained),
        "retention_ratio": float(total_retained / max(1, raw_total)),
    }

    report = {
        "split_name": split_name,
        "article_count": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "total_retained": total_retained,
        },
        "source_count": source_count,
        "label_count": label_count,
        "duplicate_group_count": duplicate_group_count,
        "duplicate_groups_crossing_splits": duplicate_groups_crossing_splits,
        "source_overlap_count": source_overlap_count,
        "date_coverage": date_coverage,
        "date_boundary_violations": date_boundary_violations,
        "per_class_counts": per_class_counts,
        "per_class_sources": per_class_sources,
        "article_attrition": article_attrition,
    }

    if duplicate_groups_crossing_splits > 0:
        raise ValueError(
            f"Split '{split_name}' violated duplicate containment: "
            f"{duplicate_groups_crossing_splits} duplicate groups cross partitions."
        )
    if (check_source_disjoint or check_source_temporal) and source_overlap_count > 0:
        raise ValueError(
            f"Split '{split_name}' violated publisher disjointness: "
            f"{source_overlap_count} overlapping sources detected."
        )
    if (check_chronology or check_source_temporal) and date_boundary_violations > 0:
        raise ValueError(
            f"Split '{split_name}' violated chronological ordering: "
            f"{date_boundary_violations} date boundary violations detected."
        )
    if require_all_classes and has_label:
        global_n_classes = int(
            full_df["label"].nunique() if full_df is not None and "label" in full_df.columns
            else combined["label"].nunique()
        )
        for pname, lcnt in label_count.items():
            if lcnt < global_n_classes:
                raise ValueError(
                    f"Split '{split_name}' partition '{pname}' has only {lcnt}/{global_n_classes} classes."
                )

    return report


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

    unit_indices: Dict[str, List[Any]] = {}
    for idx, u in zip(units.index, units.values):
        unit_indices.setdefault(u, []).append(idx)

    unit_counts = {}
    unit_sizes = {}
    for u, idxs in unit_indices.items():
        counts = np.zeros(num_labels, dtype=np.int64)
        for idx in idxs:
            counts[label_to_idx[labels.at[idx]]] += 1
        unit_counts[u] = counts
        unit_sizes[u] = len(idxs)

    total_per_label = np.zeros(num_labels, dtype=np.int64)
    for counts in unit_counts.values():
        total_per_label += counts
    total_articles = total_per_label.sum()

    target_counts = np.outer(split_ratios, total_per_label)
    current_counts = np.zeros((num_splits, num_labels), dtype=np.float64)
    split_article_counts = np.zeros(num_splits, dtype=np.int64)
    target_articles = split_ratios * total_articles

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

        deficits = target_counts - current_counts
        scores = np.dot(deficits, counts)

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
    train, val, test = (
        parts[0].drop(columns=["split"]),
        parts[1].drop(columns=["split"]),
        parts[2].drop(columns=["split"]),
    )
    validate_split_invariants(train, val, test, split_name="random", full_df=df)
    print(f"Random split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train, val, test


def source_disjoint_split(
    df: pd.DataFrame,
    seed: int = 42,
    num_candidates: int = 500,
    class_tolerance: float = 0.03,
    ratios: dict = TARGET_RATIOS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mechanistic justification for this step is: grouping publishers connected by
    cross-source duplicate clusters into indivisible source components and allocating those
    components with a projected class-deviation penalty guarantees both zero publisher
    overlap and zero cross-split duplicate leakage.
    """
    rng_master = np.random.RandomState(seed)
    units = _unit_keys(df)
    source_components = _source_connected_components(df, units)
    if len(source_components) < len(ratios):
        raise RuntimeError(
            f"Cannot partition {len(source_components)} connected source components across "
            f"{len(ratios)} disjoint splits without violating duplicate or publisher isolation."
        )

    source_totals = df.groupby("source").size()
    src_label_counts: Dict[str, Dict[Any, int]] = {}
    for (src, lbl), c in df.groupby(["source", "label"]).size().items():
        src_label_counts.setdefault(str(src), {})[lbl] = int(c)
    global_label_dist = df["label"].value_counts(normalize=True).to_dict()

    total = int(source_totals.sum())
    n_sources = len(source_totals)

    # Precompute component sizes and label distributions
    comp_articles: List[int] = []
    comp_nsources: List[int] = []
    comp_labels: List[Dict[Any, int]] = []
    for comp in source_components:
        c_art = sum(int(source_totals[s]) for s in comp)
        c_lbl: Dict[Any, int] = {}
        for s in comp:
            for lbl, cnt in src_label_counts.get(str(s), {}).items():
                c_lbl[lbl] = c_lbl.get(lbl, 0) + cnt
        comp_articles.append(c_art)
        comp_nsources.append(len(comp))
        comp_labels.append(c_lbl)

    comp_indices = list(range(len(source_components)))
    best_score, best_alloc, n_valid = float("inf"), None, 0
    min_observed_max_cls_dev = float("inf")

    for _ in range(num_candidates):
        shuffled = list(comp_indices)
        rng_master.shuffle(shuffled)
        art = {s: 0 for s in ratios}
        nsrc = {s: 0 for s in ratios}
        lc: Dict[str, Dict[Any, int]] = {s: {} for s in ratios}
        alloc: Dict[str, str] = {}

        for c_idx in shuffled:
            c_art = comp_articles[c_idx]
            c_nsrc = comp_nsources[c_idx]
            c_lbl = comp_labels[c_idx]
            scored = {}
            for s in ratios:
                curr_cls_dev = (
                    sum(
                        abs(lc[s].get(lbl, 0) / max(1, art[s]) - gp)
                        for lbl, gp in global_label_dist.items()
                    )
                    if art[s] > 0
                    else sum(global_label_dist.values())
                )
                proj_art = art[s] + c_art
                proj_cls_dev = sum(
                    abs((lc[s].get(lbl, 0) + c_lbl.get(lbl, 0)) / max(1, proj_art) - gp)
                    for lbl, gp in global_label_dist.items()
                )
                cls_improvement = curr_cls_dev - proj_cls_dev
                scored[s] = (
                    (ratios[s] - art[s] / max(1, total))
                    + 0.25 * (ratios[s] - nsrc[s] / max(1, n_sources))
                    + 0.5 * cls_improvement
                )
            chosen = max(scored, key=scored.get)
            for s_name in source_components[c_idx]:
                alloc[s_name] = chosen
            art[chosen] += c_art
            nsrc[chosen] += c_nsrc
            for lbl, cnt in c_lbl.items():
                lc[chosen][lbl] = lc[chosen].get(lbl, 0) + cnt

        if any(art[s] == 0 for s in ratios):
            continue

        max_cls_dev = max(
            abs(lc[s].get(lbl, 0) / max(1, art[s]) - gp)
            for s in ratios
            for lbl, gp in global_label_dist.items()
        )
        if max_cls_dev < min_observed_max_cls_dev:
            min_observed_max_cls_dev = max_cls_dev

        if max_cls_dev > class_tolerance:
            continue

        n_valid += 1
        art_dev = sum(abs(art[s] / max(1, total) - ratios[s]) for s in ratios)
        src_dev = sum(abs(nsrc[s] / max(1, n_sources) - ratios[s]) for s in ratios)
        cls_dev = sum(
            abs(lc[s].get(lbl, 0) / max(1, art[s]) - gp)
            for s in ratios
            for lbl, gp in global_label_dist.items()
        )
        score = art_dev + 0.25 * src_dev + 0.5 * cls_dev
        if score < best_score:
            best_score, best_alloc = score, dict(alloc)

    if best_alloc is None:
        largest_comp = max(source_components, key=len)
        raise RuntimeError(
            f"No source-disjoint allocation satisfied class_tolerance={class_tolerance} "
            f"(minimum achieved max class deviation={min_observed_max_cls_dev:.4f} across "
            f"{len(source_components)} duplicate-linked source components; largest linked "
            f"component has {len(largest_comp)} sources). Relax class_tolerance or raise num_candidates."
        )
    print(f"Valid allocations: {n_valid}/{num_candidates} | best score: {best_score:.4f}")

    df_work = df.copy()
    df_work["split"] = df_work["source"].astype(str).map(best_alloc)
    train = df_work[df_work["split"] == "train"].drop(columns=["split"])
    val = df_work[df_work["split"] == "val"].drop(columns=["split"])
    test = df_work[df_work["split"] == "test"].drop(columns=["split"])
    for name, part in (("train", train), ("val", val), ("test", test)):
        dist = part["label"].value_counts(normalize=True).round(3).to_dict()
        print(f"  {name}: {len(part)} articles | {part['source'].nunique()} sources | classes {dist}")

    validate_split_invariants(
        train,
        val,
        test,
        split_name="source_disjoint",
        full_df=df,
        check_source_disjoint=True,
    )
    return train, val, test


def _resolve_cutoff_timestamp(
    as_of_timestamp: Optional[Union[str, pd.Timestamp]] = DEFAULT_AS_OF_TIMESTAMP,
) -> pd.Timestamp:
    if as_of_timestamp is None:
        ts = pd.Timestamp(DEFAULT_AS_OF_TIMESTAMP)
    else:
        ts = pd.Timestamp(as_of_timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def temporal_split(
    df: pd.DataFrame,
    date_col: str = "published_date",
    ratios: Tuple[float, float, float] = (0.70, 0.10, 0.20),
    min_coverage: float = 0.40,
    as_of_timestamp: Optional[Union[str, pd.Timestamp]] = DEFAULT_AS_OF_TIMESTAMP,
    boundary_policy: str = "exclude",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mechanistic justification for this step is: filtering timestamps against a
    deterministic snapshot cutoff (as_of_timestamp) and constructing duplicate clusters
    prior to chronological partitioning ensures that boundary-spanning duplicate groups
    are explicitly excluded or rejected rather than shifted out of chronological order.
    """
    if boundary_policy not in ("exclude", "reject"):
        raise ValueError(f"Unsupported boundary_policy '{boundary_policy}'. Choose 'exclude' or 'reject'.")

    n_raw = len(df)
    parsed_dates = parse_dates_utc(df[date_col])
    cutoff_now = _resolve_cutoff_timestamp(as_of_timestamp)
    valid_mask = parsed_dates.notna() & (parsed_dates <= cutoff_now + pd.Timedelta(days=1))
    coverage = float(valid_mask.mean()) if n_raw > 0 else 0.0

    print("--- Temporal Split Summary ---")
    print(f"As-of cutoff timestamp: {cutoff_now.isoformat()}")
    print(f"Raw articles: {n_raw} | Dated valid articles: {int(valid_mask.sum())} ({coverage:.2%})")

    if coverage < min_coverage:
        raise ValueError(
            f"Temporal split rejected: only {coverage:.1%} usable dates (< {min_coverage:.0%})."
        )

    df_dated = df[valid_mask].copy()
    df_dated[date_col] = parsed_dates[valid_mask]
    # Compute duplicate units before sorting/partitioning
    df_dated["_unit"] = _unit_keys(df_dated).values
    df_dated = df_dated.sort_values(date_col, kind="mergesort").reset_index(drop=True)

    n = len(df_dated)
    t1, t2 = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
    t1_ts = df_dated[date_col].iloc[t1]
    t2_ts = df_dated[date_col].iloc[t2]

    # Strict timestamp windows so ties at cutoffs do not straddle splits
    split_assign = pd.Series("train", index=df_dated.index)
    if t1_ts < t2_ts:
        split_assign[df_dated[date_col] >= t1_ts] = "val"
        split_assign[df_dated[date_col] >= t2_ts] = "test"
    else:
        split_assign.iloc[t1:t2] = "val"
        split_assign.iloc[t2:] = "test"

    # Check duplicate cluster containment across chronological boundaries
    unit_to_splits: Dict[str, set] = {}
    unit_to_indices: Dict[str, List[int]] = {}
    for idx, (u_val, sp_val) in enumerate(zip(df_dated["_unit"].values, split_assign.values)):
        unit_to_splits.setdefault(u_val, set()).add(sp_val)
        unit_to_indices.setdefault(u_val, []).append(idx)

    leaking_units = [u for u, sps in unit_to_splits.items() if len(sps) > 1]
    excluded_units_count = 0
    excluded_articles_count = 0

    if leaking_units:
        if boundary_policy == "reject":
            raise ValueError(
                f"Temporal split rejected under boundary_policy='reject': "
                f"{len(leaking_units)} duplicate clusters cross chronological cutoffs."
            )
        for u in leaking_units:
            u_idxs = unit_to_indices[u]
            split_assign.iloc[u_idxs] = "excluded"
            excluded_units_count += 1
            excluded_articles_count += len(u_idxs)
        print(
            f"Excluded {excluded_units_count} boundary-crossing duplicate units "
            f"({excluded_articles_count} articles) to preserve strict chronology."
        )

    train = df_dated[split_assign == "train"].drop(columns=["_unit"]).copy()
    val = df_dated[split_assign == "val"].drop(columns=["_unit"]).copy()
    test = df_dated[split_assign == "test"].drop(columns=["_unit"]).copy()

    validate_split_invariants(
        train,
        val,
        test,
        split_name="temporal",
        full_df=df,
        date_col=date_col,
        check_chronology=True,
    )

    print(f"Temporal split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print(
        f"  Boundaries: train max {train[date_col].max()} | "
        f"val min {val[date_col].min()} .. max {val[date_col].max()} | "
        f"test min {test[date_col].min()} .. max {test[date_col].max()}"
    )
    return train, val, test


def source_temporal_split(
    df: pd.DataFrame,
    date_col: str = "published_date",
    seed: int = 42,
    num_candidates: int = 300,
    test_article_target: float = 0.20,
    min_coverage: float = 0.40,
    as_of_timestamp: Optional[Union[str, pd.Timestamp]] = DEFAULT_AS_OF_TIMESTAMP,
    boundary_policy: str = "exclude",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The mechanistic justification for this step is: recording pre-filter sample count,
    filtering against a deterministic as_of_timestamp, searching across num_candidates
    duplicate-linked source-component allocations, and excluding boundary-straddling
    duplicate clusters guarantees simultaneous publisher disjointness, duplicate
    containment, and strict chronological ordering.
    """
    if boundary_policy not in ("exclude", "reject"):
        raise ValueError(f"Unsupported boundary_policy '{boundary_policy}'. Choose 'exclude' or 'reject'.")

    n_raw = len(df)
    if n_raw == 0:
        raise ValueError("Cannot perform source_temporal_split on an empty DataFrame.")

    df_work = df.copy()
    parsed_dates = parse_dates_utc(df_work[date_col])
    cutoff_now = _resolve_cutoff_timestamp(as_of_timestamp)

    missing_mask = df_work[date_col].isna()
    unparseable_mask = df_work[date_col].notna() & parsed_dates.isna()
    future_mask = parsed_dates > (cutoff_now + pd.Timedelta(days=1))
    valid_mask = parsed_dates.notna() & (parsed_dates <= cutoff_now + pd.Timedelta(days=1))

    n_missing = int(missing_mask.sum())
    n_unparseable = int(unparseable_mask.sum())
    n_future = int(future_mask.sum())
    n_retained = int(valid_mask.sum())
    n_excluded = n_raw - n_retained
    retention_ratio = n_retained / max(1, n_raw)

    print("--- Source+Temporal Audit & Split Summary ---")
    print(f"As-of cutoff timestamp: {cutoff_now.isoformat()}")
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
    df_work["_unit"] = _unit_keys(df_work).values
    df_work = df_work.sort_values(date_col, kind="mergesort").reset_index(drop=True)

    source_components = _source_connected_components(df_work, df_work["_unit"])
    if len(source_components) < 2:
        raise RuntimeError(
            "Source+temporal split requires at least 2 duplicate-disjoint source components."
        )

    source_totals = df_work.groupby("source").size()
    total_valid = int(source_totals.sum())
    global_label_dist = df_work["label"].value_counts(normalize=True).to_dict()

    rng = np.random.RandomState(seed)
    n_trials = max(1, int(num_candidates))
    best_test_sources = None
    best_candidate_score = float("inf")

    for _ in range(n_trials):
        comp_order = list(range(len(source_components)))
        rng.shuffle(comp_order)
        candidate_test_sources = set()
        acc = 0
        for c_idx in comp_order:
            comp = source_components[c_idx]
            comp_sz = sum(int(source_totals[s]) for s in comp)
            if acc / max(1, total_valid) >= test_article_target and len(candidate_test_sources) > 0:
                break
            # Ensure not all sources are placed into test
            if acc + comp_sz >= total_valid:
                continue
            candidate_test_sources.update(comp)
            acc += comp_sz

        if not candidate_test_sources or len(candidate_test_sources) == len(source_totals):
            continue

        non_test_mask = ~df_work["source"].isin(candidate_test_sources)
        non_test_df = df_work[non_test_mask]
        if len(non_test_df) < 2:
            continue
        cutoff_ts = non_test_df[date_col].quantile(0.85)
        tr_sub = non_test_df[non_test_df[date_col] < cutoff_ts]
        va_sub = non_test_df[non_test_df[date_col] >= cutoff_ts]
        if len(tr_sub) == 0 or len(va_sub) == 0:
            continue
        va_start = va_sub[date_col].min()
        te_sub = df_work[df_work["source"].isin(candidate_test_sources) & (df_work[date_col] >= va_start)]
        if len(te_sub) == 0:
            continue

        size_err = abs(acc / max(1, total_valid) - test_article_target)
        te_dist = te_sub["label"].value_counts(normalize=True).to_dict()
        cls_err = sum(abs(te_dist.get(lbl, 0.0) - gp) for lbl, gp in global_label_dist.items())
        cand_score = size_err + 0.5 * cls_err
        if cand_score < best_candidate_score:
            best_candidate_score = cand_score
            best_test_sources = set(candidate_test_sources)

    if best_test_sources is None:
        raise RuntimeError("Could not find a valid source+temporal partition across candidates.")

    test_sources = best_test_sources
    non_test = df_work[~df_work["source"].isin(test_sources)]
    cutoff = non_test[date_col].quantile(0.85)
    train_mask = (~df_work["source"].isin(test_sources)) & (df_work[date_col] < cutoff)
    val_mask = (~df_work["source"].isin(test_sources)) & (df_work[date_col] >= cutoff)
    val_start = df_work.loc[val_mask, date_col].min()
    test_mask = df_work["source"].isin(test_sources) & (df_work[date_col] >= val_start)

    split_assign = pd.Series("excluded", index=df_work.index)
    split_assign[train_mask] = "train"
    split_assign[val_mask] = "val"
    split_assign[test_mask] = "test"

    # Check if any duplicate unit spans multiple partitions (including excluded + active)
    unit_to_splits: Dict[str, set] = {}
    unit_to_indices: Dict[str, List[int]] = {}
    for idx, (u_val, sp_val) in enumerate(zip(df_work["_unit"].values, split_assign.values)):
        unit_to_splits.setdefault(u_val, set()).add(sp_val)
        unit_to_indices.setdefault(u_val, []).append(idx)

    # A unit is conflicting if its members appear in more than one active split,
    # OR if it has members in both 'excluded' and an active split (e.g., earlier excluded + later test)
    leaking_units = [
        u for u, sps in unit_to_splits.items()
        if len(sps - {"excluded"}) > 1 or ("excluded" in sps and len(sps - {"excluded"}) == 1)
    ]
    if leaking_units:
        if boundary_policy == "reject":
            raise ValueError(
                f"Source+temporal split rejected under boundary_policy='reject': "
                f"{len(leaking_units)} duplicate clusters cross temporal/source boundaries."
            )
        for u in leaking_units:
            split_assign.iloc[unit_to_indices[u]] = "excluded"
        print(
            f"Excluded {len(leaking_units)} boundary-crossing duplicate units "
            "to preserve strict chronology and duplicate isolation."
        )

    # Re-align test window start if the earliest validation article was excluded
    active_val_dates = df_work.loc[split_assign == "val", date_col]
    if len(active_val_dates) > 0:
        effective_val_start = active_val_dates.min()
        early_test_mask = (split_assign == "test") & (df_work[date_col] < effective_val_start)
        if early_test_mask.any():
            split_assign[early_test_mask] = "excluded"

    train = df_work[split_assign == "train"].drop(columns=["_unit"]).copy()
    val = df_work[split_assign == "val"].drop(columns=["_unit"]).copy()
    test = df_work[split_assign == "test"].drop(columns=["_unit"]).copy()

    validate_split_invariants(
        train,
        val,
        test,
        split_name="source_temporal",
        full_df=df,
        date_col=date_col,
        check_source_disjoint=False,
        check_chronology=False,
        check_source_temporal=True,
    )

    print(f"Source+temporal split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print(f"  Test sources: {len(test_sources)} (unseen), val window starts {val_start}")
    print(
        f"  Class dists: train {train['label'].value_counts(normalize=True).round(3).to_dict()}, "
        f"test {test['label'].value_counts(normalize=True).round(3).to_dict()}"
    )
    return train, val, test


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """CLI entry point for `python -m src.data.splits`."""
    import yaml
    from src.pipelines import generate_splits

    parser = argparse.ArgumentParser(description="Generate audited leak-free NewsLies benchmark splits.")
    parser.add_argument("--config", default="configs/global.yaml", help="Path to global YAML config.")
    parser.add_argument("--input", default=None, help="Optional explicit path to annotated parquet/csv corpus.")
    parser.add_argument("--output_dir", "--out-dir", dest="output_dir", default=None, help="Output directory for splits.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument("--as_of_timestamp", default=None, help="Explicit ISO-8601 timestamp cutoff for temporal splits.")
    args = parser.parse_args(argv)

    cfg: Dict[str, Any] = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    seed = args.seed if args.seed is not None else cfg.get("seeds", {}).get("development", 42)
    out_dir = args.output_dir or cfg.get("paths", {}).get("splits_dir", "data/splits")
    sd_cfg = cfg.get("splits", {}).get("source_disjoint", {})
    tmp_cfg = cfg.get("splits", {}).get("temporal", {})
    num_candidates = sd_cfg.get("num_candidates", 500)
    class_tolerance = sd_cfg.get("class_tolerance", 0.03)
    as_of_ts = args.as_of_timestamp or tmp_cfg.get("as_of_timestamp", DEFAULT_AS_OF_TIMESTAMP)

    return generate_splits(
        seed=seed,
        out_dir=out_dir,
        num_candidates=num_candidates,
        class_tolerance=class_tolerance,
        annotated_path=args.input,
        as_of_timestamp=as_of_ts,
    )


if __name__ == "__main__":
    main()
