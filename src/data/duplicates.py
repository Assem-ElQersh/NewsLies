import hashlib
import json
import os
import re
import zlib
from collections import Counter, defaultdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

HASHING_ALGORITHM_VERSION = "crc32_fnv64_perm_v2"
PREPROCESSING_VERSION = "1.0"


def _normalize_for_hash(text: Any) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def _resolve_article_ids(df: pd.DataFrame) -> list:
    if "article_id" in df.columns:
        return df["article_id"].fillna("").astype(str).tolist()
    if "id" in df.columns:
        return df["id"].fillna("").astype(str).tolist()
    titles = df["title"].fillna("").astype(str).tolist() if "title" in df.columns else [""] * len(df)
    texts = df["text"].fillna("").astype(str).tolist() if "text" in df.columns else [""] * len(df)
    return [
        hashlib.sha256(f"{t}\u2016{b}".encode("utf-8", errors="replace")).hexdigest()[:16]
        for t, b in zip(titles, texts)
    ]


def compute_corpus_cache_manifest(
    df: pd.DataFrame,
    threshold: float = 0.8,
    num_perm: int = 128,
    rows_per_band: int = 8,
    shingle_k: int = 5,
    preprocessing_version: str = PREPROCESSING_VERSION,
) -> Dict[str, Any]:
    """The mechanistic justification for this step is: binding near-duplicate cluster caches
    to a cryptographic manifest of article IDs, text content digests, row order, and LSH
    hyperparameters prevents stale cluster IDs from being silently attached to modified or
    reordered corpora of identical length.
    """
    n = len(df)
    article_ids = _resolve_article_ids(df)
    titles = df["title"].fillna("").astype(str).tolist() if "title" in df.columns else [""] * n
    texts = df["text"].fillna("").astype(str).tolist() if "text" in df.columns else [""] * n
    sources = df["source"].fillna("").astype(str).tolist() if "source" in df.columns else [""] * n
    labels = df["label"].fillna("").astype(str).tolist() if "label" in df.columns else [""] * n

    content_hasher = hashlib.sha256()
    order_hasher = hashlib.sha256()
    id_hasher = hashlib.sha256()

    for idx, (aid, src, lbl, ttl, txt) in enumerate(zip(article_ids, sources, labels, titles, texts)):
        row_sig = hashlib.sha256(
            f"{src}\t{lbl}\t{ttl}\t{txt}".encode("utf-8", errors="replace")
        ).hexdigest()
        content_hasher.update(f"{aid}\t{row_sig}\n".encode("utf-8"))
        order_hasher.update(f"{idx}\t{aid}\t{row_sig}\n".encode("utf-8"))
        id_hasher.update(f"{aid}\n".encode("utf-8"))

    return {
        "total_rows": int(n),
        "dataset_content_digest": content_hasher.hexdigest(),
        "article_ids_digest": id_hasher.hexdigest(),
        "row_order_fingerprint": order_hasher.hexdigest(),
        "preprocessing_version": str(preprocessing_version),
        "threshold": float(threshold),
        "num_perm": int(num_perm),
        "rows_per_band": int(rows_per_band),
        "shingle_k": int(shingle_k),
        "hashing_algorithm_version": HASHING_ALGORITHM_VERSION,
    }


def validate_near_dup_cache(
    df: pd.DataFrame,
    persist_path: str,
    threshold: float = 0.8,
    num_perm: int = 128,
    rows_per_band: int = 8,
    shingle_k: int = 5,
    preprocessing_version: str = PREPROCESSING_VERSION,
) -> pd.DataFrame:
    """The mechanistic justification for this step is: verifying every cryptographic and
    parametric invariant of a persisted near-duplicate cache before reuse guarantees that
    any mutation in article content, ordering, or deduplication threshold invalidates the
    stale cache deterministically.
    """
    if not os.path.exists(persist_path):
        raise FileNotFoundError(f"Near-duplicate cache file not found: {persist_path}")
    manifest_path = f"{persist_path}.manifest.json"
    if not os.path.exists(manifest_path):
        raise ValueError(
            f"Near-duplicate cache manifest missing at '{manifest_path}'. "
            "Refusing to load unverified cache."
        )

    with open(manifest_path, encoding="utf-8") as f:
        saved_manifest = json.load(f)

    expected_manifest = compute_corpus_cache_manifest(
        df,
        threshold=threshold,
        num_perm=num_perm,
        rows_per_band=rows_per_band,
        shingle_k=shingle_k,
        preprocessing_version=preprocessing_version,
    )

    for key in (
        "total_rows",
        "dataset_content_digest",
        "article_ids_digest",
        "row_order_fingerprint",
        "preprocessing_version",
        "threshold",
        "num_perm",
        "rows_per_band",
        "shingle_k",
        "hashing_algorithm_version",
    ):
        if saved_manifest.get(key) != expected_manifest.get(key):
            raise ValueError(
                f"Stale or incompatible near-duplicate cache at '{persist_path}': "
                f"mismatch on '{key}' (cached={saved_manifest.get(key)!r} vs "
                f"current={expected_manifest.get(key)!r})."
            )

    if persist_path.endswith(".csv"):
        cached = pd.read_csv(persist_path)
    else:
        cached = pd.read_parquet(persist_path)

    if len(cached) != len(df):
        raise ValueError(
            f"Cache row count {len(cached)} != current corpus length {len(df)}."
        )
    if "near_duplicate_cluster_id" not in cached.columns:
        raise ValueError("Cached file is missing 'near_duplicate_cluster_id' column.")
    return cached


def exact_duplicate_audit(df: pd.DataFrame, assign: bool = True) -> dict:
    """Independent audit of exact duplicates (normalized title + normalized body -> SHA-256)."""
    keys = (
        df["title"].fillna("").map(_normalize_for_hash)
        + " \u2016 "
        + df["text"].fillna("").map(_normalize_for_hash)
    ).map(_sha256)
    counts = Counter(keys)
    n_dupes = int(sum(c - 1 for c in counts.values() if c > 1))
    n_groups = int(sum(1 for c in counts.values() if c > 1))
    report = {
        "total_articles": len(df),
        "exact_duplicate_articles": n_dupes,
        "exact_duplicate_pct": n_dupes / max(1, len(df)),
        "duplicate_groups": n_groups,
    }
    print(
        f"Exact duplicates: {n_dupes} redundant articles in {n_groups} groups "
        f"({report['exact_duplicate_pct']:.2%})."
    )

    frame = None
    if assign:
        frame = df.copy()
        frame["dup_group_id"] = [f"dup_{k[:12]}" if counts[k] > 1 else None for k in keys]
    report["frame"] = frame
    return report


def _shingles(text: str, k: int = 5):
    words = str(text).split()
    if not words:
        return iter(())
    if len(words) < k:
        return iter([" ".join(words)])
    return (" ".join(words[i : i + k]) for i in range(len(words) - k + 1))


def _token_hash(word: str) -> int:
    return zlib.crc32(word.encode("utf-8")) & 0xFFFFFFFF


def _doc_shingles_uint64(text: str, k: int = 5) -> np.ndarray:
    words = str(text).split()
    if len(words) == 0:
        return np.empty(0, dtype=np.uint64)
    if len(words) < k:
        # Fallback single shingle for short texts (< k words) so short claims are not ignored
        C = np.uint64(0x100000001B3)
        acc = np.zeros(1, dtype=np.uint64)
        for w in words:
            acc = acc * C + np.uint64(_token_hash(w))
        return acc
    h = np.array([_token_hash(w) for w in words], dtype=np.uint64)
    w = np.lib.stride_tricks.sliding_window_view(h, k)
    acc = np.zeros(w.shape[0], dtype=np.uint64)
    C = np.uint64(0x100000001B3)
    for j in range(k):
        acc = acc * C + w[:, j]
    return acc


_ODD_MULT = np.uint64(0x9E3779B97F4A7C15)
_PRIME_STEP = np.uint64(0xC2B2AE3D27D4EB4F)


def _signatures_for_docs(texts, num_perm: int, k: int = 5) -> Tuple[np.ndarray, np.ndarray, int]:
    """Vectorized permutation-signatures with short-document tracking."""
    sigs = np.full((len(texts), num_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    short_docs_count = 0
    mult = _ODD_MULT * (np.arange(num_perm, dtype=np.uint64) + 1)
    step = _PRIME_STEP * (np.arange(num_perm, dtype=np.uint64) + np.uint64(7919))
    for i, t in enumerate(texts):
        word_count = len(str(t).split())
        if 0 < word_count < k:
            short_docs_count += 1
        x = _doc_shingles_uint64(t, k)
        lengths[i] = len(x)
        if len(x) == 0:
            continue
        vals = np.multiply.outer(mult, x) + step[:, None]
        sigs[i] = vals.min(axis=1)
    return sigs, lengths, short_docs_count


def near_duplicate_audit(
    df: pd.DataFrame,
    threshold: float = 0.8,
    num_perm: int = 128,
    sample: Optional[int] = None,
    seed: int = 42,
    persist_path: Optional[str] = None,
    shingle_k: int = 5,
):
    """Approximate MinHash/LSH candidate discovery followed by exact Jaccard verification
    and connected-component clustering.
    """
    from datasketch import MinHash, MinHashLSH

    full_corpus_size = len(df)
    work = df.reset_index(drop=True)
    is_sampled = bool(sample is not None and sample < len(work))
    if is_sampled:
        work = work.sample(n=sample, random_state=seed).reset_index(drop=True)
        print(f"Near-dup audit running on a seeded sample of {len(work)}/{full_corpus_size} articles.")

    texts = (work["title"].fillna("").astype(str) + " " + work["text"].fillna("").astype(str)).tolist()

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes = {}
    shingle_cache = {}
    short_docs_count = 0
    empty_docs_count = 0
    for idx, text in enumerate(texts):
        wc = len(str(text).split())
        if wc == 0:
            empty_docs_count += 1
        elif wc < shingle_k:
            short_docs_count += 1
        m = MinHash(num_perm=num_perm)
        sh = list(_shingles(text, k=shingle_k))
        shingle_cache[idx] = set(sh)
        for s in sh:
            m.update(s.encode("utf8"))
        lsh.insert(str(idx), m)
        minhashes[str(idx)] = m

    candidate_pairs = set()
    for idx in range(len(work)):
        for other in lsh.query(minhashes[str(idx)]):
            j = int(other)
            if j != idx:
                candidate_pairs.add((min(idx, j), max(idx, j)))
    print(f"LSH candidate pairs: {len(candidate_pairs)}")

    def jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 0.0
        inter = len(a & b)
        return inter / (len(a) + len(b) - inter)

    verified_pairs = [
        (i, j) for i, j in sorted(candidate_pairs)
        if jaccard(shingle_cache[i], shingle_cache[j]) >= threshold
    ]
    print(f"Jaccard-verified pairs (>= {threshold}): {len(verified_pairs)}")

    parent = list(range(len(work)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in verified_pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    cluster_of = {}
    next_id = 0
    cluster_ids = []
    members = defaultdict(list)
    for idx in range(len(work)):
        root = find(idx)
        if root not in cluster_of:
            cluster_of[root] = next_id
            next_id += 1
        cid = cluster_of[root]
        cluster_ids.append(cid)
        members[cid].append(idx)

    multi = {cid: mem for cid, mem in members.items() if len(mem) > 1}
    work["near_duplicate_cluster_id"] = [-1 if len(members[c]) == 1 else c for c in cluster_ids]

    cache_manifest = compute_corpus_cache_manifest(
        work,
        threshold=threshold,
        num_perm=num_perm,
        rows_per_band=8,
        shingle_k=shingle_k,
    )

    report = {
        "articles_audited": len(work),
        "full_corpus_size": full_corpus_size,
        "is_sampled": is_sampled,
        "sample_size": len(work) if is_sampled else full_corpus_size,
        "detection_guarantee": "approximate_lsh_candidates_with_exact_jaccard_verification",
        "lsh_candidate_pairs": len(candidate_pairs),
        "skipped_lsh_buckets": 0,
        "short_docs_under_k_tokens": short_docs_count,
        "empty_docs_count": empty_docs_count,
        "verified_pairs": len(verified_pairs),
        "near_duplicate_clusters": len(multi),
        "articles_in_clusters": int(sum(len(m) for m in multi.values())),
        "redundant_articles_if_keep_first": int(sum(len(m) - 1 for m in multi.values())),
        "threshold": threshold,
        "num_perm": num_perm,
        "shingle_k": shingle_k,
        "cache_manifest": cache_manifest,
    }
    print(
        f"Near-duplicate clusters (>1 member): {len(multi)}, covering "
        f"{report['articles_in_clusters']} articles."
    )

    if persist_path:
        os.makedirs(os.path.dirname(persist_path) or ".", exist_ok=True)
        if persist_path.endswith(".csv"):
            work[["near_duplicate_cluster_id"]].to_csv(persist_path, index=False)
            pairs_path = persist_path.replace(".csv", "_pairs.parquet")
        else:
            work[["near_duplicate_cluster_id"]].to_parquet(persist_path, index=False)
            pairs_path = persist_path.replace(".parquet", "_pairs.parquet")
        pd.DataFrame([{"a": i, "b": j} for i, j in verified_pairs]).to_parquet(
            pairs_path, index=False
        )
        with open(f"{persist_path}.manifest.json", "w", encoding="utf-8") as mf:
            json.dump(cache_manifest, mf, indent=2, sort_keys=True)

    report["frame"] = work
    return report


def _banded_candidates(
    sigs: np.ndarray,
    rows_per_band: int = 8,
    max_bucket: int = 50,
) -> Tuple[set, int]:
    """LSH banding returning (candidate_pairs, skipped_buckets_count)."""
    n, num_perm = sigs.shape
    bands = []
    for b0 in range(0, num_perm - rows_per_band + 1, rows_per_band):
        bands.append((sigs[:, b0 : b0 + rows_per_band]).copy())
    pairs = set()
    skipped_buckets = 0
    for band in bands:
        keys = {}
        for i in range(n):
            key = band[i].tobytes()
            bucket = keys.get(key)
            if bucket is None:
                keys[key] = [i]
            else:
                if len(bucket) >= max_bucket:
                    skipped_buckets += 1
                    continue
                for j in bucket:
                    pairs.add((j, i) if j < i else (i, j))
                bucket.append(i)
    return pairs, skipped_buckets


def near_duplicate_audit_fast(
    df: pd.DataFrame,
    threshold: float = 0.8,
    num_perm: int = 128,
    rows_per_band: int = 8,
    sample: Optional[int] = None,
    seed: int = 42,
    persist_path: Optional[str] = None,
    shingle_k: int = 5,
    max_bucket: int = 50,
):
    """Full-corpus near-duplicate audit using vectorized permutation signatures.

    Note: LSH banding with max_bucket pruning performs approximate candidate discovery
    followed by exact Jaccard verification over k-word shingles. Skipped bucket counts,
    sampling status, short-document counts, and corpus-bound cache manifests are
    explicitly exposed in the returned report.
    """
    full_corpus_size = len(df)
    work = df.reset_index(drop=True)
    is_sampled = bool(sample is not None and sample < len(work))
    if is_sampled:
        work = work.sample(n=sample, random_state=seed).reset_index(drop=True)
        print(f"Fast near-dup audit on seeded sample of {len(work)}/{full_corpus_size} articles.")

    texts = (
        work["title"].fillna("").astype(str) + " " + work["text"].fillna("").astype(str)
    ).tolist()

    print("Computing permutation signatures...")
    sigs, lengths, short_docs_count = _signatures_for_docs(texts, num_perm, k=shingle_k)
    empty = lengths == 0
    empty_docs_count = int(empty.sum())
    print(
        f"Signatures done. Empty docs: {empty_docs_count} | "
        f"Short docs (<{shingle_k} words): {short_docs_count}"
    )

    print("LSH banding for candidates...")
    raw_pairs, skipped_buckets = _banded_candidates(
        sigs[~empty], rows_per_band=rows_per_band, max_bucket=max_bucket
    )
    remap = np.flatnonzero(~empty)
    candidate_pairs = {(int(remap[i]), int(remap[j])) for i, j in raw_pairs}
    print(
        f"Candidate pairs from {num_perm // rows_per_band} bands: {len(candidate_pairs)} "
        f"(skipped large bucket insertions: {skipped_buckets})"
    )

    def jaccard_exact(i: int, j: int) -> float:
        a = set(_doc_shingles_uint64(texts[i], k=shingle_k).tolist())
        b = set(_doc_shingles_uint64(texts[j], k=shingle_k).tolist())
        union = len(a | b)
        return (len(a & b) / union) if union else 0.0

    verified_pairs = [
        (i, j) for i, j in sorted(candidate_pairs) if jaccard_exact(i, j) >= threshold
    ]
    print(f"Jaccard-verified pairs (>= {threshold}): {len(verified_pairs)}")

    parent = list(range(len(work)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in verified_pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    members = defaultdict(list)
    for idx in range(len(work)):
        members[find(idx)].append(idx)

    root_to_cluster, next_id = {}, 0
    cluster_ids = np.full(len(work), -1, dtype=np.int64)
    for idx in range(len(work)):
        r = find(idx)
        grp = members[r]
        if len(grp) > 1:
            if r not in root_to_cluster:
                root_to_cluster[r] = next_id
                next_id += 1
            cluster_ids[idx] = root_to_cluster[r]
    multi = next_id
    articles_in_clusters = int((cluster_ids >= 0).sum())
    redundant = sum(
        len(members[r]) - 1
        for r in set(find(i) for i in range(len(work)))
        if len(members[r]) > 1
    )

    cache_manifest = compute_corpus_cache_manifest(
        work,
        threshold=threshold,
        num_perm=num_perm,
        rows_per_band=rows_per_band,
        shingle_k=shingle_k,
    )

    report = {
        "articles_audited": len(work),
        "full_corpus_size": full_corpus_size,
        "is_sampled": is_sampled,
        "sample_size": len(work) if is_sampled else full_corpus_size,
        "method": "vectorized_signatures+banded_lsh+exact_jaccard",
        "detection_guarantee": "approximate_lsh_candidates_with_exact_jaccard_verification",
        "lsh_candidate_pairs": len(candidate_pairs),
        "skipped_lsh_buckets": int(skipped_buckets),
        "short_docs_under_k_tokens": int(short_docs_count),
        "empty_docs_count": int(empty_docs_count),
        "verified_pairs": len(verified_pairs),
        "near_duplicate_clusters": multi,
        "articles_in_clusters": articles_in_clusters,
        "redundant_articles_if_keep_first": redundant,
        "threshold": threshold,
        "num_perm": num_perm,
        "rows_per_band": rows_per_band,
        "shingle_k": shingle_k,
        "max_bucket": max_bucket,
        "cache_manifest": cache_manifest,
    }
    print(
        f"Near-dup clusters (>1 member): {multi} covering {articles_in_clusters} articles "
        f"({redundant} redundant)."
    )

    work["near_duplicate_cluster_id"] = cluster_ids
    if persist_path:
        os.makedirs(os.path.dirname(persist_path) or ".", exist_ok=True)
        work[["near_duplicate_cluster_id"]].to_parquet(persist_path, index=False)
        pd.DataFrame(verified_pairs, columns=["a", "b"]).to_parquet(
            persist_path.replace(".parquet", "_pairs.parquet"), index=False
        )
        with open(f"{persist_path}.manifest.json", "w", encoding="utf-8") as mf:
            json.dump(cache_manifest, mf, indent=2, sort_keys=True)

    report["frame"] = work
    return report
