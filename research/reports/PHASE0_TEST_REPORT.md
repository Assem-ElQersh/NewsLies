# Phase 0 Verification and Regression Test Report

## 1. Test Execution Metadata

- **Date:** 2026-11-27
- **Test Runner:** `pytest 8.4.2`
- **Python Version:** `3.13.9`
- **Execution Command:** `python3 -m pytest tests/ -v`
- **Working Tree:** Branch `research/news-lies-paper1-foundation`
- **Total Tests Collected:** 26
- **Passed:** 26
- **Failed:** 0
- **Skipped:** 0
- **Execution Duration:** 1.64s

---

## 2. Test Suite Breakdown

### 2.1 Duplicate-Safe Splitting and Connected Components (`tests/test_splits_duplicates.py`)

| Test Name | Focus Invariant | Status | Mechanistic Result |
|---|---|---|---|
| `test_exact_duplicates_identical_labels` | Exact duplicates with identical label | PASSED | Articles in `dup_alpha` assigned strictly to identical partition (`train`). |
| `test_exact_duplicates_conflicting_labels` | Duplicate cluster with conflicting labels | PASSED | Tested across seeds [0, 42, 101, 777]; members in `dup_conflict` share single partition across all runs without cross-split leakage. |
| `test_near_duplicates_identical_labels` | Near-duplicate cluster with identical label | PASSED | Near-duplicate cluster 101 held in single partition. |
| `test_near_duplicates_conflicting_labels` | Near-duplicate cluster with conflicting labels | PASSED | Near-duplicate cluster 202 held in single partition across all seeds. |
| `test_transitive_connected_components` | Mixed exact + near-duplicate transitive graph | PASSED | DSU unifies exact and near-duplicate links into single atomic unit; all 3 rows land in identical partition. |
| `test_large_duplicate_component` | 15-article syndicated duplicate cluster | PASSED | Indivisible cluster allocated without recursion error or partition break. |
| `test_missing_duplicate_ids_and_singletons` | `NaN`, `None`, and `-1` cluster IDs | PASSED | Every un-grouped row forms an independent singleton unit ($N = 50$). |
| `test_repeated_execution_deterministic` | Bit-level reproducibility | PASSED | Identical random seeds produce bit-for-bit identical partitions. |
| `test_all_units_indivisible_invariant` | Global unit containment invariant | PASSED | Asserted `len(set(splits)) == 1` for 100% of units across synthetic dataset. |
| `test_multiple_connected_duplicate_pairs` | Multiple independent pairs | PASSED | Verified independent pairs (`dup_pair_1`, `dup_pair_2`, `dup_pair_3`) each remain within single split. |
| `test_unassigned_duplicate_groups` | Malformed strings (`""`, `"None"`, `"nan"`) | PASSED | Malformed strings without `"dup_"` prefix are not grouped into spurious clusters. |

### 2.2 Deterministic Cryptographic Split Fingerprinting (`tests/test_fingerprint.py`)

| Test Name | Focus Invariant | Status | Mechanistic Result |
|---|---|---|---|
| `test_fingerprint_identical_partitions` | Determinism across clones | PASSED | Produces identical 32-character SHA-256 digest. |
| `test_fingerprint_reordered_rows_invariant` | Permutation invariance | PASSED | Canonical lexicographical sorting ensures identical hash regardless of row order. |
| `test_fingerprint_changed_article_membership` | Sensitivity to sample replacement | PASSED | Digest changes when an article is substituted. |
| `test_fingerprint_swapped_split_membership` | Sensitivity to split reassignment | PASSED | Swapping split assignments between two rows produces distinct digest. |
| `test_fingerprint_changed_configuration` | Sensitivity to hyperparameters | PASSED | Digest changes when configuration metadata varies. |
| `test_fingerprint_fallback_content_hash` | Content-based fallback hashing | PASSED | SHA-256 over title and text detects textual changes when IDs are absent. |

### 2.3 Temporal Split Attrition and Disjointness (`tests/test_temporal_splits.py`)

| Test Name | Focus Invariant | Status | Mechanistic Result |
|---|---|---|---|
| `test_temporal_split_chronological_boundaries` | Chronological non-overlap | PASSED | $\max(\text{train}) \le \min(\text{val})$ and $\max(\text{val}) \le \min(\text{test})$. |
| `test_temporal_attrition_reporting_and_filtering` | Attrition reporting | PASSED | Accurately reported 100 raw, 20 missing, 10 invalid, 10 future, and 60 retained (60.00% true retention). |
| `test_temporal_split_rejection_low_coverage` | Fast-fail safety gate | PASSED | Raises `ValueError` when usable date coverage is below minimum threshold. |
| `test_source_temporal_publisher_disjointness` | Publisher isolation in temporal split | PASSED | Zero source overlap between train, val, and test partitions. |

### 2.4 Statistical Evaluation and Bootstrap Reliability (`tests/test_statistical.py`)

| Test Name | Focus Invariant | Status | Mechanistic Result |
|---|---|---|---|
| `test_bootstrap_ci_article_level` | Article-level bootstrap CI | PASSED | Valid confidence interval enclosing the empirical mean. |
| `test_bootstrap_ci_group_level_omitted_classes` | Cluster-aware bootstrap class stability | PASSED | Group resampling with rare class omission executes safely via explicit label passing. |
| `test_paired_model_comparison_effect_size` | Paired comparison & Cohen's d | PASSED | Evaluates delta Macro-F1 with bootstrap CI, Cohen's d effect size, and directional interpretation. |
| `test_per_group_metrics_and_group_macro` | Publisher-level evaluation | PASSED | Computes individual publisher metrics and unweighted macro-average. |
| `test_bonferroni_correction` | Multiple-comparison correction | PASSED | Correctly adjusts alpha threshold across multiple hypotheses. |

---

## 3. Invariants Established

1. **Duplicate Isolation Invariant:** For every exact and near-duplicate cluster $u$, $\left|\{ \text{split}(i) \mid i \in I_u \}\right| = 1$.
2. **Fingerprint Sensitivity Invariant:** Any change in article membership, split assignment, or split configuration strictly alters the 32-character SHA-256 fingerprint.
3. **Temporal Attrition Transparency Invariant:** Temporal filtering explicitly logs pre-filter corpus size, missing date counts, invalid parse failures, and future timestamps, reporting true retention percentage.
4. **Statistical Robustness Invariant:** Cluster-aware bootstrap and paired model comparisons handle class omission gracefully via explicit label parameters and zero-division controls.
