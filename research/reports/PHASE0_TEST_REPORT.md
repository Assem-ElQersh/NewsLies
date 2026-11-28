# Phase 0 & Pass 1--3 Verification and Regression Test Report

The mechanistic justification for this step is: Documenting the complete 54-test unit, data-contract, and end-to-end integration test suite verifying every remediation across label mapping, partition fingerprinting, duplicate containment, chronology-preserving temporal splits, paired teacher-student distillation, hierarchical special-token chunking, diagnostic probes, feature interventions, statistical estimators, and ONNX deployment provenance.

---

## 1. Test Execution Metadata

- **Date:** 2026-11-28
- **Test Runner:** `pytest 8.4.2`
- **Python Version:** `3.13.9` (CI workflow `.github/workflows/tests.yml` also configured for Python `3.11` and `3.12`)
- **Execution Command:** `python -m pytest tests/ -v`
- **Unified Branch:** `main`
- **Total Tests Collected:** 54
- **Passed:** 54
- **Failed:** 0
- **Warnings:** 0
- **Skipped:** 0

---

## 2. Test Suite Breakdown

### 2.1 Canonical Label Mapping & Data Contracts (`tests/test_label_mapping.py` -- 11 tests)

| Test Name | Focus Invariant | Status | Mechanistic Result |
| :--- | :--- | :--- | :--- |
| `test_canonical_label_constants` | Canonical `LABEL_TO_ID` dictionary | PASSED | `credible: 0`, `not credible: 1`, `undecided: 2` invariant. |
| `test_missing_class_combinations_preserve_canonical_ids[0..6]` | 7 missing-class & permuted combinations | PASSED | Omitted classes never shift remaining class indices across partitions. |
| `test_unexpected_and_null_labels_rejected` | Schema enforcement | PASSED | Unknown or null labels raise `ValueError`. |
| `test_load_splits_preserves_canonical_ids_across_partitions` | `_load_splits` partition consistency | PASSED | `train`, `val`, and `test` with missing classes retain identical global class IDs. |
| `test_loader_data_contracts_and_path_traversal_guard` | `validate_source_id` & JSON schemas | PASSED | Path traversal (`../`) and malformed `sources.json` / `scraped_articles.json` rejected. |

### 2.2 Duplicate-Safe Splitting & Cross-Publisher Source Components (`tests/test_splits_duplicates.py` -- 15 tests)

| Test Name | Focus Invariant | Status | Mechanistic Result |
| :--- | :--- | :--- | :--- |
| `test_exact_duplicates_identical_labels` | Exact duplicates with identical label | PASSED | Assigned atomically to single partition. |
| `test_exact_duplicates_conflicting_labels` | Conflicting weak labels in exact duplicates | PASSED | Tested across seeds `[0, 42, 101, 777]`; zero cross-split fragmentation. |
| `test_near_duplicates_identical_labels` | Near-duplicate cluster containment | PASSED | Cluster 101 assigned to single partition. |
| `test_near_duplicates_conflicting_labels` | Near-duplicate cluster with conflicting labels | PASSED | Cluster 202 assigned to single partition across seeds. |
| `test_transitive_connected_components` | Transitive exact + near-duplicate graph | PASSED | DSU unifies transitive edges into single indivisible unit. |
| `test_large_duplicate_component` | 15-article syndicated cluster | PASSED | Allocated atomically without recursion or stratification failure. |
| `test_missing_duplicate_ids_and_singletons` | `NaN`, `None`, `-1` cluster IDs | PASSED | Un-grouped rows form distinct singleton units. |
| `test_repeated_execution_deterministic` | Bit-level reproducibility | PASSED | Identical seeds produce identical partitions. |
| `test_all_units_indivisible_invariant` | Global unit containment | PASSED | 100% of units reside in exactly one split. |
| `test_multiple_connected_duplicate_pairs` | Independent duplicate pairs | PASSED | Each pair stays within a single split. |
| `test_unassigned_duplicate_groups` | Malformed ID strings (`""`, `"None"`, `"nan"`) | PASSED | Not merged into spurious clusters. |
| `test_source_disjoint_cross_publisher_exact_duplicates` | Cross-publisher syndicated exact duplicates | PASSED | `_source_connected_components` links publishers sharing `dup_syndicated_17`; zero cross-split leakage across seeds. |
| `test_source_disjoint_cross_publisher_near_duplicates` | Cross-publisher near-duplicate cluster | PASSED | 3 publishers linked by near-duplicate cluster 555 assigned to same partition. |
| `test_source_disjoint_infeasible_linked_component_raises` | Infeasible linked source graph detection | PASSED | Fails fast with diagnostic `RuntimeError` rather than violating constraints. |
| `test_validate_split_invariants_detects_violations` | Global `validate_split_invariants` gate | PASSED | Raises `ValueError` when cross-partition duplicates or source overlaps exist. |

### 2.3 Full 64-Character Partition & Manifest Fingerprinting (`tests/test_fingerprint.py` -- 8 tests)

| Test Name | Focus Invariant | Status | Mechanistic Result |
| :--- | :--- | :--- | :--- |
| `test_fingerprint_identical_partitions` | Full 256-bit (64-hex-char) SHA-256 digest | PASSED | Identical inputs yield identical 64-character SHA-256 digest. |
| `test_fingerprint_reordered_rows_invariant` | Row permutation invariance | PASSED | Canonical sorting ensures permutation invariance. |
| `test_fingerprint_changed_article_membership` | Article substitution sensitivity | PASSED | Digest changes when any article ID or content changes. |
| `test_fingerprint_swapped_split_membership` | Partition swap sensitivity | PASSED | Swapping split assignments alters digest. |
| `test_fingerprint_changed_configuration` | Configuration sensitivity | PASSED | Varying split metadata alters digest. |
| `test_fingerprint_fallback_content_hash` | Content-based fallback ID | PASSED | Detects text mutations when `article_id` is absent. |
| `test_fingerprint_requires_split_column_when_enforced` | Missing split column guard | PASSED | `require_split_col=True` rejects DataFrames without explicit `split` labels. |
| `test_generate_splits_manifest_encodes_all_partitions` | End-to-end `generate_splits()` manifest verification | PASSED | Recomputes `fingerprint_partitions(train, val, test)` across all 4 split families and confirms swapping `val` and `test` alters manifest hashes. |

### 2.4 Chronology-Preserving Temporal Splits & Deterministic Cutoff (`tests/test_temporal_splits.py` -- 7 tests)

| Test Name | Focus Invariant | Status | Mechanistic Result |
| :--- | :--- | :--- | :--- |
| `test_temporal_split_chronological_boundaries` | Chronological non-overlap | PASSED | $\max(\text{train}) \le \min(\text{val})$ and $\max(\text{val}) \le \min(\text{test})$. |
| `test_temporal_attrition_reporting_and_filtering` | Pre-filter attrition accounting | PASSED | Reports 100 raw, 20 missing, 10 invalid, 10 future, and 60 retained (60.00%). |
| `test_temporal_split_rejection_low_coverage` | Minimum date coverage gate | PASSED | Raises `ValueError` when usable dates fall below `min_coverage`. |
| `test_source_temporal_publisher_disjointness` | Source and chronological isolation | PASSED | Zero source overlap and $\max(\text{train}) \le \min(\text{val}) \le \min(\text{test})$. |
| `test_temporal_split_duplicate_crossing_cutoffs_preserves_chronology` | Adversarial boundary-crossing duplicates (`temporal_split`) | PASSED | Excludes (or rejects under `boundary_policy="reject"`) boundary-straddling clusters without violating chronology or duplicate containment. |
| `test_source_temporal_split_duplicate_crossing_cutoffs_preserves_chronology` | Adversarial boundary-crossing duplicates (`source_temporal_split`) | PASSED | Preserves publisher disjointness, duplicate containment, and strict chronology simultaneously. |
| `test_temporal_splits_deterministic_as_of_timestamp` | Deterministic snapshot cutoff | PASSED | `as_of_timestamp` produces deterministic retention independent of machine clock. |

### 2.5 Statistical Protocol, Effect Sizes & Selective Risk-Coverage (`tests/test_statistical.py` -- 7 tests)

| Test Name | Focus Invariant | Status | Mechanistic Result |
| :--- | :--- | :--- | :--- |
| `test_bootstrap_default_iterations_match_protocol` | Default $B = 10,000$ iterations | PASSED | Verified `n_boot=10000` default in `bootstrap_ci` and `paired_model_comparison`. |
| `test_bootstrap_ci_article_level` | Article-level bootstrap CI | PASSED | Valid percentile CI enclosing point estimate. |
| `test_bootstrap_ci_group_level_omitted_classes` | Cluster-aware bootstrap under class omission | PASSED | Group resampling executes safely when resampled publishers omit classes. |
| `test_paired_model_comparison_effect_size_and_p_value` | Pseudo-$p$-value, `bootstrap_standardized_diff`, `paired_cohens_dz`, dynamic `metric_a` | PASSED | Returns two-sided bootstrap $p$-value, both effect sizes, and supports `"macro_f1"`, `"accuracy"`, `"mcc"`. |
| `test_per_group_metrics_single_class_publishers` | Single-class per-publisher recall/accuracy | PASSED | Reports non-degenerate `accuracy`, `class_recall`, and `group_accuracy_mean`. |
| `test_bonferroni_correction` | Family-wise error rate control | PASSED | Adjusts $\alpha / m$ accurately. |
| `test_calibration_mce_and_selective_risk_coverage` | ECE, MCE, and Risk-Coverage AURC | PASSED | Computes ECE, MCE, selective risk-coverage curve, and AURC. |

### 2.6 End-to-End Model, Cache, Probe, Intervention, CLI & ONNX Integration (`tests/test_integration_pipeline.py` -- 6 tests)

| Test Name | Focus Invariant | Status | Mechanistic Result |
| :--- | :--- | :--- | :--- |
| `test_paired_distillation_teacher_student_integration` | `PairedDistillationDataset` + `DistillationTrainer` | PASSED | Teacher consumes subword IDs (`40000+`) while BiGRU student consumes classical vocab IDs (`0..19`) during training and `ClassicalDataset` evaluation. |
| `test_hierarchical_chunking_special_tokens_and_frozen_eval_mode` | `ChunkedBodyEncoder` & `HierarchicalClassifier` | PASSED | Every chunk starts with `[CLS]` and ends with `[SEP]`; frozen encoder remains in `.eval()` mode after `.train()`. |
| `test_trainer_incomplete_grad_accum_and_stale_checkpoint_guard` | Exact accumulation normalization & stale checkpoint guard | PASSED | Incomplete final accumulation window normalized by actual window size; NaN validation runs raise `RuntimeError` instead of loading stale checkpoints. |
| `test_near_duplicate_cache_manifest_invalidation_and_short_docs` | Corpus-bound cache manifest & `<5`-word docs | PASSED | Content mutations or row permutations with identical row count invalidate cache; `<5`-word short docs clustered via fallback shingle. |
| `test_probes_interventions_and_deployment_bundle` | Probes, 6 interventions, lexicon, ONNX manifest | PASSED | Rejects 100% unseen publishers in closed-set publisher probe; runs all 6 interventions and verifies `docs/deployment_manifest.json` + `docs/model.onnx`. |
| `test_cli_entrypoints_end_to_end` | All documented CLI modules | PASSED | Executes `src.data.splits`, `src.models.train_classical`, `src.evaluation.probes`, `src.evaluation.interventions`, and `src.evaluation.statistical` CLIs end-to-end. |
