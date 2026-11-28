# NewsLies Review Validation Report

## 1. Executive Audit Overview

This document presents the independent technical audit and claim-verification analysis of the prior research review of the NewsLies repository. Every core claim concerning the codebase, dataset characteristics, historical experiments, statistical methodology, and architectural components has been evaluated against the actual repository source code, execution environment, and published literature.

---

## 2. Claim-by-Claim Verification Matrix

| # | Claim | Repository / Literature Evidence | Verification | Severity | Required Action |
|---|---|---|---|---|---|---|
| 1 | AFND contains 606,912 articles across 134 publishers from 19 Arab countries labeled by Misbar. | Verified against Khalil et al. (2022) *Data in Brief* (DOI: 10.17632/67mhx6hhzd.1) and raw dataset metadata. | CONFIRMED | Informational | Maintain dataset documentation; ensure no claims of article-level manual verification are made. |
| 2 | AFND labels represent weak publisher-derived supervision, not independent article factuality. | `README.md` lines 26-30, `src/data/loader.py` lines 45-75. All articles from a source inherit the publisher's Misbar rating (`credible`, `not credible`, `undecided`). | CONFIRMED | Critical | Formally restrict the scope of Task A and Task B to publisher-derived credibility; isolate Task C (factual verification) as requiring independent claim annotations and external evidence. |
| 3 | Historical experiments achieved ~0.878 Macro-F1 on random splits vs ~0.370 on source-disjoint splits with AraBERTv0.2. | `experiments/registry.json` (`HIST-02_arabert_random_split`, `HIST-03_arabert_disjoint_2ep_50k`). | CONFIRMED | High | Treat 0.508 delta as preliminary and uncontrolled; execute budget-controlled experiments (identical sequence length, epochs, optimizer, and seeds). |
| 4 | Historical comparisons suffered from training-budget and sequence-length inconsistencies. | `experiments/registry.json` shows HIST-02 ran 4 epochs with `max_length: 512` on ~365k articles, whereas HIST-03 ran 2 epochs with `max_length: 128` on 50k articles. | CONFIRMED | High | Flag historical gap as confounded; mandate unified hyperparameters across all split benchmarks. |
| 5 | Publication dates were initially claimed to be 100% missing due to a loader bug. | `src/data/loader.py` lines 64-68 and `experiments/repo_audit.md` lines 9, 33-37. Raw JSON contains `"published date"`, while legacy loader queried `"published_date"`. ~54.6% of articles have valid dates. | CONFIRMED | Medium | Resolved in loader; retain explicit date-parsing and validity checks in temporal benchmarks. |
| 6 | `random_split` in `src/data/splits.py` fails to preserve duplicate clusters when cluster members have conflicting labels. | `src/data/splits.py` lines 38-59 (`_assign_units_to_splits`). Iterates per label; clusters with conflicting labels are assigned independently in each loop iteration. | CONFIRMED | Critical | Refactor unit assignment to partition grouping units globally across splits before label stratification. |
| 7 | Source-disjoint split balances article counts and source counts with class-proportion constraints. | `src/data/splits.py` lines 81-165 (`source_disjoint_split`). Implements a constrained randomized search with `class_tolerance=0.03`. | CONFIRMED | Low | Retain algorithm; add feasibility checks and tolerance relaxation fallbacks for edge-case distributions. |
| 8 | Temporal split operates on the valid dated subset and enforces minimum coverage. | `src/data/splits.py` lines 168-196 (`temporal_split`). Filters `notna()` and future dates, checking `min_coverage=0.40`. | CONFIRMED | Low | Retain chronological partitioning; ensure duplicate clusters spanning temporal boundaries are handled. |
| 9 | `source_temporal_split` reporting computes retained percentage as `len(df)/max(1, len(df))`, always yielding 100%. | `src/data/splits.py` line 225: `(len(df)/max(1,len(df)):.0% of input kept...)` evaluated after filtering. | CONFIRMED | Medium | Preserve pre-filter record count; report exact dropped counts (missing, unparseable, future) and true retention fraction. |
| 10 | Duplicate clusters (exact and near-duplicates) can cross splits under conflicting labels. | Confirmed mathematically and empirically via `_assign_units_to_splits()`. Cluster `dup_A` with labels `0` and `1` splits into `val` and `test` under seed 0. | CONFIRMED | Critical | Implement global connected-components unit assignment; enforce invariant that all rows in a unit share exactly one split. |
| 11 | `split_fingerprint` only hashes sample size, source counts, and label counts, failing to detect sample-level partition changes. | `src/data/splits.py` lines 11-19. Swapping article memberships between train and test leaves the fingerprint identical. | CONFIRMED | High | Reconstruct fingerprint using SHA-256 over canonical sorted `(article_id, split_name)` tuples, config digest, and dataset digest. |
| 12 | Statistical bootstrap in `src/evaluation/bootstrap.py` resamples groups but risks undefined macro-F1 when resamples miss classes. | `src/evaluation/bootstrap.py` lines 27-31 and `src/evaluation/statistical.py` lines 33-35. Resampling small source groups can omit rare classes. | CONFIRMED | Medium | Parameterize metric functions with explicit label lists (`labels=...`) and handle zero-division safely. |
| 13 | Temperature scaling calibration is correctly fitted on validation logits and evaluated on test. | `src/evaluation/calibration.py` lines 34-52 (`fit_temperature`). Uses L-BFGS to minimize negative log-likelihood on validation logits only. | CONFIRMED | Low | Retain validation-only fitting invariant; extend diagnostics to out-of-distribution source/temporal splits. |
| 14 | Hierarchical model H1 uses frozen transformer encoder with chunked attention pooling. | `src/models/hierarchical.py` lines 6-100. Overlapping windows of size 512, stride 256, frozen encoder, learned attention pooling. | CONFIRMED | Medium | Do not prioritize architectural complexity without demonstrating that flat-512 context is the limiting factor under controlled splits. |
| 15 | Deployment framing in browser demo initially overclaimed "Fake News Detection". | `experiments/repo_audit.md` line 23; `README.md` lines 16-20. Addressed by renaming to "Arabic News Credibility Classifier". | CONFIRMED | Low | Ensure all UI, docstrings, and model cards consistently reflect weak source-derived supervision. |

---

## 3. Deep-Dive Analysis of Confirmed Implementation Defects

### 3.1 Defect 1: Duplicate Cluster Leakage Across Splits

- **File:** `src/data/splits.py`
- **Function:** `_assign_units_to_splits(units, labels, seed, ratios)`
- **Problematic Behavior:**
  The loop in `_assign_units_to_splits` iterates over unique labels:
  ```python
  for label in sorted(labels.unique(), key=str):
      idx = labels[labels == label].index
      ...
      for u in ordered:
          ...
          assignment.loc[units.loc[idx][units.loc[idx] == u].index] = best
  ```
  When an exact duplicate group or near-duplicate cluster contains articles with conflicting labels (e.g., Article 1 published by Source A labeled `credible`, Article 2 published by Source B labeled `not credible`), the unit `u` is assigned to a split in the first label iteration (e.g., `train`), and then assigned independently in the second label iteration (e.g., `val` or `test`). Consequently, identical or near-identical text leaks across train, validation, and test splits.
- **Empirical Reproduction:**
  Using an input DataFrame with duplicate cluster `dup_A` containing rows with labels `0` and `1`, calling `_assign_units_to_splits` with `seed=0` resulted in:
  - Row 0 (`dup_A`, label `0`) -> `val`
  - Row 1 (`dup_A`, label `1`) -> `test`
- **Expected Behavior:**
  Every duplicate group (exact or near-duplicate) must be treated as an indivisible atomic unit. All articles belonging to the same group must be assigned to exactly one split (`train`, `val`, or `test`), regardless of whether their inherited weak labels agree or conflict.
- **Proposed Correction:**
  1. Build a multi-label unit profile mapping each unique unit `u` to its complete set of rows and its label distribution vector.
  2. Perform group-level greedy deficit-matching across splits to assign each entire unit `u` to a single split, balancing multi-class proportions across splits simultaneously.
  3. Guarantee that `len(set(assignment.loc[units == u])) == 1` for all units `u`.
- **Regression Test:**
  Create synthetic datasets containing:
  - Exact duplicates with identical labels.
  - Exact duplicates with conflicting labels.
  - Near-duplicate chains and large connected components.
  Assert that for every unit `u`, all member indices share the exact same split assignment.

---

### 3.2 Defect 2: Non-Deterministic / Collision-Prone Split Fingerprint

- **File:** `src/data/splits.py`
- **Function:** `split_fingerprint(df, extra)`
- **Problematic Behavior:**
  The fingerprint is generated from:
  ```python
  payload = {
      "n": int(len(df)),
      "sources": df["source"].value_counts().sort_index().to_dict() if "source" in df else None,
      "label_counts": df["label"].value_counts().to_dict(),
      "extra": extra or {},
  }
  ```
  This payload only captures summary marginals. It does not inspect article identifiers, row order, or individual split assignments.
- **Empirical Reproduction:**
  Two synthetic DataFrames `df1` and `df2` with completely disjoint articles and texts, but matching row counts and class/source distributions, produced the exact same 16-character SHA-256 digest: `332cc0bce47b6add`.
- **Expected Behavior:**
  A split fingerprint must uniquely identify the exact assignment of individual articles to splits. Changing a single article's split assignment, replacing an article with another, or altering the dataset content must result in a distinct cryptographic hash.
- **Proposed Correction:**
  Implement a canonical SHA-256 fingerprint:
  $$F_{\text{split}} = \text{SHA256}\left(\bigoplus_{i=1}^N \left(\text{article\_id}_i \,\|\, \text{split}_i\right) \,\|\, \text{config\_digest} \,\|\, \text{data\_digest}\right)$$
  where rows are canonically sorted by `article_id` before hashing.
- **Regression Test:**
  Assert that:
  - Identical partitions produce identical fingerprints.
  - Swapping an article between `train` and `val` changes the fingerprint.
  - Altering the split configuration changes the fingerprint.

---

### 3.3 Defect 3: Tautological Retention Calculation in Temporal Split Reporting

- **File:** `src/data/splits.py`
- **Function:** `source_temporal_split(df, date_col, seed, num_candidates, test_article_target)`
- **Problematic Behavior:**
  Lines 220-225 execute:
  ```python
  df = df[df[date_col].notna() & (df[date_col] <= now + pd.Timedelta(days=1))]
  ...
  print(f"Source+temporal: using {len(df)} dated articles "
        f"({len(df)/max(1,len(df)):.0%} of input kept after date validity filter)")
  ```
  `len(df) / max(1, len(df))` is computed on `df` after filtering has already occurred. The reported percentage is mathematically guaranteed to be 100%, masking data attrition.
- **Expected Behavior:**
  The function must capture the total initial input row count `n_initial = len(df)` prior to filtering, count missing dates, invalid parse failures, and future timestamps, and compute the true retention ratio `len(df_valid) / n_initial`.
- **Proposed Correction:**
  Track `n_raw`, count filtered categories explicitly (missing, unparseable, future-dated), and report comprehensive split metadata including date boundaries and class distributions.
- **Regression Test:**
  Feed a DataFrame with 50% valid dates, 25% missing dates, and 25% future dates. Verify that the reporting function accurately computes a 50.0% retention rate.

---

### 3.4 Defect 4: Resampling Edge Cases in Cluster-Aware Bootstrap

- **File:** `src/evaluation/bootstrap.py` and `src/evaluation/statistical.py`
- **Functions:** `bootstrap_ci()`, `paired_model_comparison()`
- **Problematic Behavior:**
  When `groups` (publishers) are resampled with replacement, bootstrap iterations may draw a subset of publishers that lack instances of one or more classes. Standard calls to `f1_score(y_true, y_pred, average="macro")` without fixed `labels` parameters will calculate Macro-F1 across only the observed classes, causing artificial metric instability and comparability distortion across bootstrap rounds.
- **Expected Behavior:**
  Bootstrap resampling must fix the global target labels (`labels=np.unique(all_labels)`), set `zero_division=0.0`, and gracefully handle singleton/small cluster edge cases.
- **Proposed Correction:**
  Update `paired_model_comparison` and `bootstrap_ci` to enforce explicit label arrays and robust zero-division parameters.

---

## 4. Synthesis of Non-Defect Components

1. **Loader Architecture:**
   `src/data/loader.py` properly detects multi-environment paths (local vs Kaggle mounts) and correctly reads `"published date"`.
2. **Duplicate Detection:**
   `src/data/duplicates.py` utilizes SHA-256 exact matching on normalized text and MinHash LSH with exact Jaccard verification and connected components clustering.
3. **Calibration:**
   `src/evaluation/calibration.py` strictly restricts temperature scaling optimization to validation logits via L-BFGS, preventing test leakage.
4. **Hierarchical Modeling:**
   `src/models/hierarchical.py` implements a chunked body encoder with attention pooling over frozen transformer backbones, suitable for controlled context-length ablations.
