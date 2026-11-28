# NewsLies Benchmark Protocol: Arabic News Credibility under Controlled Distribution Shift

The mechanistic justification for this step is: Specifying the canonical task boundaries, partition invariants, cryptographic manifest verification, diagnostic probing contracts, statistical estimators, and implementation status governing the NewsLies benchmark.

---

## 1. Problem Formulation and Task Scope

Misinformation benchmarks frequently confound source recognition with factual claim verification. NewsLies establishes an empirical benchmark designed to isolate and quantify shortcut learning in Arabic news credibility classification under weak, source-derived supervision.

### 1.1 Formal Task Definitions

1. **Task A -- Source-Induced Credibility Classification (In-Distribution):**
   Predict the credibility label $Y_s \in \{\text{credible}, \text{not credible}, \text{undecided}\}$ inherited from the parent publisher $S$, given the full article text $X$:
   $$\hat{Y} = f_\theta(X) \approx P(Y_s \mid X)$$
   Evaluated on duplicate-safe random stratified partitions where articles from publisher $S$ appear in both training and test sets. High performance reflects both content-based credibility signals and publisher-specific stylistic or entity shortcuts.

2. **Task B -- Cross-Source Credibility Generalization (Out-of-Distribution):**
   Predict the publisher-derived credibility label $Y_s$ for articles originating from unseen publishers $S_{\text{test}} \cap S_{\text{train}} = \emptyset$:
   $$\hat{Y} = f_\theta(X) \quad \text{where} \quad S(X) \in S_{\text{test}}$$
   This protocol tests whether stylistic, linguistic, and rhetorical markers of credibility transfer across independent newsrooms once direct publisher identity overlap is removed.

3. **Task C -- Independent Factual Verification (Out of Scope for AFND):**
   Determine whether a specific factual claim $c$ extracted from $X$ is supported, refuted, or unverified given external verifiable evidence $E$:
   $$\hat{Y}_{\text{truth}} = g_\phi(c, E) \approx P(Y_{\text{truth}} \mid c, E)$$
   *Invariant:* AFND is strictly an article-level corpus with publisher-derived weak supervision. No configuration of an AFND-only classifier solves Task C.

### 1.2 Canonical Label Mapping Invariant
All partitions (`train`, `val`, `test`) across every split regime enforce a single partition-invariant mapping defined in `src/data/dataset.py`:
$$\text{LABEL\_TO\_ID} = \{\text{"credible"}: 0, \; \text{"not credible"}: 1, \; \text{"undecided"}: 2\}$$
Absent classes in any partition never shift the integer indices of remaining classes.

---

## 2. Dataset Auditing and Partition Protocols

### 2.1 Duplicate Cluster Integrity and Cross-Publisher Containment
Articles syndicated via regional news agencies (e.g., Reuters Arabic, AFP Arabic, MENA, Petra) can appear across multiple publishers with minor stylistic modifications or identical text.
- **Audit Pipeline (`src/data/duplicates.py`):**
  1. Exact duplicate identification via SHA-256 over normalized title and body text.
  2. Near-duplicate candidate discovery using MinHash / LSH banding over $k=5$ word shingles (with single-shingle fallback for short texts under 5 words, 128 permutation hashes) followed by exact pairwise Jaccard verification ($J \ge 0.80$). Because LSH banding with `max_bucket` pruning is an approximate candidate filter prior to exact Jaccard verification, skipped bucket counts (`skipped_lsh_buckets`), short-document counts (`short_docs_under_k_tokens`), sampling status (`is_sampled`), and corpus-bound cache manifests (`near_dup_clusters.parquet.manifest.json`) are explicitly recorded.
  3. Connected components generation via Disjoint-Set Union (DSU) unifying all exact and near-duplicate links into atomic article units (`_unit_keys`).
  4. **Cross-Publisher Source Components (`_source_connected_components`):** When any duplicate unit spans multiple publishers, those publishers are linked into an indivisible source component so `source_disjoint_split` and `source_temporal_split` never assign two publishers sharing a syndicated duplicate cluster to different partitions.
- **Partition Invariant (`validate_split_invariants`):**
  Every connected duplicate cluster forms an indivisible atomic unit across all four split families:
  $$\forall u \in \mathcal{U}, \quad \left|\{ \text{split}(i) \mid i \in I_u \}\right| = 1$$

### 2.2 Deterministic Temporal Snapshot Cutoff and Chronological Containment
- **Snapshot Cutoff (`as_of_timestamp`):** Temporal filtering uses an explicit, persisted cutoff timestamp (`DEFAULT_AS_OF_TIMESTAMP = "2026-01-01T00:00:00Z"`, configurable in `configs/global.yaml` and recorded in `split_manifest.json`) rather than the machine's live wall-clock time.
- **Chronology-Preserving Duplicate Policy (`boundary_policy`):** Duplicate clusters are constructed prior to chronological partitioning. If a duplicate cluster spans across a chronological split cutoff ($T_1$ or $T_2$), `temporal_split` and `source_temporal_split` never move an earlier article into a later partition or a later article into an earlier partition; under `boundary_policy="exclude"` (default), boundary-straddling clusters are excluded and logged in the attrition report (or rejected with a `ValueError` under `boundary_policy="reject"`).

### 2.3 Split Benchmark Taxonomy

| Split Benchmark | Identifier | Target Partition Ratios | Isolation Mechanism | Primary Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Random Stratified** | `SPLIT_RANDOM` (`rand`) | 64% Train / 16% Val / 20% Test | Duplicate-safe atomic unit deficit matching | In-distribution baseline (Task A) without duplicate leakage. |
| **Publisher-Disjoint** | `SPLIT_SOURCE_DISJOINT` (`src`) | ~64% Train / ~16% Val / ~20% Test | Zero source overlap ($S_{\text{train}} \cap S_{\text{val}} \cap S_{\text{test}} = \emptyset$) over duplicate-linked source components with $\le 3\%$ class deviation | Measures cross-publisher generalization (Task B); removes direct publisher overlap. |
| **Temporal** | `SPLIT_TEMPORAL` (`tmp`) | 70% Train / 10% Val / 20% Test | Strict chronological cutoff on verified dated subset ($\max(t_{\text{train}}) \le \min(t_{\text{val}}) \le \max(t_{\text{val}}) \le \min(t_{\text{test}})$) with boundary-crossing duplicate exclusion | Tests longitudinal stability under temporal distribution shift. |
| **Source + Temporal** | `SPLIT_SOURCE_TEMPORAL` (`st`) | ~65% Train / ~15% Val / ~20% Test | Unseen duplicate-disjoint test publishers ($S_{\text{test}} \cap (S_{\text{train}} \cup S_{\text{val}}) = \emptyset$) strictly dated in the future window ($t_{\text{test}} \ge t_{\text{val\_start}} > \max(t_{\text{train}})$) | Joint source and temporal distribution shift stress test. |

---

## 3. Cryptographic Split Fingerprinting

To prevent unrecorded partition drift, `fingerprint_partitions()` in `src/data/splits.py` tags all three partitions (`split="train"`, `split="val"`, `split="test"`) and computes a full **64-character (256-bit) SHA-256 fingerprint**:
$$F_{\text{split}} = \text{SHA256}\left(\text{Digest}\left(\text{sort}\left(\{(a_i, \text{split}_i)\}_{i=1}^N\right)\right) \,\|\, \text{Digest}(\text{Content}) \,\|\, \text{Digest}(\text{Config}) \,\|\, \text{Digest}(\text{Marginals})\right)$$
Any alteration in article content, sample membership, split assignment across `train`, `val`, or `test`, or configuration parameters strictly alters the 64-character fingerprint stored in `split_manifest.json`.

---

## 4. Controlled Feature Interventions (`src/evaluation/interventions.py`)

To measure model sensitivity to surface features versus assertion phrasing, models are evaluated across six deterministic interventions configured in [`configs/interventions.yaml`](../configs/interventions.yaml):

1. **Publisher Marker Removal (`publisher_stripping`):** Regex and gazetteer stripping of explicit newsroom names, datelines, journalist bylines, and agency watermarks.
2. **Boilerplate Stripping (`boilerplate_stripping`):** Removal of recurring social media prompts and footer disclaimers.
3. **Named Entity Masking (`named_entity_masking`):** Masking person, organization, and location mentions with `[MASK]` tokens.
4. **Arabic Orthographic Normalization (`orthographic_normalization`):** Standardizing Alef, Ya/Alef Maqsura, and Ta Marbuta variations and stripping diacritics (tashkeel).
5. **Polarity Intervention (`polarity_inversion`):** Perturbing assertion verbs and evaluative terms using the tracked lexicon [`data/lexicons/arabic_sentiment_lexicon.tsv`](../data/lexicons/arabic_sentiment_lexicon.tsv) (`invert` or `mask`).
6. **Structural Segment Ablation (`structural_ablations`):** Evaluating `headline_only`, `lead_paragraph_only` (first 100 words), `body_without_lead`, and `full_text`.

*Methodological Note:* Feature interventions measure model sensitivity to specific surface perturbations; they do not by themselves establish the complete causal effect of latent publisher identity.

---

## 5. Diagnostic Probing Protocol (`src/evaluation/probes.py`)

Two diagnostic linear probes are implemented and configured in [`configs/probes.yaml`](../configs/probes.yaml):
1. **In-Distribution Publisher Identifiability Probe (`text_to_publisher_linear`):** Multinomial Logistic Regression trained to predict the dataset's `source` column ($S \in \{1, \dots, 134\}$) from frozen representations.
   *Experimental Contract:* This probe is trained and evaluated strictly on held-out articles from **known publishers observed in the probe training set** (e.g., `random_split` train vs. test). Passing 100% unseen publishers from `source_disjoint` is rejected with a `ValueError`, because a closed-set classifier trained on known publisher IDs cannot classify unseen publisher classes. High probe accuracy on seen publishers demonstrates that publisher-identifying information is encoded in the representation; whether the credibility classifier relies on that information is tested via the controlled comparison between Task A (`random_split`) and Task B (`source_disjoint_split`).
2. **Temporal Period Probe (`text_to_time_linear`):** Ridge regression and multinomial logistic regression predicting `publication_quarter` derived from `published_date`.

---

## 6. Evaluation Metrics and Statistical Framework

### 6.1 Primary Classification and Publisher-Level Metrics
- **Global Macro-F1 (Primary Metric):** Unweighted mean of per-class $F_1$ across the three canonical classes (`credible=0`, `not credible=1`, `undecided=2`).
- **Secondary Metrics:** Weighted-F1, Balanced Accuracy, Accuracy, Matthews Correlation Coefficient (MCC), and per-class Precision/Recall/F1 (`src/evaluation/metrics.py`).
- **Publisher-Level Accuracy / Single-Class Recall (`src/evaluation/bootstrap.py`):** Because each AFND publisher carries a single inherited credibility label, computing three-class Macro-F1 independently within a single publisher can be degenerate when predictions include classes absent from that publisher. `per_group_metrics()` and `group_macro_average()` therefore report per-publisher accuracy (which equals single-class recall for single-label publishers) and its unweighted mean across publishers (`group_accuracy_mean`) alongside `group_macro_mean`.

### 6.2 Calibration and Selective Prediction (`src/evaluation/calibration.py`)
- **Temperature Scaling:** Fitted strictly on validation logits via L-BFGS negative log-likelihood minimization (`fit_temperature`).
- **Expected Calibration Error (ECE) & Maximum Calibration Error (MCE):** Evaluated over 15 equal-width confidence bins.
- **Brier Score:** Multi-class mean squared probability error.
- **Selective Risk-Coverage Curves (`risk_coverage_curve`):** Computes classification error rate (`risks`), retained fraction (`coverages`), and Area Under the Risk-Coverage Curve (`aurc`) across confidence abstention thresholds $\tau \in [0, 1]$.

### 6.3 Statistical Significance Protocol (`src/evaluation/statistical.py`)
1. **Five-Seed Protocol:** Finalist neural models are specified across five random seeds `[13, 42, 71, 101, 202]`, summarized via `multi_seed_summary()`.
2. **Cluster-Aware Grouped Bootstrap (`B = 10,000`):** Default resampling uses $B = 10,000$ iterations (`n_boot=10000`), resampling entire publisher groups (`groups=test_df["source"]`) for cross-source evaluations.
3. **Paired Model Comparison (`paired_model_comparison`):**
   - Supports `"macro_f1"`, `"weighted_f1"`, `"accuracy"`, `"balanced_accuracy"`, `"mcc"`, or a custom callable.
   - Returns the two-sided 95% bootstrap confidence interval $[\text{ci\_low}, \text{ci\_high}]$.
   - Returns the finite-sample two-sided bootstrap pseudo-$p$-value:
     $$p = \min\left(1, \; 2 \cdot \min\left(\frac{1 + \sum_{b=1}^B \mathbb{I}(\Delta^{*b} \le 0)}{B + 1}, \; \frac{1 + \sum_{b=1}^B \mathbb{I}(\Delta^{*b} \ge 0)}{B + 1}\right)\right)$$
   - Reports two distinct, explicitly named effect-size estimators:
     1. `bootstrap_standardized_diff`: $\Delta_{\text{point}} / \sigma_{\text{bootstrap}}$ (the ratio of the point difference to the bootstrap standard error).
     2. `paired_cohens_dz`: $\bar{d}_u / s_{d_u}$, the conventional paired Cohen's $d_z$ computed across paired publisher-group accuracy differences (when `groups` is provided) or paired article correctness differences.
4. **Multiple-Testing Correction:** Bonferroni family-wise error control (`bonferroni_correction`).
