# NewsLies Benchmark Protocol: Arabic News Credibility under Controlled Distribution Shift

## 1. Problem Formulation and Task Scope

Misinformation benchmarks frequently confound source recognition with factual claim verification. NewsLies establishes a rigorous empirical benchmark specifically designed to isolate and quantify shortcut learning in Arabic news credibility classification under weak, source-derived supervision.

### 1.1 Formal Task Definitions

1. **Task A — Source-Induced Credibility Classification (In-Distribution):**
   Predict the credibility label $Y_s \in \{\text{credible}, \text{not credible}, \text{undecided}\}$ inherited from the parent publisher $S$, given the full article text $X$:
   $$\hat{Y} = f_\theta(X) \approx P(Y_s \mid X)$$
   Evaluated on conventional duplicate-safe random stratified partitions where articles from publisher $S$ appear in both training and test sets. High performance reflects both content-based credibility signals and publisher-specific stylistic or entity shortcuts.

2. **Task B — Cross-Source Credibility Generalization (Out-of-Distribution):**
   Predict the publisher-derived credibility label $Y_s$ for articles originating from unseen publishers $S_{\text{test}} \cap S_{\text{train}} = \emptyset$:
   $$\hat{Y} = f_\theta(X) \quad \text{where} \quad S(X) \in S_{\text{test}}$$
   This protocol tests whether stylistic, linguistic, and rhetorical markers of credibility transfer across independent newsrooms, isolating publisher identity memorization.

3. **Task C — Independent Factual Verification (Out of Scope for AFND):**
   Determine whether a specific factual claim $c$ extracted from $X$ is supported, refuted, or unverified given external verifiable evidence $E$:
   $$\hat{Y}_{\text{truth}} = g_\phi(c, E) \approx P(Y_{\text{truth}} \mid c, E)$$
   *Invariant:* AFND is strictly an article-level corpus with publisher-derived weak supervision. No configuration of an AFND-only classifier solves Task C. Conflating Task A or B with Task C is a severe methodological defect.

---

## 2. Dataset Auditing and Partition Protocols

### 2.1 Duplicate Cluster Integrity Invariant
Articles syndicated via regional news agencies (e.g., Reuters Arabic, AFP Arabic, MENA, Petra) frequently appear across multiple publishers with minor stylistic modifications or identical text.
- **Audit Pipeline:**
  1. Exact duplicate identification via SHA-256 over normalized title and body text.
  2. Near-duplicate candidate retrieval using MinHash with Locality Sensitive Hashing (LSH) over 5-gram token shingles (128 permutation hashes).
  3. Exact pairwise Jaccard verification with threshold $J \ge 0.80$.
  4. Connected components generation via Disjoint-Set Union (DSU).
- **Partition Invariant:**
  Every connected duplicate cluster forms an indivisible atomic unit:
  $$\forall u \in \mathcal{U}, \quad \left|\{ \text{split}(i) \mid i \in I_u \}\right| = 1$$
  Duplicate clusters with conflicting weak labels (e.g., Article published by a credible source and syndicated by a non-credible source) are preserved and assigned atomically via multi-class deficit matching.

### 2.2 Split Benchmark Taxonomy

| Split Benchmark | Identifier | Target Partition Ratios | Isolation Mechanism | Primary Purpose |
|---|---|---|---|---|
| **Random Stratified** | `SPLIT_RANDOM` | 64% Train / 16% Val / 20% Test | Duplicate-safe atomic unit deficit matching | In-distribution baseline; reproduces historical benchmark conditions without duplicate leakage. |
| **Publisher-Disjoint** | `SPLIT_SOURCE_DISJOINT` | ~64% Train / ~16% Val / ~20% Test | Strict zero-source overlap: $S_{\text{train}} \cap S_{\text{test}} = \emptyset$ with $\le 3\%$ class-proportion deviation | Measures cross-publisher generalization; eliminates publisher memorization shortcuts. |
| **Temporal** | `SPLIT_TEMPORAL` | 70% Train / 10% Val / 20% Test | Strict chronological cutoff on verified dated subset: $t_{\text{train}} \le t_{\text{val}} \le t_{\text{test}}$ | Tests longitudinal stability and robustness to evolving news cycles. |
| **Source + Temporal** | `SPLIT_SOURCE_TEMPORAL` | ~65% Train / ~15% Val / ~20% Test | Unseen publishers ($S_{\text{test}} \cap S_{\text{train}} = \emptyset$) strictly dated at or after the validation window ($t \ge t_{\text{val\_start}}$) | Hardest benchmark; tests joint source and temporal distribution shift. |

---

## 3. Cryptographic Split Fingerprinting

To prevent unrecorded partition drift and guarantee exact reproducibility, every split partition is verified via a 32-character canonical SHA-256 fingerprint:
$$F_{\text{split}} = \text{SHA256}\left(\text{Digest}\left(\text{sort}\left(\{(a_i, \text{split}_i)\}_{i=1}^N\right)\right) \,\|\, \text{Digest}(\text{Config}) \,\|\, \text{Digest}(\text{Marginals})\right)$$
Any alteration in sample membership, split assignment, or split parameters strictly alters the fingerprint.

---

## 4. Controlled Feature Interventions

To distinguish causal semantic reliance from surface artifact correlation, models are evaluated across two categories of controlled feature transformations:

### 4.1 Semantics-Preserving Interventions (Invariance Tests)
The factual meaning of the article is held constant while non-semantic features are manipulated:
1. **Publisher Marker Removal (`INT_STRIP_PUBLISHER`):**
   Regex and gazetteer-based stripping of explicit newsroom names, datelines, journalist bylines, and agency watermarks (e.g., "وكالة الأنباء", "متابعات", "خاص").
2. **Boilerplate & Editorial Template Stripping (`INT_STRIP_BOILERPLATE`):**
   Removal of recurring social media links, editorial sign-offs, and footer disclaimers.
3. **Named Entity Masking (`INT_MASK_ENTITIES`):**
   Replacing named entities (Person, Organization, Location) with generic category placeholders (`[PERSON]`, `[ORG]`, `[LOC]`) using CAMeL Tools NER to evaluate reliance on specific topical actors.
4. **Arabic Orthographic & Dialect Normalization (`INT_NORM_ORTHO`):**
   Standardizing Alef, Ya/Alef Maqsura, and Ta Marbuta variations, and stripping diacritics (tashkeel).

### 4.2 Semantics-Changing Interventions (Sensitivity Tests)
Targeted counterfactual perturbations designed to alter factual statements:
1. **Polarity Inversion (`INT_FLIP_POLARITY`):**
   Negating primary predicate verbs (e.g., adding or removing "لم", "لن", "لا", "ما").
2. **Entity Swapping (`INT_SWAP_ENTITIES`):**
   Swapping subject and object entities within the headline.
*Evaluation Invariant:* A robust model must exhibit prediction stability under semantics-preserving interventions and high sensitivity (prediction flip) under semantics-changing interventions.

---

## 5. Diagnostic Probing Protocol

To empirically determine the availability of shortcut signals in raw text, diagnostic auxiliary probes are trained:
1. **Text-to-Publisher Probe:** Multinomial Logistic Regression and Linear SVM over character and word n-grams trained to predict publisher identity $S \in \{1, \dots, 134\}$ directly from article text.
2. **Text-to-Period Probe:** Classification of publication quarter/year from text features alone.
*Interpretation Rule:* High publisher predictability (>95%) confirms the availability of strong publisher-identifying representations in the corpus. Model reliance is confirmed when feature attribution (Integrated Gradients) aligns with publisher markers.

---

## 6. Evaluation Metrics and Statistical Framework

### 6.1 Primary Classification Metrics
- **Macro-F1 (Primary Metric):** Unweighted harmonic mean of precision and recall across all $K$ classes:
  $$\text{Macro-F1} = \frac{1}{K} \sum_{k=1}^K \frac{2 \cdot P_k \cdot R_k}{P_k + R_k}$$
- **Per-Class F1, Precision, and Recall:** Explicitly reported for `credible`, `not credible`, and `undecided`.
- **Matthews Correlation Coefficient (MCC):** Evaluates multi-class correlation robust to class imbalance.
- **Publisher-Level Macro-F1:** Unweighted mean of Macro-F1 scores computed independently across individual test publishers:
  $$\text{Macro-F1}_{\text{pub}} = \frac{1}{|S_{\text{test}}|} \sum_{s \in S_{\text{test}}} \text{Macro-F1}_s$$

### 6.2 Calibration and Selective Prediction
- **Temperature Scaling:** Fitted strictly on validation logits via negative log-likelihood minimization using L-BFGS:
  $$T^* = \arg\min_T -\sum_{i \in \text{val}} \log \sigma\left(\frac{z_i}{T}\right)_{y_i}$$
  *Evaluation Invariant:* Never fit temperature on test logits.
- **Expected Calibration Error (ECE):** Evaluated over 15 equal-width confidence bins:
  $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$
- **Brier Score:** Mean squared error between predicted class probabilities and one-hot ground-truth vectors.
- **Selective Risk-Coverage Curves ($RC$-Curves):** Measuring classification error rate as a function of coverage when the model abstains on predictions below confidence threshold $\tau$.

### 6.3 Statistical Significance Protocol
1. **Five-Seed Protocol:** All neural models are trained and evaluated across five fixed random seeds: `[13, 42, 71, 101, 202]`. Mean and sample standard deviation ($s = \sqrt{\frac{1}{n-1}\sum (x_i - \bar{x})^2}$) are reported.
2. **Cluster-Aware Grouped Bootstrap:** For source-disjoint and source-temporal benchmarks, bootstrap resampling ($B = 1,000$ iterations) is performed **by publisher group**, not by individual article.
3. **Paired Model Comparison ($\Delta \text{Macro-F1}$):**
   $$\Delta = \text{Macro-F1}_A - \text{Macro-F1}_B$$
   Reported with a two-sided 95% bootstrap confidence interval and standardized effect size (Cohen's $d$). Overlapping zero indicates no convincing evidence of superiority.
4. **Multiple-Testing Correction:** Bonferroni adjustment ($\alpha' = \alpha / m$) applied across model comparison grids.
