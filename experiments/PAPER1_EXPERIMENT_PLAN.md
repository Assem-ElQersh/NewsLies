# Controlled Experiment Plan for Paper 1: Benchmark Protocol and Shortcut Learning in Arabic News Credibility

The mechanistic justification for this step is: Establishing a strictly controlled, multi-seed experimental protocol across four evaluation regimes and five feature interventions to isolate publisher-identity shortcut learning from bona fide textual credibility reasoning, resolving the confounders present in historical evaluations.

---

## 1. Executive Protocol Overview

Paper 1 investigates the degree to which deep neural classifiers trained on weakly supervised Arabic news datasets rely on publisher-specific stylistic and lexical signatures rather than domain-generalizable credibility signals.

### Formal Task Definitions
- **Task A (Source-Induced Credibility Classification):** Predict the publisher-derived credibility tier $y \in \{\text{credible}, \text{not credible}, \text{undecided}\}$ for an article $x$ where training and testing sets share the same publisher distribution:
  $$P_{\text{train}}(S) = P_{\text{test}}(S)$$
- **Task B (Cross-Source Credibility Generalization):** Predict publisher-derived credibility tier $y$ for an article $x$ where test publishers are strictly disjoint from training publishers:
  $$\text{Supp}(S_{\text{train}}) \cap \text{Supp}(S_{\text{test}}) = \emptyset$$
- **Task C (Independent Factual Verification):** Verify whether an atomic factual claim $c$ extracted from $x$ is supported or refuted by external ground-truth evidence:
  $$y^* = f(c, \mathcal{E})$$
  *AFND does not evaluate Task C because labels are assigned at the publisher level rather than through claim-level factual verification.*

---

## 2. Formal Hypotheses

- **Hypothesis 1 (Publisher Leakage Hypothesis):**
  Models evaluated under Random Stratified splits exploit publisher-specific lexical and stylistic markers to predict weak labels. When evaluated under Source-Disjoint splits with controlled training budgets and identical sequence lengths, Macro-F1 drops by $\Delta \ge 0.25$, and linear probes can predict publisher identity from frozen representations with top-1 accuracy $> 0.85$.
- **Hypothesis 2 (Temporal Drift Hypothesis):**
  Models trained on historical articles experience significant performance degradation when evaluated on strictly future articles ($\Delta_{\text{temporal}} \ge 0.10$), driven by vocabulary shift, evolving news events, and changing editorial stances.
- **Hypothesis 3 (Context Length Confounding Hypothesis):**
  The historical performance gap between Random Stratified (0.878) and Source-Disjoint (0.370) splits was substantially confounded by sequence truncation (512 vs 128 tokens) and sample budget (365k vs 50k articles). When controlled to identical budgets, the true generalization gap narrows.
- **Hypothesis 4 (Named Entity and Metadata Shortcut Hypothesis):**
  Masking named entities and removing publisher self-mentions degrades in-distribution performance (Task A) significantly more than out-of-distribution performance (Task B), proving that in-distribution accuracy relies heavily on specific entity co-occurrences.
- **Hypothesis 5 (Calibration and Overconfidence Hypothesis):**
  Models evaluated out-of-distribution (Source-Disjoint and Temporal) exhibit severe miscalibration, with Expected Calibration Error (ECE) increasing by at least $2\times$ over in-distribution splits, requiring post-hoc temperature scaling.

---

## 3. Split Regimes and Evaluation Partitions

Each model is evaluated across four strictly constructed partitions generated with cryptographic split fingerprinting:

1. **Random Stratified Partition (In-Distribution Baseline):**
   - Ratios: 64% Train, 16% Validation, 20% Test.
   - Stratification: Preserves class balance across all splits.
   - Constraint: Exact duplicates and near-duplicate clusters (DSU connected components) must land entirely within a single partition.
2. **Source-Disjoint Partition (Task B Generalization):**
   - Partitioning: Publisher-level disjoint assignment using candidate generation and class-ratio divergence tolerance ($\le 0.03$).
   - Constraint: $\text{Publishers}(\text{Train}) \cap \text{Publishers}(\text{Val}) = \emptyset$, $\text{Publishers}(\text{Train}) \cap \text{Publishers}(\text{Test}) = \emptyset$, $\text{Publishers}(\text{Val}) \cap \text{Publishers}(\text{Test}) = \emptyset$.
   - Indivisible duplicate clusters assigned atomically to avoid cross-split cluster leakage.
3. **Temporal Partition (Chronological Drift):**
   - Partitioning: Articles ordered chronologically by validated publication timestamp.
   - Ratios: 70% Train (earliest), 10% Validation (middle), 20% Test (strictly future).
   - Pre-condition: Missing, unparseable, and future dates filtered with exact attrition reporting.
4. **Source-Temporal Partition (Dual Orthogonal Stress Test):**
   - Partitioning: Split by publisher *and* by publication window. Test partition consists exclusively of unseen publishers observed strictly in the future period.

---

## 4. Model Architectures and Benchmark Baselines

| Baseline ID | Architecture Class | Checkpoint / Implementation | Parameter Count | Context Lengths Evaluated |
| :--- | :--- | :--- | :--- | :--- |
| **E0** | Majority Baseline | Constant mode predictor | 0 | N/A |
| **E1** | Classical N-gram | TF-IDF (word 1-3 grams, char 3-5 grams) + Logistic Regression / Linear SVM | $\sim 500\text{k}$ features | Full text |
| **E2** | Recurrent Neural | BiGRU / LSTM with Word2Vec / FastText Arabic embeddings | $\sim 15\text{M}$ | 128, 256, 512 |
| **E3** | Domain Transformer | AraBERTv0.2-base (`aubmindlab/bert-base-arabertv02`) | $110\text{M}$ | 128, 256, 512 |
| **E4** | Dialectal Transformer | MARBERT (`UBC-NLP/MARBERT`) | $163\text{M}$ | 128, 256, 512 |
| **E5** | Multi-Genre Transformer | CAMeLBERT-MSA (`CAMeL-Lab/bert-base-arabic-camelbert-msa`) | $110\text{M}$ | 128, 256, 512 |
| **E6** | Multilingual Reference | XLM-RoBERTa-base (`xlm-roberta-base`) | $278\text{M}$ | 128, 256, 512 |
| **E7** | Hierarchical Architecture | Chunked Transformer Encoders (Frozen) + Attention Pooling Head | $115\text{M}$ | $4 \times 256 = 1024$ |

---

## 5. Controlled Training Protocol and Budget Equalization

To ensure that performance variations are attributable strictly to generalization dynamics rather than compute or context discrepancies:

- **Context Length Standardization:**
  Each transformer architecture is evaluated at three discrete context lengths:
  - 128 tokens
  - 256 tokens
  - 512 tokens
- **Training Budget Equalization:**
  - Standard training regime: 3 epochs with AdamW optimizer, initial learning rate $2.0 \times 10^{-5}$, linear warmup for 6% of total steps, cosine decay to zero.
  - Subsample budget control: Fixed training subset of 50,000 articles and full-data regime to measure sample efficiency curves.
  - Batch size: 16 (or effective batch size 32 via gradient accumulation steps = 2).
  - Mixed precision: PyTorch native AMP (`torch.cuda.amp.autocast`).
  - Early stopping: Patience = 3 epochs monitored on validation Macro-F1.
- **Random Seeds for Empirical Replication:**
  All experiments must be executed across 5 fixed seeds:
  $$\mathcal{S} = [13, 42, 71, 101, 202]$$
  Report mean and 95% bootstrap confidence interval across seeds.

---

## 6. Diagnostic Probing Suite

To empirically verify the mechanism of shortcut learning, two diagnostic probes are implemented:

### Probe 1: Text-to-Publisher Diagnostic Linear Probe
- **Objective:** Quantify how much publisher identity is encoded in the representations learned by the credibility classifier.
- **Methodology:**
  1. Freeze the encoder backbone from credibility model $M$ (trained on Task A or Task B).
  2. Extract representations $h(x) = \text{Encoder}(x)[\text{CLS}]$.
  3. Train a multinomial logistic regression probe:
     $$\hat{s} = \text{Softmax}(W_s h(x) + b_s), \quad s \in \{1, \dots, 134\}$$
  4. Measure Top-1 Accuracy, Top-5 Accuracy, and Publisher Macro-F1 on held-out text from known publishers.
- **Decision Rule:**
  If the probe achieves Top-1 accuracy $> 0.80$ while credibility classification on Task B collapses, the model relies on publisher identity as a proxy for credibility.

### Probe 2: Text-to-Time Period Diagnostic Probe
- **Objective:** Quantify temporal artifact retention in document representations.
- **Methodology:**
  Train a linear classifier to predict the publication quarter/year from frozen representations $h(x)$.
  $$\hat{\tau} = \text{Softmax}(W_\tau h(x) + b_\tau)$$

---

## 7. Feature Interventions and Ablation Suite

To establish causal dependence on surface markers, models are tested against four systematic interventions applied to the test set:

1. **Publisher Metadata and Self-Mention Stripping:**
   - Regex and gazetteer-based removal of publisher names, author bylines, and agency attributions (e.g., "رويترز", "أ ف ب", "اليوم السابع").
2. **Named Entity Masking (NER Blindfold):**
   - Masking person, organization, and geopolitical entity mentions using CAMeL Tools / Stanza Arabic NER models with `[MASK]` tokens.
3. **Lexical Polarity and Stylistic Inversion:**
   - Removal or neutral replacement of emotionally loaded subjective adjectives and sensationalist framing words identified via Arabic sentiment lexicons.
4. **Headline vs. Full Text vs. Lead Paragraph Ablation:**
   - Compare performance when input is restricted to:
     - Headline only ($x_{\text{head}}$)
     - First 100 words / lead paragraph ($x_{\text{lead}}$)
     - Full article body ($x_{\text{body}}$)

---

## 8. Statistical Testing and Significance Protocol

All experimental evaluations must adhere to the following statistical invariants:

- **Cluster-Aware Group Bootstrap:**
  - Number of bootstrap iterations: $B = 10,000$.
  - Resampling unit: For Task B, resample at the publisher group level to model inter-publisher variance; for Task A, resample at the indivisible duplicate-cluster level.
  - Confidence interval: 95% empirical percentile interval $[\hat{\theta}_{0.025}^*, \hat{\theta}_{0.975}^*]$.
- **Paired Hypothesis Testing:**
  - Test for significant differences between architectures $M_1$ and $M_2$ via paired bootstrap difference:
    $$\Delta^* = \text{Macro-F1}(M_1)^* - \text{Macro-F1}(M_2)^*$$
  - Compute two-tailed pseudo $p$-value:
    $$p = 2 \cdot \min\left(\frac{1}{B}\sum_{b=1}^B \mathbb{I}(\Delta^{*b} > 0), \frac{1}{B}\sum_{b=1}^B \mathbb{I}(\Delta^{*b} \le 0)\right)$$
- **Effect Size and Multiple Testing Correction:**
  - Standardized effect size: Cohen's $d = \frac{\bar{\Delta}}{\sigma_{\Delta}}$.
  - Multiple comparisons: Apply Bonferroni correction $\alpha_{\text{adjusted}} = \frac{0.05}{K}$, where $K$ is the number of pairwise model comparisons.

---

## 9. Calibration and Uncertainty Assessment

Model probability calibration must be tracked and reported alongside classification metrics:

- **Expected Calibration Error (ECE):**
  $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$
  Computed with $M = 15$ equally spaced confidence bins.
- **Maximum Calibration Error (MCE):**
  $$\text{MCE} = \max_{m \in \{1,\dots,M\}} |\text{acc}(B_m) - \text{conf}(B_m)|$$
- **Brier Score:**
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K (p_{ik} - y_{ik})^2$$
- **Post-Hoc Recalibration:**
  Fit a single scalar parameter $T > 0$ on the validation partition via negative log-likelihood minimization (Temperature Scaling), and report post-recalibration ECE on the test partition.

---

## 10. Execution Matrix and Target Result Tables

### Table 1: Primary Generalization Matrix (Macro-F1 with 95% Bootstrap CI)
| Model | Context Length | Random Stratified (Task A) | Source-Disjoint (Task B) | Temporal Split | Source-Temporal Split |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Majority Baseline | N/A | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| TF-IDF + Logistic Reg | Full | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| BiGRU | 128 | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| AraBERTv0.2-base | 128 | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| AraBERTv0.2-base | 256 | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| AraBERTv0.2-base | 512 | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| MARBERT | 256 | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| CAMeLBERT-MSA | 256 | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |
| XLM-RoBERTa-base | 256 | Mean [CI] | Mean [CI] | Mean [CI] | Mean [CI] |

### Table 2: Feature Intervention Ablations on AraBERT (Macro-F1 Drop $\Delta$)
| Evaluation Regime | Unmodified Input | Stripped Metadata | Masked Entities (NER) | Polarity Inverted | Headline Only |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Random Stratified | Baseline | $\Delta_{\text{strip}}$ | $\Delta_{\text{NER}}$ | $\Delta_{\text{pol}}$ | $\Delta_{\text{head}}$ |
| Source-Disjoint | Baseline | $\Delta_{\text{strip}}$ | $\Delta_{\text{NER}}$ | $\Delta_{\text{pol}}$ | $\Delta_{\text{head}}$ |

### Table 3: Diagnostic Probing Accuracy on Frozen Backbones
| Backbone Model | Training Split | Publisher Probe Top-1 Acc | Publisher Probe Top-5 Acc | Temporal Probe Acc |
| :--- | :--- | :--- | :--- | :--- |
| AraBERT (Untrained) | None | Baseline | Baseline | Baseline |
| AraBERT (Task A Trained) | Random | Top-1 | Top-5 | Acc |
| AraBERT (Task B Trained) | Source-Disjoint | Top-1 | Top-5 | Acc |
