# Beyond Publisher Leakage: A Controlled Investigation of Shortcut Learning and Generalization in Arabic News Credibility Classification

**A Formal Research Proposal**

---

## 1. Proposed Title
**Beyond Publisher Leakage: A Controlled Investigation of Shortcut Learning and Generalization in Arabic News Credibility Classification**

---

## 2. Abstract
Automated detection of Arabic news misinformation has relied heavily on benchmark corpora constructed via publisher-level ratings, such as the Arabic Fake News Dataset (AFND). In such corpora, all articles published by an outlet inherit a single weak credibility label derived from external platform reviews. While state-of-the-art transformer models achieve competitive performance exceeding 87% Macro-F1 on conventional random stratified splits, historical evaluations indicate severe performance degradation when models are evaluated on publishers unseen during training. However, previous comparisons were confounded by disparate training budgets, varying sequence lengths, flawed split allocators, and unconstrained duplicate leakage. This research program proposes the first controlled, causal, and leakage-audited investigation of shortcut learning and out-of-distribution generalization in Arabic news credibility classification. We formalize three distinct prediction objectives—in-distribution source-induced credibility (Task A), cross-source credibility generalization (Task B), and external factual verification (Task C)—demonstrating why publisher-derived supervision bounds achievable factuality. We introduce an indivisible duplicate clustering protocol based on Disjoint-Set Union (DSU) connected components, cryptographic split fingerprinting, and a four-regime distribution shift matrix (Random, Publisher-Disjoint, Temporal, and Source+Temporal). Using five-seed evaluations, cluster-aware grouped bootstrap confidence intervals, and controlled feature interventions (publisher marker stripping, named entity masking, and counterfactual polarity inversions), we test whether deep neural architectures retain demonstrable advantages over classical linear baselines once spurious shortcuts are neutralized.

---

## 3. Introduction
Online misinformation poses critical risks to public discourse, democratic processes, and public health. In the Arab world, the rapid expansion of digital media consumption has intensified the need for automated credibility evaluation. Over the past five years, natural language processing (NLP) research in Arabic has transitioned from bag-of-words classifiers to pretrained masked language models such as AraBERT and CAMeLBERT.

Despite rapid architectural adoption, benchmark evaluation methodologies have remained largely uncritical of data provenance. The predominant public corpus for Arabic news credibility—the Arabic Fake News Dataset (AFND; Khalil et al., 2022)—assigns labels at the **publisher level**, evaluated by the Misbar fact-checking agency, rather than independently verifying the factual accuracy of individual claims. When such corpora are partitioned using conventional random sampling, articles from the same news outlets populate both the training and test sets. Under this regime, deep neural networks are incentivized to learn publisher-specific editorial styles, vocabulary preferences, named entity footprints, and formatting templates rather than assessing the plausibility or veracity of reported events.

This proposal establishes a rigorous, budget-controlled scientific framework to interrogate what Arabic news credibility models actually learn, quantifying the delta between publisher memorization and robust generalization under distribution shifts.

---

## 4. Research Motivation
In high-stakes applications, a model that relies on spurious shortcuts fails catastrophically under real-world deployment. In news credibility, three major failure modes arise from shortcut learning:
1. **The Syndication Artifact:** An identical wire story (e.g., from Reuters Arabic or AFP) published by both a "credible" outlet and a "non-credible" outlet receives conflicting labels in weakly supervised corpora. Random splitting allows verbatim text to cross partitions, rewarding models for memorizing duplicate strings.
2. **The Out-of-Distribution Collapse:** A model trained on a fixed set of newsrooms fails when deployed on newly established independent media, niche blogs, or regional outlets not seen during training.
3. **The False Factuality Fallacy:** High accuracy on publisher-derived benchmarks is frequently conflated with factual claim verification, misleading end-users into trusting predictions as truth assessments.

Establishing the exact mechanisms of shortcut learning in Arabic news is therefore essential to prevent brittle model deployment and redirect the scientific community toward genuine evidence-grounded verification.

---

## 5. Problem Statement
Given a corpus of Arabic news articles where labels represent publisher-level credibility ratings, current benchmark protocols reward models for identifying publisher identity rather than semantic credibility. Furthermore, the existing literature lacks a controlled comparison that isolates publisher leakage from other confounding variables (training epochs, sequence lengths, learning rate schedules, and duplicate leakage). Consequently, it remains unknown whether deep transformers outperform simple linear baselines on unseen publishers once shortcut channels are controlled.

---

## 6. Research Objectives
1. **Audit and Repair Benchmark Infrastructure:** Eliminate duplicate cluster leakage across partitions using connected components and establish deterministic cryptographic split fingerprinting.
2. **Execute Budget-Controlled Architectural Benchmarking:** Measure the performance of classical linear models, recurrent networks, and Arabic transformers under identical computational budgets across four split regimes (Random, Publisher-Disjoint, Temporal, Source+Temporal).
3. **Quantify Shortcut Channels via Feature Interventions:** Apply controlled, semantics-preserving transformations (publisher marker stripping, named entity masking) and semantics-changing counterfactuals to measure model sensitivity to superficial vs. factual signals.
4. **Evaluate Calibration and Selective Abstention:** Measure model calibration (ECE, Brier score) under distribution shift and construct risk-coverage curves to determine whether models can safely abstain rather than generate uncalibrated guesses.
5. **Analyze Attribution Reliability:** Use Integrated Gradients to inspect whether internal token attributions align with publisher-identifying tokens or semantic text.

---

## 7. Research Questions (RQs)
- **RQ1 (Publisher Dependence):** To what extent can standard text representations predict publisher identity, and does classifier accuracy correlate with publisher predictability?
- **RQ2 (Residual Shortcuts):** When publisher overlap is strictly eliminated ($S_{\text{train}} \cap S_{\text{test}} = \emptyset$), what other dataset artifacts (temporal, topical, entity-level) remain predictive of weak labels?
- **RQ3 (Semantic Robustness):** How stable are model predictions under transformations that preserve semantic meaning (e.g., stripping datelines or normalizing dialect markers) versus perturbations that invert factual meaning?
- **RQ4 (Distribution Shift):** How do model rankings and absolute performance change across random, publisher-disjoint, temporal, and source+temporal distribution shifts?
- **RQ5 (Model Complexity):** Does increased model complexity (deep transformers vs. n-gram TF-IDF baselines) provide statistically robust improvements once publisher and duplicate shortcuts are eliminated?
- **RQ6 (Explanation Reliability):** Do gradient-based token attributions reflect semantically meaningful claims or publisher-specific stylistic artifacts?

---

## 8. Research Hypotheses
- **H1:** Text-to-source linear probes achieve >95% accuracy on AFND, demonstrating that publisher-identifying features are ubiquitously embedded in raw article text.
- **H2:** The observed performance gap between random and source-disjoint splits is substantially attributable to publisher shortcut learning, but residual topical and duplicate shortcuts account for measurable variance.
- **H3:** Pretrained transformers exhibit significant prediction instability under semantics-preserving publisher-name removal, confirming reliance on surface tokens.
- **H4:** The performance advantage of transformers over linear n-gram baselines diminishes under source-disjoint and source-temporal evaluations.
- **H5:** Post-hoc calibration (temperature scaling) fitted on in-distribution validation data fails to calibrate prediction probabilities under source and temporal distribution shifts.
- **H6:** Feature attributions (Integrated Gradients) for high-confidence predictions concentrate disproportionately on publisher-identifying tokens, datelines, and named entities rather than assertion verbs or factual claims.

---

## 9. Mathematical Formulation
Let an article instance be represented as $X \in \mathcal{X}$, originating from publisher $S \in \mathcal{S} = \{1, \dots, 134\}$, published at timestamp $t \in \mathcal{T}$, and covering topic $T \in \mathcal{T}_p$.

In weakly supervised credibility corpora, the article inherits a weak label $Y_s \in \mathcal{Y} = \{\text{credible}, \text{not credible}, \text{undecided}\}$ assigned at the publisher level:
$$Y_s = g(S)$$

A classifier parameterized by $\theta$ models the posterior distribution:
$$\hat{Y} = \arg\max_{k \in \mathcal{Y}} P_\theta(Y_s = k \mid X)$$

### 9.1 Decomposition of Information
The mutual information $I(X; Y_s)$ between article text and weak label decomposes as:
$$I(X; Y_s) = I(X; S; Y_s) + I(X; Y_s \mid S)$$
where $I(X; S; Y_s)$ represents the information flow mediated entirely by publisher identity (the shortcut path), and $I(X; Y_s \mid S)$ represents content-based stylistic and semantic signals independent of publisher identity.

Under a random split where $P_{\text{train}}(S) = P_{\text{test}}(S)$, the model can minimize empirical risk solely by exploiting $I(X; S; Y_s)$. Under a source-disjoint split where $\text{supp}(P_{\text{train}}(S)) \cap \text{supp}(P_{\text{test}}(S)) = \emptyset$, $I(X; S; Y_s)$ is unavailable, forcing the model to rely strictly on $I(X; Y_s \mid S)$.

### 9.2 The Causal Graph
We model data generation via the Directed Acyclic Graph (DAG):
$$S \longrightarrow Y_s, \quad S \longrightarrow X, \quad T \longrightarrow X, \quad X \longrightarrow \hat{Y}$$
Here, publisher identity $S$ acts as a confounder inducing a spurious correlation between text features in $X$ and the weak label $Y_s$.

---

## 10. Background and Terminology
- **Task A (Source-Induced Credibility):** Predicting $Y_s$ when training and testing draw from identical publisher distributions.
- **Task B (Cross-Source Credibility Generalization):** Predicting $Y_s$ for unseen publishers ($S_{\text{test}} \cap S_{\text{train}} = \emptyset$).
- **Task C (Independent Factual Verification):** Deciding whether an isolated claim $c$ is objectively true against external evidence $E$, independent of publisher reputation.
- **Connected Duplicate Component:** A maximal subgraph of articles connected by exact duplicate hashes or pairwise near-duplicate Jaccard similarity $J \ge 0.80$.

---

## 11. Related Work
*Full analytical synthesis provided in `research/literature/RELATED_WORK.md`.*
Key foundational pillars:
1. **Shortcut Learning in NLP:** Geirhos et al. (2020), Niven & Kao (2019), Gururangan et al. (2018).
2. **Leakage Auditing in Misinformation:** Alkhazaleh et al. (2026), Dell’Oglio et al. (2026).
3. **Arabic Misinformation Benchmarks:** Khalil et al. (AFND, 2022), Gupta & Srikumar (X-Fact, 2021), Khalil (ARAFA, 2024/2025).
4. **Uncertainty and Hallucination:** Kalai et al. (Nature 2026), Angelopoulos & Bates (Conformal Prediction, 2023).

---

## 12. Literature Comparison Matrix

| Study | Focus | Language | Split Design | Audit of Leakage? | Controlled Budget? | Abstention / Calibration? |
|---|---|---|---|:---:|:---:|:---:|
| Khalil et al. (2022) | AFND Dataset Release | Arabic | Random Split | No | No | No |
| Dell’Oglio et al. (2026) | Cross-domain Comparison | English | Cross-domain | Partial | Yes | No |
| Alkhazaleh et al. (2026) | Leakage Auditing | English | Leakage-audited | Yes | Yes | No |
| **NewsLies Paper 1 (Ours)** | **Controlled Shortcut Audit & Generalization** | **Arabic** | **Random, Source, Temporal, Source+Temporal** | **Yes (DSU + Fingerprints)** | **Yes (5 seeds, matched)** | **Yes (ECE, Brier, RC-curves)** |

---

## 13. Research Gap
While English NLP has systematically audited publisher artifacts and data contamination, Arabic misinformation research has continued to rely on uncontrolled random splits of weakly supervised corpora. No existing study provides a mathematically proven, budget-controlled investigation of shortcut learning and multi-axis distribution shift in Arabic news credibility.

---

## 14. Novelty Claims
1. **First Leakage-Audited Arabic Credibility Benchmark:** Formulation and implementation of DSU-based duplicate cluster containment, proving that syndication overlap does not contaminate evaluation.
2. **Cryptographic Split Reproducibility:** Introduction of canonical 32-character SHA-256 partition fingerprints.
3. **Multi-Axis Distribution Shift Evaluation:** Concurrent benchmarking across Random, Publisher-Disjoint, Temporal, and Source+Temporal regimes under strictly matched training budgets.
4. **Causal Feature Interventions in Arabic News:** Quantitative isolation of publisher marker removal, entity masking, and counterfactual polarity inversion.
5. **Selective Prediction under Distribution Shift:** Risk-coverage analysis evaluating whether models can safely abstain rather than output ungrounded guesses.

---

## 15. AFND Dataset Methodology
- **Total Articles:** 606,912 public articles.
- **Publishers:** 134 news websites across 19 Arab countries.
- **Labels:** 3 classes (`credible`, `not credible`, `undecided`) evaluated by Misbar.
- **Date Audit:** 45.4% missing/unparseable; 54.6% parseable ISO-8601 timestamps spanning 2021 onward. Temporal benchmarks operate exclusively on the verified dated subset.

---

## 16. Data Audit Methodology
1. Inspection of JSON object keys: `"title"`, `"text"`, `"published date"`.
2. Text normalization: stripping HTML markup, normalizing whitespace.
3. Class balance and source distribution profiling.

---

## 17. Leakage and Shortcut Definitions
- **Publisher Leakage:** Shared publisher identity between training and evaluation partitions allowing models to predict labels via editorial style.
- **Duplicate Leakage:** Verbatim or near-identical text appearing across splits due to syndication.
- **Temporal Leakage:** Evaluating historical models on past events while training on future events.

---

## 18. Duplicate Detection Methodology
1. **Exact Duplicates:** SHA-256 over normalized title concatenated with body text.
2. **Near Duplicates:** MinHash LSH candidate generation (128 permutation uint64 hashes over 5-gram token shingles) followed by exact pairwise Jaccard verification ($J \ge 0.80$).
3. **Connected Components:** Disjoint-Set Union (DSU) unifying all pairwise exact and near-duplicate edges into atomic clusters.

---

## 19. Split Generation Methodology
- **`SPLIT_RANDOM`:** 64% train / 16% val / 20% test allocated via multi-label atomic unit deficit matching.
- **`SPLIT_SOURCE_DISJOINT`:** Constrained randomized allocation of whole publishers with $\le 3\%$ deviation from global class proportions.
- **`SPLIT_TEMPORAL`:** 70% train / 10% val / 20% test chronologically ordered on dated articles.
- **`SPLIT_SOURCE_TEMPORAL`:** Whole publishers assigned to test; training ordered chronologically; test restricted to $t \ge t_{\text{val\_start}}$.

---

## 20. Baseline Models
1. **E0 — Majority Classifier:** Assigns the most frequent class in the training split.
2. **E1a — TF-IDF Word N-grams + Logistic Regression:** Word n-grams $(1, 3)$ with L2 regularization.
3. **E1b — TF-IDF Char N-grams + Linear SVM:** Character n-grams $(3, 5)$ with linear kernel.
4. **E2 — LSTM Baseline:** Bidirectional LSTM with frozen and trainable word embeddings.
5. **E3 — BiGRU + Cross-Attention:** Bidirectional GRU with learned attention pooling.
6. **E4 — AraBERTv0.2-base (`aubmindlab/bert-base-arabertv02`):** 12-layer transformer, hidden dimension 768.
7. **E5 — CAMeLBERT-MSA (`CAMeL-Lab/bert-base-arabic-camelbert-msa`):** Pretrained on Modern Standard Arabic corpora.
8. **E6 — Multilingual Reference (XLM-RoBERTa-base):** Cross-lingual evaluation baseline.

---

## 21. Experimental Design
Every comparison holds fixed:
- Optimizer: AdamW ($\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$)
- Learning Rate Schedule: Linear warmup over 10% steps followed by cosine decay
- Sequence Length: Matched at 512 tokens
- Batch Size: 32 (with gradient accumulation if required)
- Stopping Criterion: Early stopping on validation Macro-F1 with patience of 3 epochs
- Random Seeds: `[13, 42, 71, 101, 202]`

---

## 22. Feature Intervention Methodology
- **`INT_STRIP_PUBLISHER`:** Regex removal of datelines, news agency names, and journalist bylines.
- **`INT_MASK_ENTITIES`:** Named entity masking with category tokens using CAMeL Tools NER.
- **`INT_FLIP_POLARITY`:** Rule-based Arabic negation perturbation on headline assertion verbs.

---

## 23. Evaluation Metrics
- **Primary:** Macro-F1 across 3 classes.
- **Secondary:** Per-class F1, Accuracy, Balanced Accuracy, Matthews Correlation Coefficient (MCC).
- **Group Metric:** Publisher-Level Macro-F1.
- **Uncertainty:** Expected Calibration Error (ECE, 15 bins), Brier Score, Selective Risk-Coverage ($RC$).

---

## 24. Statistical Analysis
- **Resampling:** Grouped bootstrap resampled by publisher ($B=1,000$ iterations).
- **Effect Size:** Cohen's $d = \frac{\bar{\Delta}}{\sigma_\Delta}$.
- **Significance:** Two-sided 95% bootstrap confidence intervals.
- **Correction:** Bonferroni adjustment across model comparison grid.

---

## 25. Explainability Analysis
- Integrated Gradients computed with respect to input token embeddings.
- Baseline: Embedding of `[PAD]` tokens.
- Analysis: Proportion of top-10% attribution mass falling on publisher markers vs. factual claim tokens.

---

## 26. Ablation Studies
1. **Context Length Ablation:** $\{128, 256, 512\}$ tokens on flat transformer.
2. **Loss Function Ablation:** Cross-Entropy vs. Label Smoothing ($\epsilon=0.1$) vs. Focal Loss ($\gamma=2.0$).
3. **Artifact Ablation:** Measuring $\Delta \text{Macro-F1}$ before and after publisher marker removal.

---

## 27. Expected Results
- Severe performance contraction on `SPLIT_SOURCE_DISJOINT` compared to `SPLIT_RANDOM` (preliminary historical difference: ~0.50 Macro-F1; expected controlled difference: 0.25–0.40 Macro-F1).
- Linear baselines (TF-IDF + SVM) achieve competitive Macro-F1 with transformers on source-disjoint splits.
- Feature stripping narrows the random-to-disjoint generalization gap.

---

## 28. Potential Negative Findings
If deep transformers maintain superior performance over classical baselines on source-disjoint splits even after publisher marker stripping, this will refute Hypothesis H4, proving that pretrained contextual representations capture genuine domain-invariant journalistic credibility features. Either outcome represents a high-value scientific contribution.

---

## 29. Threats to Validity
- **Internal Validity:** Imperfect entity masking may leave subtle dialectal markers intact.
- **External Validity:** Findings on AFND may not generalize identically to dialectal social media platforms (Twitter/X).
- **Construct Validity:** Misbar's publisher ratings reflect institutional assessments, which may possess inherent regional or geopolitical biases.

---

## 30. Ethical Considerations
The system strictly functions as an analytical research benchmark. All public demonstrations must display calibrated confidence intervals, uncertainty warnings, and an explicit disclaimer stating that publisher credibility scores do not verify individual factual truth.

---

## 31. Reproducibility Plan
1. Open-source codebase on GitHub with MIT license.
2. Complete test suite with 100% passing unit and regression tests.
3. Declarative YAML experiment configuration files for every run.
4. Deterministic split fingerprints registered in `experiments/registry.json`.

---

## 32. Compute Requirements
- **Local Dev:** CPU / single GPU for data processing, split generation, and baseline smoke tests.
- **Training Runs:** Kaggle GPU environment (T4 x2 or P100) or local CUDA GPU: ~60–80 GPU hours total for the full 5-seed, 4-split grid.

---

## 33. Timeline and Milestones
- **Month 1:** Benchmark infrastructure repair, duplicate clustering, split generation, cryptographic fingerprinting.
- **Month 2:** Execution of controlled baseline grid (E0–E5) across Random and Source-Disjoint splits.
- **Month 3:** Execution of Temporal and Source+Temporal benchmarks; calibration and selective prediction analysis.
- **Month 4:** Controlled feature interventions, Integrated Gradients attribution audit, paper drafting and submission.

---

## 34. Risk Register

| Risk | Likelihood | Impact | Mitigation Strategy |
|---|:---:|:---:|---|
| Insufficient GPU compute on Kaggle | Low | High | Use gradient accumulation and compact sequence lengths (256/512) with early stopping. |
| Extreme class imbalance in disjoint splits | Medium | Medium | Constrained search algorithm rejects allocations exceeding 3% class deviation. |
| Incomplete date records in temporal splits | High | Low | Explicitly audit and filter dated subset; report true retention percentage. |

---

## 35. Expected Scientific Contributions
1. Methodological foundation correcting publisher leakage in Arabic credibility benchmarks.
2. Definitive empirical verdict on transformer vs. classical model superiority under controlled distribution shift.
3. Formalization and diagnostic tools for selective prediction and abstention in Arabic news classification.

---

## 36. Limitations
1. AFND does not contain claim-level evidence annotations; cannot evaluate Task C directly.
2. Publisher ratings from Misbar are treated as ground truth for source credibility, inheriting any platform subjectivity.

---

## 37. References (IEEE Format)
```bibtex
[1] A. Khalil, M. Jarrah, M. Aldwairi, and M. Jaradat, "AFND: Arabic fake news dataset for the detection and classification of articles credibility," Data in Brief, vol. 42, p. 108141, 2022.
[2] P. Dell’Oglio, A. Bondielli, F. Marcelloni, and L. C. Passaro, "An Experimental Comparison of the Most Popular Approaches to Fake News Detection," arXiv preprint arXiv:2603.25501, 2026.
[3] M. Alkhazaleh, M. Baklizi, M. Alzghoul, and L. Al Sardy, "A leakage-audited comparison of neural architectures for fake news detection: a cross-dataset evaluation," Bulletin of Electrical Engineering and Informatics, vol. 15, no. 1, pp. 412–424, 2026.
[4] R. Geirhos et al., "Shortcut learning in deep neural networks," Nature Machine Intelligence, vol. 2, no. 11, pp. 665–673, 2020.
[5] T. Niven and H.-Y. Kao, "Probing Neural Network Comprehension of Natural Language Arguments," in Proceedings of ACL 2019, pp. 4658–4664.
[6] S. Gururangan et al., "Annotation Artifacts in Natural Language Inference Data," in Proceedings of NAACL-HLT 2018, pp. 107–112.
[7] W. Antoun, F. Baly, and H. Hajj, "AraBERT: Transformer-based Model for Arabic Language Understanding," in Proceedings of the 4th Workshop on Open-Source Arabic Corpora and Processing Tools, 2020, pp. 9–15.
[8] G. Inoue, B. Alhafni, N. Baimukanov, H. Bouamor, and N. Habash, "The Interplay for Polyglot and Monoglot Language Models in Arabic," in Proceedings of EMNLP 2021, pp. 6033–6045.
[9] A. T. Kalai, O. Nachum, S. S. Vempala, and E. Zhang, "Evaluating large language models for accuracy incentivizes hallucinations," Nature, 2026.
[10] A. N. Angelopoulos and S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv preprint arXiv:2107.07511, 2021, updated 2023.
```
