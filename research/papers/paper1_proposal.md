# Beyond Publisher Leakage: A Controlled Investigation of Shortcut Learning and Generalization in Arabic News Credibility Classification

**A Formal Research Proposal**

---

## 1. Proposed Title
**Beyond Publisher Leakage: A Controlled Investigation of Shortcut Learning and Generalization in Arabic News Credibility Classification**

---

## 2. Abstract
Automated detection of Arabic news misinformation has relied heavily on benchmark corpora constructed via publisher-level ratings, such as the Arabic Fake News Dataset (AFND). In such corpora, all articles published by an outlet inherit a single weak credibility label derived from external platform reviews. While pretrained transformer models achieve over 87% Macro-F1 on conventional random stratified splits, historical evaluations indicate sharp performance drops when models are evaluated on publishers unseen during training. However, earlier comparisons were confounded by disparate training budgets, varying sequence lengths, partition-dependent label indexing, and unconstrained duplicate leakage. This research program establishes a budget-controlled, leakage-audited investigation of shortcut learning and out-of-distribution generalization in Arabic news credibility classification. We formalize three distinct prediction objectives—in-distribution source-induced credibility (Task A), cross-source credibility generalization (Task B), and external factual verification (Task C)—clarifying why publisher-derived supervision cannot establish article-level factual truth. We implement a Disjoint-Set Union (DSU) duplicate containment protocol across both random and publisher-disjoint splits, chronology-preserving temporal partitioning with deterministic snapshot cutoffs, and full 64-character (256-bit) SHA-256 partition manifest fingerprints across four distribution-shift regimes (Random, Publisher-Disjoint, Temporal, and Source+Temporal). Using five-seed evaluations, 10,000-iteration cluster-aware grouped bootstrap confidence intervals, seen-publisher diagnostic probes, and surface feature interventions (publisher marker stripping, named entity masking, and lexicon-guided polarity perturbations), we test whether deep neural architectures retain statistically defensible advantages over classical linear baselines once publisher and duplicate shortcuts are controlled.

---

## 3. Introduction
Online misinformation poses substantial risks to public discourse and institutional trust. In Arabic natural language processing (NLP), automated news credibility research has progressed from bag-of-words classifiers to pretrained language models such as AraBERT, MARBERT, and CAMeLBERT.

Despite architectural progress, benchmark evaluation protocols often neglect data provenance. The primary public corpus for Arabic news credibility—the Arabic Fake News Dataset (AFND; Khalil et al., 2022)—assigns labels at the **publisher level**, evaluated by the Misbar fact-checking agency, rather than verifying the factual accuracy of individual claims. When such corpora are partitioned using standard random sampling, articles from the same news outlets populate both the training and test sets. Under this regime, classifiers can minimize empirical loss by recognizing publisher-specific editorial styles, vocabulary preferences, named entity distributions, and formatting boilerplate rather than assessing the plausibility of reported events.

This proposal specifies a budget-controlled experimental framework and verified software harness to measure what Arabic news credibility models learn under weak publisher supervision and how their performance and calibration behave under source and temporal distribution shifts.

---

## 4. Research Motivation
In news credibility classification under weak supervision, three methodological failure modes arise from shortcut learning:
1. **The Syndication Artifact:** Wire stories (e.g., from Reuters Arabic or AFP) republished across multiple outlets can appear in different partitions or carry conflicting weak labels if republished by outlets with different Misbar ratings. If duplicate clusters cross split boundaries, models are rewarded for memorizing duplicated text.
2. **The Out-of-Distribution Generalization Gap:** A classifier trained on a fixed set of newsrooms can fail when evaluated on unseen outlets whose editorial templates differ from the training sources.
3. **The Task Conflation Fallacy:** High accuracy on publisher-derived benchmarks (Task A or Task B) is frequently misinterpreted as factual claim verification (Task C).

---

## 5. Problem Statement
Given a corpus of Arabic news articles where labels represent publisher-level credibility ratings, standard random-split evaluations confound publisher recognition with content classification. Furthermore, prior historical runs in this repository compared an AraBERT random split (4 epochs, 512 tokens, ~365k training articles; 0.878 Macro-F1) against a source-disjoint split (2 epochs, 128 tokens, 50k training articles; 0.370 Macro-F1). Because training budget and context length varied simultaneously with the split regime, that 0.508 difference cannot be treated as a controlled causal estimate. A rigorous, budget-equalized evaluation on leak-free partitions is required.

---

## 6. Research Objectives
1. **Enforce Partition and Label Integrity:** Maintain one canonical label mapping (`LABEL_TO_ID = {"credible": 0, "not credible": 1, "undecided": 2}`), eliminate duplicate cluster leakage across all four split regimes via DSU connected components and duplicate-linked source components, preserve strict chronological ordering in temporal splits, and verify complete partition membership via 64-character SHA-256 manifest fingerprints.
2. **Execute Budget-Controlled Architectural Benchmarking:** Compare classical linear models, recurrent networks, and Arabic/multilingual transformers under matched training budgets and sequence lengths across Random, Publisher-Disjoint, Temporal, and Source+Temporal splits.
3. **Measure Surface Sensitivity via Feature Interventions:** Apply deterministic surface transformations (publisher marker stripping, boilerplate removal, named entity masking, orthographic normalization, polarity perturbations, and structural segment ablations) to quantify prediction sensitivity.
4. **Evaluate Calibration and Selective Abstention:** Measure Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Brier score, and selective risk-coverage curves (including AURC) under distribution shift.
5. **Analyze Diagnostic Attributions:** Use Integrated Gradients as a diagnostic tool to measure the share of token attribution mass falling on publisher markers, boilerplate, and government/official terms.

---

## 7. Research Questions (RQs)
- **RQ1 (Publisher Identifiability vs. Generalization):** How accurately can linear probes decode publisher identity (`source`) on held-out articles from known publishers, and how much does credibility Macro-F1 drop when moving from Random Stratified (`Task A`) to Source-Disjoint (`Task B`) splits under identical budgets?
- **RQ2 (Temporal and Joint Shift):** How much performance degradation occurs under strictly chronological (`Temporal`) and joint unseen-publisher future (`Source+Temporal`) evaluation?
- **RQ3 (Intervention Sensitivity):** How sensitive are model predictions and Macro-F1 scores to surface perturbations (stripping publisher markers, masking entities, perturbing assertion polarity)?
- **RQ4 (Model Complexity under Shift):** Do pretrained Arabic transformers maintain a statistically significant advantage over TF-IDF linear baselines once direct publisher overlap and duplicate leakage are removed?
- **RQ5 (Calibration and Selective Risk):** Does validation-fitted temperature scaling maintain calibration under source and temporal shift, and can confidence-based selective abstention reduce classification risk?
- **RQ6 (Diagnostic Attribution Profile):** What proportion of Integrated Gradients attribution mass falls on publisher-artifact tokens versus general content tokens?

---

## 8. Research Hypotheses
- **H1:** In-distribution text-to-source probes on held-out articles from known publishers achieve $>85\%$ top-1 accuracy, confirming that publisher-identifying cues are strongly encoded in document representations.
- **H2:** Under matched training budgets and sequence lengths, moving from `SPLIT_RANDOM` to `SPLIT_SOURCE_DISJOINT` produces a large, statistically significant Macro-F1 contraction ($\Delta \ge 0.25$), though smaller than the uncontrolled historical 0.508 gap.
- **H3:** Stripping publisher markers and masking named entities induces a larger Macro-F1 drop and prediction flip rate on `SPLIT_RANDOM` than on `SPLIT_SOURCE_DISJOINT`.
- **H4:** The performance margin between pretrained transformers and TF-IDF linear baselines narrows substantially on `SPLIT_SOURCE_DISJOINT` and `SPLIT_SOURCE_TEMPORAL`.
- **H5:** Out-of-distribution splits (`SPLIT_SOURCE_DISJOINT`, `SPLIT_TEMPORAL`, `SPLIT_SOURCE_TEMPORAL`) exhibit higher pre-calibration ECE and AURC than `SPLIT_RANDOM`.
- **H6:** Diagnostic Integrated Gradients attributions on `SPLIT_RANDOM`-trained models assign elevated attribution share to `publisher_artifact` and `boilerplate` token buckets.

---

## 9. Mathematical Formulation
Let an article instance be $X \in \mathcal{X}$, originating from publisher $S \in \mathcal{S} = \{1, \dots, 134\}$ and published at timestamp $t \in \mathcal{T}$.

In weakly supervised credibility corpora, the article inherits a publisher-level rating $Y_s \in \mathcal{Y} = \{\text{credible}, \text{not credible}, \text{undecided}\}$:
$$Y_s = g(S)$$

### 9.1 Information Decomposition
The mutual information $I(X; Y_s)$ between article text and weak label decomposes via the chain rule:
$$I(X; Y_s) = I(X; S; Y_s) + I(X; Y_s \mid S)$$
where $I(X; S; Y_s)$ is the information shared with publisher identity $S$, and $I(X; Y_s \mid S)$ is the residual predictive information independent of publisher identity. Under `SPLIT_RANDOM`, a classifier can exploit both terms; under `SPLIT_SOURCE_DISJOINT` ($S_{\text{train}} \cap S_{\text{test}} = \emptyset$), direct memorization of seen publishers $S_{\text{train}}$ cannot identify unseen test publishers $S_{\text{test}}$.

### 9.2 Scope of Methodological Controls
- **Group-Preserving Splits:** Enforcing publisher disjointness and DSU duplicate containment eliminates direct publisher overlap and verbatim/near-duplicate text sharing across partitions. It is a necessary methodological control, though correlated topical or regional priors across outlets can still remain.
- **Diagnostic Probing Boundary:** A high publisher probe score on held-out articles from *seen* publishers demonstrates that publisher identity is linearly decodable from the representation; it does not by itself prove causal reliance during credibility prediction, which requires comparing Task A against Task B and analyzing intervention sensitivity.
- **Intervention and Attribution Boundary:** Surface interventions (`src/evaluation/interventions.py`) measure sensitivity to specific lexical perturbations, and Integrated Gradients (`src/evaluation/explainability.py`) provides diagnostic token attributions rather than complete causal mediation proof.

---

## 10. Background and Terminology
- **Task A (Source-Induced Credibility):** Predicting $Y_s$ when training and testing share the same publisher set.
- **Task B (Cross-Source Credibility Generalization):** Predicting $Y_s$ for unseen publishers ($S_{\text{test}} \cap S_{\text{train}} = \emptyset$).
- **Task C (Independent Factual Verification):** Verifying an isolated factual claim $c$ against external evidence $E$, which is outside the scope of AFND.
- **Connected Duplicate Component:** A maximal subgraph of articles connected by exact duplicate hashes (`dup_group_id`) or verified near-duplicate Jaccard similarity $J \ge 0.80$ (`near_duplicate_cluster_id`).

---

## 11. Related Work
*Full synthesis is maintained in [`research/literature/RELATED_WORK.md`](../literature/RELATED_WORK.md).*
Key pillars:
1. **Shortcut Learning in NLP:** Geirhos et al. (2020), Niven & Kao (2019), Gururangan et al. (2018).
2. **Leakage Auditing in Misinformation:** Alkhazaleh et al. (2026), Dell'Oglio et al. (2026).
3. **Arabic Misinformation Benchmarks:** Khalil et al. (AFND, 2022), Gupta & Srikumar (X-Fact, 2021), Khalil (ARAFA, 2024/2025).
4. **Uncertainty and Selective Abstention:** Kalai et al. (Nature 2026), Angelopoulos & Bates (2023).

---

## 12. Literature Comparison Matrix

| Study | Focus | Language | Split Design | Duplicate & Source Audit? | Controlled Budget? | Calibration & Selective Risk? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Khalil et al. (2022) | AFND Dataset Release | Arabic | Random Split | No | No | No |
| Dell'Oglio et al. (2026) | Cross-domain Comparison | English | Cross-domain | Partial | Yes | No |
| Alkhazaleh et al. (2026) | Leakage Auditing | English | Leakage-audited | Yes | Yes | No |
| **NewsLies Paper 1** | **Controlled Shortcut Audit & Generalization** | **Arabic** | **Random, Source-Disjoint, Temporal, Source+Temporal** | **Yes (DSU + Source Components)** | **Yes (5 seeds, matched)** | **Yes (ECE, MCE, Brier, RC-curves)** |

---

## 13. Research Gap
While English misinformation benchmarks have undergone leakage audits examining publisher artifacts and duplicate contamination (Alkhazaleh et al., 2026; Dell'Oglio et al., 2026), evaluations on AFND have largely relied on random splits or uncontrolled comparisons. A strictly controlled, multi-axis evaluation of Arabic news credibility classification that enforces cross-publisher duplicate containment, chronology-preserving temporal splits, and cluster-aware statistical testing remains needed.

---

## 14. Methodological and Engineering Contributions
1. **Audited Four-Regime Arabic Credibility Benchmark:** Implementation of DSU connected-component duplicate containment across both random and publisher-disjoint splits (`_source_connected_components`), alongside chronology-preserving temporal and source-temporal splits with deterministic snapshot cutoffs (`as_of_timestamp`).
2. **Reproducible Partition & Cache Provenance:** Full 64-character (256-bit) SHA-256 partition manifest fingerprints encoding complete `(train, val, test)` membership, paired with corpus-bound near-duplicate cache manifests and automated invariant validation (`validate_split_invariants`).
3. **Budget-Controlled Multi-Axis Evaluation Protocol:** Matched-budget evaluation across Random, Publisher-Disjoint, Temporal, and Source+Temporal regimes across classical and transformer architectures.
4. **Diagnostic Probes and Surface Interventions:** Seen-publisher identifiability and temporal probes (`src/evaluation/probes.py`) paired with six deterministic surface intervention families (`src/evaluation/interventions.py`).
5. **Selective Prediction and Cluster-Aware Statistics:** Risk-coverage curves (`aurc`), validation-fitted temperature scaling, single-class per-publisher recall reporting (`group_accuracy_mean`), 10,000-iteration grouped bootstrap confidence intervals, two-sided pseudo-$p$-values, and paired effect sizes (`bootstrap_standardized_diff` and `paired_cohens_dz`).

---

## 15. AFND Dataset Methodology
- **Total Articles:** 606,912 raw articles.
- **Publishers:** 134 anonymized news sources (`source_1` to `source_134`).
- **Labels:** 3 classes (`credible: 0`, `not credible: 1`, `undecided: 2`) assigned at the publisher level via Misbar.
- **Date Coverage:** 45.4% missing/unparseable; 54.6% parseable ISO-8601 timestamps. Temporal splits filter against a persisted `as_of_timestamp = "2026-01-01T00:00:00Z"` cutoff and report exact attrition.

---

## 16. Data Ingestion and Validation Contract (`src/data/loader.py`)
1. Schema validation on `sources.json` and `scraped_articles.json` (`validate_sources_mapping`, `validate_articles_payload`).
2. Alphanumeric whitelist and realpath containment checks on every `source_id` (`validate_source_id`) to prevent path traversal.
3. Deterministic `article_id` assignment and canonical label mapping (`map_labels`).

---

## 17. Leakage and Shortcut Definitions
- **Publisher Overlap:** Shared publisher identity between training and evaluation partitions.
- **Duplicate Leakage:** Exact or near-duplicate articles ($J \ge 0.80$) crossing split boundaries, including syndicated stories published across multiple outlets.
- **Temporal Leakage:** Training on articles published after the evaluation window, or shifting earlier duplicate articles into future test partitions.

---

## 18. Duplicate Detection Methodology (`src/data/duplicates.py`)
1. **Exact Duplicates:** SHA-256 over normalized title and body text (`exact_duplicate_audit`).
2. **Near Duplicates:** Vectorized 128-permutation MinHash signatures and LSH banding over 5-word shingles (with single-shingle fallback for short documents under 5 words) followed by exact Jaccard verification ($J \ge 0.80$). Because LSH banding with `max_bucket` pruning is an approximate candidate discovery stage prior to exact verification, skipped bucket counts (`skipped_lsh_buckets`), short-document counts (`short_docs_under_k_tokens`), and sampling flags (`is_sampled`) are explicitly logged.
3. **Cache Integrity:** Persisted near-duplicate clusters are bound to `near_dup_clusters.parquet.manifest.json` and verified by `validate_near_dup_cache()`.

---

## 19. Split Generation Methodology (`src/data/splits.py`)
- **`SPLIT_RANDOM` (`rand`):** 64% train / 16% val / 20% test via multi-class deficit matching over atomic DSU duplicate units.
- **`SPLIT_SOURCE_DISJOINT` (`src`):** Constrained randomized allocation over duplicate-linked source components (`_source_connected_components`) minimizing article, source, and projected class-distribution deviation within `class_tolerance = 0.03`.
- **`SPLIT_TEMPORAL` (`tmp`):** 70% train / 10% val / 20% test ordered chronologically on valid dated articles ($\le \text{as\_of\_timestamp}$), excluding boundary-straddling duplicate clusters (`boundary_policy="exclude"`).
- **`SPLIT_SOURCE_TEMPORAL` (`st`):** Candidate search across `num_candidates = 300` duplicate-disjoint source-component allocations for unseen test sources, restricting test articles to $t \ge t_{\text{val\_start}} > \max(t_{\text{train}})$ and excluding boundary-crossing duplicate clusters.

---

## 20. Baseline and Model Architectures
1. **E0 -- Majority Classifier:** Predicts the training mode class.
2. **E1 -- TF-IDF (Word + Char N-grams) + LinearSVC / LogReg:** `configs/tfidf.yaml`.
3. **E2 -- LSTM Baseline:** `src/models/lstm.py`, `configs/lstm.yaml`.
4. **E3 -- BiGRU + Self-Attention:** `src/models/bigru_attention.py`, `configs/bigru.yaml` (and distilled student via `PairedDistillationDataset` in `src/models/distillation.py`).
5. **E4 -- AraBERTv0.2-base:** `aubmindlab/bert-base-arabertv02`, `configs/arabert_v02.yaml`.
6. **E5 -- MARBERT:** `UBC-NLP/MARBERT`, `configs/marbert.yaml`.
7. **E6 -- CAMeLBERT-MSA:** `CAMeL-Lab/bert-base-arabic-camelbert-msa`, `configs/camelbert_msa.yaml`.
8. **E7 -- XLM-RoBERTa-base:** `xlm-roberta-base`, `configs/xlm_roberta.yaml`.
9. **H1 -- Hierarchical Chunked Transformer:** `src/models/hierarchical.py`, `configs/hierarchical.yaml` (with `[CLS]`/`[SEP]` framing on every chunk and permanently `.eval()` frozen encoder).

---

## 21. Experimental Design
Every controlled comparison holds fixed:
- Optimizer: AdamW ($\text{lr} = 2.0 \times 10^{-5}$)
- Scheduler: Linear warmup over 6% of exact optimizer updates (`compute_total_optimizer_steps`) followed by cosine decay
- Context Length Grid: `{128, 256, 512}` tokens
- Batch Size: 16 (with exact-window normalized gradient accumulation)
- Early Stopping: Patience of 3 epochs on validation Macro-F1 with stale-checkpoint guard
- Random Seeds: `[13, 42, 71, 101, 202]`

---

## 22. Feature Intervention Methodology (`src/evaluation/interventions.py`)
- **`publisher_stripping`:** Regex removal of agency names, datelines, and editorial bylines.
- **`boilerplate_stripping`:** Removal of social media calls-to-action and footer boilerplate.
- **`named_entity_masking`:** Masking `PERS`, `ORG`, and `LOC` entities with `[MASK]`.
- **`orthographic_normalization`:** Alef, Ya, and Ta Marbuta normalization and tashkeel removal.
- **`polarity_inversion`:** Antonym inversion or neutral masking of assertion and sentiment terms using [`data/lexicons/arabic_sentiment_lexicon.tsv`](../../data/lexicons/arabic_sentiment_lexicon.tsv).
- **`structural_ablations`:** Evaluating `headline_only`, `lead_paragraph_only`, and `body_without_lead`.

---

## 23. Evaluation Metrics
- **Primary:** Global three-class Macro-F1.
- **Secondary:** Per-class F1, Weighted-F1, Accuracy, Balanced Accuracy, Matthews Correlation Coefficient (MCC).
- **Publisher-Level Metric:** Unweighted mean of per-publisher accuracy / single-class recall (`group_accuracy_mean` in `src/evaluation/bootstrap.py`) alongside `group_macro_mean`.
- **Uncertainty & Selective Prediction:** ECE (15 bins), MCE (15 bins), Brier Score, and Risk-Coverage Curve AURC (`src/evaluation/calibration.py`).

---

## 24. Statistical Analysis (`src/evaluation/statistical.py`, `src/evaluation/bootstrap.py`)
- **Resampling:** Cluster-aware grouped bootstrap resampled by publisher (`n_boot = 10,000` default iterations).
- **Significance:** Two-sided 95% bootstrap confidence intervals and finite-sample two-sided bootstrap pseudo-$p$-values (`p_value`).
- **Effect Size Estimators:**
  1. `bootstrap_standardized_diff`: $\Delta_{\text{point}} / \sigma_{\text{bootstrap}}$.
  2. `paired_cohens_dz`: $\bar{d}_u / s_{d_u}$ across paired publisher groups (or paired articles).
- **Multiple Comparisons:** Bonferroni family-wise error rate adjustment (`bonferroni_correction`).

---

## 25. Diagnostic Explainability Analysis (`src/evaluation/explainability.py`)
- Token-level Integrated Gradients attribution scores aggregated into coarse lexical buckets (`publisher_artifact`, `boilerplate`, `government_word`, `other`) via `attribution_bucket_summary()`.
- Treated strictly as a diagnostic attribution statistic rather than causal proof.

---

## 26. Ablation Studies
1. **Context Length Ablation:** `{128, 256, 512}` tokens on flat transformers prior to hierarchical modeling.
2. **Loss Function Ablation:** Cross-Entropy vs. Label Smoothing ($\epsilon=0.1$) vs. Focal Loss ($\gamma=2.0$).
3. **Surface Intervention Ablations:** Measuring $\Delta \text{Macro-F1}$ and prediction flip rate across all six intervention families.

---

## 27. Expected Results and Falsifiability
- **Expected Outcome:** Substantial Macro-F1 drop from `SPLIT_RANDOM` to `SPLIT_SOURCE_DISJOINT` under matched budgets, accompanied by high seen-publisher probe accuracy ($>85\%$) and elevated sensitivity to publisher stripping on `SPLIT_RANDOM`.
- **Falsification Condition (Section 28):** If pretrained transformers retain a large, statistically significant margin over TF-IDF baselines on `SPLIT_SOURCE_DISJOINT` and `SPLIT_SOURCE_TEMPORAL` with low sensitivity to publisher stripping, Hypothesis H4 is falsified, indicating that contextual representations capture cross-publisher credibility cues beyond surface newsroom markers.

---

## 28. Implementation and Execution Status

| Component | Proposed | Configured | Implemented | Unit/Integration Tested | Full-Corpus GPU Grid Executed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Canonical label mapping (`LABEL_TO_ID`) | Yes | Yes | Yes (`src/data/dataset.py`) | Yes (`tests/test_label_mapping.py`) | Ready |
| DSU duplicate-safe random & source-disjoint splits | Yes | Yes (`configs/global.yaml`) | Yes (`src/data/splits.py`) | Yes (`tests/test_splits_duplicates.py`) | Ready |
| Chronology-preserving temporal & source-temporal splits | Yes | Yes (`configs/global.yaml`) | Yes (`src/data/splits.py`) | Yes (`tests/test_temporal_splits.py`) | Ready |
| Full 64-char SHA-256 partition fingerprinting | Yes | Yes | Yes (`src/data/splits.py`, `src/pipelines.py`) | Yes (`tests/test_fingerprint.py`) | Ready |
| Corpus-bound near-duplicate cache validation | Yes | Yes | Yes (`src/data/duplicates.py`, `src/pipelines.py`) | Yes (`tests/test_integration_pipeline.py`) | Ready |
| Paired teacher/student BiGRU distillation | Yes | Yes (`configs/distillation.yaml`) | Yes (`src/data/dataset.py`, `src/models/distillation.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending GPU run |
| Hierarchical `[CLS]`/`[SEP]` chunk encoder | Yes | Yes (`configs/hierarchical.yaml`) | Yes (`src/models/hierarchical.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending GPU run |
| Feature interventions & Arabic polarity lexicon | Yes | Yes (`configs/interventions.yaml`, `data/lexicons/arabic_sentiment_lexicon.tsv`) | Yes (`src/evaluation/interventions.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Diagnostic publisher & temporal probes | Yes | Yes (`configs/probes.yaml`) | Yes (`src/evaluation/probes.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Selective prediction risk-coverage & AURC | Yes | Yes (`configs/global.yaml`) | Yes (`src/evaluation/calibration.py`) | Yes (`tests/test_statistical.py`) | Pending full AFND run |
| Cluster-aware 10k bootstrap, pseudo-$p$-value, $d_z$ | Yes | Yes (`configs/global.yaml`) | Yes (`src/evaluation/bootstrap.py`, `src/evaluation/statistical.py`) | Yes (`tests/test_statistical.py`) | Ready |
| ONNX deployment manifest & provenance pinning | Yes | Yes (`docs/deployment_manifest.json`) | Yes (`src/inference/pipeline.py`, `docs/js/app.js`) | Yes (`tests/test_integration_pipeline.py`) | Executed & Verified |

---

## 29. Threats to Validity and Limitations
- **Construct Validity:** AFND provides publisher-level weak supervision via Misbar ratings; no AFND classifier evaluates claim-level factual truth (Task C).
- **Approximate LSH Candidate Discovery:** Vectorized LSH banding with bucket pruning is an approximate candidate filter prior to exact Jaccard verification; skipped bucket counts and short-document counts are explicitly logged.
- **Residual Topical Confounding:** Publisher-disjoint splitting removes direct source overlap and cross-publisher duplicate clusters, but regional or topical correlations across outlets can persist.

---

## 30. Ethical Considerations
The system is an analytical benchmark investigating shortcut learning under weak supervision. The browser demonstration (`docs/`) validates `deployment_manifest.json` and displays a prominent disclaimer warning that predictions reflect publisher-style correlations rather than factual verification.

---

## 31. References (IEEE Format)
```bibtex
[1] A. Khalil, M. Jarrah, M. Aldwairi, and M. Jaradat, "AFND: Arabic fake news dataset for the detection and classification of articles credibility," Data in Brief, vol. 42, p. 108141, 2022.
[2] P. Dell'Oglio, A. Bondielli, F. Marcelloni, and L. C. Passaro, "An Experimental Comparison of the Most Popular Approaches to Fake News Detection," arXiv preprint arXiv:2603.25501, 2026.
[3] M. Alkhazaleh, M. Baklizi, M. Alzghoul, and L. Al Sardy, "A leakage-audited comparison of neural architectures for fake news detection: a cross-dataset evaluation," Bulletin of Electrical Engineering and Informatics, vol. 15, no. 1, pp. 412-424, 2026.
[4] R. Geirhos et al., "Shortcut learning in deep neural networks," Nature Machine Intelligence, vol. 2, no. 11, pp. 665-673, 2020.
[5] T. Niven and H.-Y. Kao, "Probing Neural Network Comprehension of Natural Language Arguments," in Proceedings of ACL 2019, pp. 4658-4664.
[6] S. Gururangan et al., "Annotation Artifacts in Natural Language Inference Data," in Proceedings of NAACL-HLT 2018, pp. 107-112.
[7] W. Antoun, F. Baly, and H. Hajj, "AraBERT: Transformer-based Model for Arabic Language Understanding," in Proceedings of the 4th Workshop on Open-Source Arabic Corpora and Processing Tools, 2020, pp. 9-15.
[8] G. Inoue, B. Alhafni, N. Baimukanov, H. Bouamor, and N. Habash, "The Interplay for Polyglot and Monoglot Language Models in Arabic," in Proceedings of EMNLP 2021, pp. 6033-6045.
[9] A. T. Kalai, O. Nachum, S. S. Vempala, and E. Zhang, "Evaluating large language models for accuracy incentivizes hallucinations," Nature, 2026.
[10] A. N. Angelopoulos and S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv preprint arXiv:2107.07511, 2021, updated 2023.
```
