# Related Work: Misinformation Detection, Shortcut Learning, and Evidence-Based Verification

## 1. Introduction and Scope

The proliferation of online misinformation has catalyzed substantial research across natural language processing, computer vision, and computational social science. However, the evaluation methodologies historically employed in automated "fake news" detection frequently fail to distinguish between genuine semantic reasoning and dataset-specific shortcut learning. This literature review synthesizes key advancements and failure modes across six research domains as of November 2026, establishing the theoretical foundations for the NewsLies research program.

---

## 2. Fake-News Detection, Generalization, and Shortcut Learning

### 2.1 The In-Domain vs. Out-of-Domain Dilemma
Early deep-learning and transformer benchmarks for fake news detection reported remarkable in-domain classification performance, frequently exceeding 90% accuracy on standard benchmarks. However, subsequent evaluations revealed that these models suffer catastrophic performance degradation when evaluated on unseen domains, topics, or publishers.

- **Dell’Oglio et al. (2026)** (*An Experimental Comparison of the Most Popular Approaches to Fake News Detection*, arXiv:2603.25501) conducted an empirical comparison of 12 representative detection methodologies—spanning classical machine learning, recurrent architectures, transformers, and cross-domain architectures—across 10 public benchmark datasets. Their findings demonstrated that while fine-tuned transformers achieve competitive results on in-domain test sets, their performance drops significantly under cross-domain evaluation. Cross-domain architectures provide marginal robustness improvements but require substantial target-domain data, whereas large language models (LLMs) in zero-shot configurations exhibit lower peak accuracy but greater stability across domain shifts.
- **Alkhazaleh et al. (2026)** (*A leakage-audited comparison of neural architectures for fake news detection: a cross-dataset evaluation*, Bulletin of Electrical Engineering and Informatics) audited widely used benchmark corpora (including WELFake, LIAR, and FakeNewsNet) and identified structural publisher artifacts (such as wire-service datelines and photographer credits) embedded in 32.8% of documents (31,701 of 96,626 articles). These artifacts alone predicted veracity labels with 99.7% precision via basic string matching. Crucially, once data leakage channels and duplicate clusters were mitigated and sources were partitioned strictly without overlap, the performance divergence among seven neural architectures collapsed to within random-seed variance. Simple linear baselines (TF-IDF + Logistic Regression) performed competitively with deep transformers once spurious features were eliminated.

### 2.2 Mechanism of Shortcut Learning
Shortcut learning occurs when deep neural models exploit decision rules that perform well on standard training and test distributions (which share identical biases) but fail on out-of-distribution test sets. In news credibility datasets labeled via publisher-level ratings, classifiers learn publisher style, lexical choices, recurring entity distributions, and typographical quirks instead of evaluating factual plausibility. When evaluated on random train-test splits where the same publishers appear on both sides of the partition, the model achieves high accuracy simply by acting as an implicit publisher recognizer.

---

## 3. Claim Verification and Evidence Retrieval

### 3.1 The Three-Stage Verification Paradigm
Claim verification differs fundamentally from source credibility classification. Rather than classifying an article based on stylistic features, automated fact-checking systems determine the truth value of an isolated claim against verifiable external evidence. The established architecture comprises:
1. **Claim Extraction and Decomposition:** Decomposing complex compound sentences into atomic, checkable factual claims.
2. **Evidence Retrieval:** Querying knowledge bases or web indices using dense, sparse, or hybrid retrieval to retrieve relevant candidate documents, followed by cross-encoder reranking.
3. **Veracity Assessment (Natural Language Inference):** Assessing whether the retrieved evidence supports, refutes, or is insufficient to determine the claim veracity.

### 3.2 Key Benchmarks and Empirical Insights
- **AVeriTeC (Schlichtkrull et al., NeurIPS 2023):** Introduced a benchmark of 4,568 real-world claims from 50 fact-checking organizations. AVeriTeC addresses temporal leakage by enforcing timestamp constraints on evidence documents and pairs each verdict with structured Question-Answering (QA) reasoning chains and textual justifications. The benchmark demonstrates that web-scale evidence retrieval is a major bottleneck in automated fact-checking.
- **Zerong et al. (EMNLP 2025)** (*A Systematic Survey of Claim Verification: Corpora, Systems, and Case Studies*): Analyzed 198 studies published between 2022 and 2025, mapping the architectural transition from static tabular/Wikipedia verification (such as FEVER) to open-web retrieval. The survey highlighted that evidence-bearing sentences (EBSs) are frequently sparse, and standard dense retrievers fail when claims require multi-hop reasoning or cross-lingual synthesis.
- **Dmonte et al. (2025/2026)** (*Claim Verification in the Age of Large Language Models: A Survey*): Examined the integration of Retrieval-Augmented Generation (RAG) and LLM prompting for claim verification, noting that while LLMs possess vast parametric knowledge, they remain susceptible to ungrounded hallucinations when external evidence is ambiguous, absent, or conflicting.
- **Usmanova et al. (2025/2026)** (*How Robust Are Automated Fact-Checking Systems? A Cross-Benchmark Evaluation*): Conducted a cross-benchmark evaluation showing that when models are supplied with gold (annotated) evidence, verification accuracy increases by 14 to 22 percentage points compared to retrieved evidence. Furthermore, when retrieved evidence contains noisy or irrelevant passages, model performance often falls below that of claim-only baselines.

---

## 4. Arabic Misinformation and Fact-Checking

### 4.1 Linguistic and Morphological Challenges
Arabic presents unique computational challenges for misinformation detection:
- **Diglossia and Dialectal Variation:** News articles are predominantly written in Modern Standard Arabic (MSA), but user-generated content, quoted sources, and social media commentary utilize regional dialects (e.g., Levantine, Egyptian, Gulf, Maghrebi) with distinct vocabularies, grammatical structures, and orthographic conventions.
- **Orthographic Inconsistency:** Variations in Alef forms ($[\text{\char"0627}, \text{\char"0623}, \text{\char"0625}, \text{\char"0622}]$), Ya and Alef Maqsura ($[\text{\char"064A}, \text{\char"0649}]$), and Ta Marbuta and Ha ($[\text{\char"0629}, \text{\char"0647}]$) require careful normalization.
- **Morphological Richness:** Highly inflected root-and-pattern morphology complicates standard tokenization and n-gram representations.

### 4.2 Systematic Survey of Arabic Misinformation Datasets

| Dataset | Size | Language / Dialect | Task Formulation | Annotation / Supervision | Evidence Provided? | License | Key Limitations |
|---|---|---|---|---|---|---|---|
| **AFND** (Khalil et al., 2022) | 606,912 articles | MSA | 3-class credibility (`credible`, `not credible`, `undecided`) | Weak supervision: articles inherit Misbar publisher rating | No (full article text only) | CC BY 4.0 | Publisher-level supervision; high publisher leakage on random splits; 45.4% missing/unparseable dates. |
| **X-Fact** (Gupta & Srikumar, ACL 2021) | 31,149 claims (multilingual; ~2,800 Arabic) | Multilingual (including Arabic) | Multi-class veracity (7 classes) | Professional fact-checkers | No (search engine URLs provided) | MIT | Multilingual distribution is heavily skewed toward English; Arabic subset is relatively small. |
| **ARAFA** (Khalil, 2024/2025) | 181,976 claim-evidence pairs | MSA | 3-class NLI (`Supported`, `Refuted`, `NEI`) | Synthetic LLM generation from Arabic Wikipedia + human audit | Yes (paired Wikipedia text) | Open Research / CC BY-NC 4.0 | Synthetic claim mutations may not reflect real-world social misinformation dynamics. |
| **ArabFactCheck** (2025) | 7,691 instances | MSA | Misinformation detection & explanation | Fact-checking verification texts | Yes (explanation texts) | Research Only | Medium corpus size; focused primarily on formal news claims. |
| **ArabFake** (2025) | 2,495 items | MSA & Dialectal | Multi-task: fake news detection, risk level, category | Expert-annotated | No | Restricted Research | Small sample size; multi-task annotations not widely standard across external benchmarks. |

---

## 5. Multimodal Misinformation

Misinformation campaigns increasingly pair authentic images with fabricated textual claims (out-of-context or "cheapfakes"), or leverage generative vision models to create synthetic media.

- **Yusupov & Ahn (2026)** (*A PRISMA based systematic review of deep learning for multimodal fake news detection using text and images*, DOI: 10.1007/s44163-026-02667-1): Analyzed 81 experimental studies (2020–2026), documenting the evolution from basic feature concatenation (e.g., CNN visual features + LSTM text features) to cross-attention transformer models and graph neural networks. They identified cross-modal inconsistency detection as the critical frontier, as isolated unimodal quality checks fail against out-of-context reuse of real imagery.
- **Hu & Lei (2026)** (*Beyond Words and Pictures: A Survey of Multimodal Fake News Detection*): Highlighted that cross-modal interaction modeling must account for fine-grained semantic alignment between named entities in text and visual depictions in imagery.
- **Yang et al. (EMNLP 2026)** (*Can Multimodal Large Language Models Generate and Detect Multimodal Social Media Fake News?*): Evaluated 16 open- and closed-source Multimodal LLMs using a multi-agent framework. Current state-of-the-art vision-language models struggle with real-world social media fake news, frequently failing to identify out-of-context image pairing and subtle image manipulation.

---

## 6. Uncertainty, Calibration, and Abstention

A reliable verification system must know what it does not know. Forcing a classifier to output a definitive label under insufficient or conflicting evidence incentivizes ungrounded predictions.

- **Kalai et al. (Nature 2026)** (*Evaluating large language models for accuracy incentivizes hallucinations*): Demonstrated that standard accuracy metrics incentivize models to guess on ambiguous inputs rather than express calibrated uncertainty or abstain. In next-token prediction and forced-choice evaluation, rare facts and out-of-distribution inputs lack sufficient representation, guaranteeing errors. Open-rubric scoring frameworks that penalize unwarranted guessing align model outputs with empirical veracity.
- **Selective Prediction and Conformal Risk Control:** In high-stakes misinformation detection, systems should operate along risk-coverage trade-off curves, abstaining when prediction confidence falls below an empirical threshold calibrated to guarantee a bounded error rate.

---

## 7. Comparative Analysis of Relevant Literature and Relation to NewsLies

| Study | Year | Problem Formulation | Dataset(s) | Architecture | Split Design | Primary Metrics | Key Finding | Limitation | Relationship to NewsLies Paper 1 |
|---|---|---|---|---|---|---|---|---|---|
| Dell’Oglio et al. | 2026 | Generalization in fake news detection | 10 English benchmarks | 12 ML/DL/Transformer models | In-domain, multi-domain, cross-domain | F1, Accuracy | Fine-tuned models fail under cross-domain shift; zero-shot LLMs are more stable. | English only; did not audit fine-grained publisher artifacts. | Motivates NewsLies cross-source and cross-temporal evaluation protocol in Arabic. |
| Alkhazaleh et al. | 2026 | Neural architecture comparison under leakage | WELFake, LIAR, FakeNewsNet | 7 neural models vs TF-IDF | Leakage-audited vs unmitigated | Accuracy, Macro-F1 | Publisher artifacts predict labels at 99.7%; model differences vanish after leakage removal. | Focused on English datasets; no temporal or selective prediction analysis. | Directly mirrors NewsLies hypothesis: model superiority in AFND may be an artifact of publisher leakage. |
| Schlichtkrull et al. | 2023 | Real-world claim verification | AVeriTeC (4,568 claims) | Dense/sparse retrieval + QA verifier | Temporal split | Veracity F1, Evidence Recall | Web retrieval is the primary bottleneck; temporal leakage distorts offline evaluation. | English-centric; relies on expensive QA annotation chains. | Serves as benchmark reference for NewsLies Paper 2 (evidence-grounded claim verification). |
| Usmanova et al. | 2025/2026 | Robustness of automated fact-checking | SciFact, ClimateCheck, open-web | Multi-task RAG / LLMs | Cross-benchmark | Micro/Macro F1 | Gold evidence improves accuracy by 14–22%; noisy retrieved evidence hurts performance. | Domain-specific corpora; limited Arabic evaluation. | Justifies separating Task B (generalization) from Task C (factual verification with external evidence). |
| Khalil et al. | 2022 | Arabic fake news dataset release | AFND (606,912 articles) | Classical ML / LSTM baselines | Random split | Accuracy, F1 | First large-scale Arabic news credibility corpus. | Weak publisher-level supervision; random split allows severe publisher leakage. | NewsLies subjects AFND to controlled causal and distribution-shift audits. |
| Kalai et al. | 2026 | Hallucination incentives in LLM evaluation | Synthetic & benchmark QA | Open- and closed-source LLMs | N/A | Accuracy vs Abstention Cost | Forced accuracy metrics actively reward ungrounded hallucination and guessing. | Focused on generative QA rather than text classification. | Informs NewsLies selective prediction, abstention analysis, and calibration protocols. |

---

## 8. Academic Bibliography (IEEE Format)

```bibtex
[1] A. Khalil, M. Jarrah, M. Aldwairi, and M. Jaradat, "AFND: Arabic fake news dataset for the detection and classification of articles credibility," Data in Brief, vol. 42, p. 108141, 2022, doi: 10.1016/j.dib.2022.108141.

[2] P. Dell’Oglio, A. Bondielli, F. Marcelloni, and L. C. Passaro, "An Experimental Comparison of the Most Popular Approaches to Fake News Detection," arXiv preprint arXiv:2603.25501, 2026.

[3] M. Alkhazaleh, M. Baklizi, M. Alzghoul, and L. Al Sardy, "A leakage-audited comparison of neural architectures for fake news detection: a cross-dataset evaluation," Bulletin of Electrical Engineering and Informatics, vol. 15, no. 1, pp. 412–424, 2026.

[4] M. S. Schlichtkrull, Z. Guo, and A. Vlachos, "AVeriTeC: A Dataset for Real-world Claim Verification with Evidence from the Web," in Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, 2023.

[5] Z. Zerong, C. Li, X. Liu, J. Chen, and F. Xia, "A Systematic Survey of Claim Verification: Corpora, Systems, and Case Studies," in Findings of the Association for Computational Linguistics: EMNLP 2025, 2025.

[6] A. Dmonte, R. Oruche, M. Zampieri, P. Calyam, and I. Augenstein, "Claim Verification in the Age of Large Language Models: A Survey," arXiv preprint arXiv:2408.14484, 2024, updated 2025.

[7] A. Usmanova, Z. Iklassov, M. Leippold, and R. Usbeck, "How Robust Are Automated Fact-Checking Systems? A Cross-Benchmark Evaluation," in Proceedings of the Association for Computational Linguistics (ACL), 2025/2026.

[8] A. Gupta and V. Srikumar, "X-Fact: A Large-Scale Multilingual Fact-Checking Dataset with Open-Domain Evidence Retrieval," in Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL-IJCNLP), 2021, pp. 6117–6132.

[9] C. Khalil, "ARAFA: A Large-Scale Automated Fact-Checking and Claim Verification Dataset for Modern Standard Arabic," Hugging Face Datasets & arXiv preprint, 2024/2025.

[10] J. Yusupov and H. Ahn, "A PRISMA based systematic review of deep learning for multimodal fake news detection using text and images," Discover Computing, vol. 34, no. 1, 2026, doi: 10.1007/s44163-026-02667-1.

[11] T. Hu, Y. Lei, Y. Wang, and R.-Y. Zhao, "Beyond Words and Pictures: A Survey of Multimodal Fake News Detection," Expert Systems, vol. 43, no. 2, 2026.

[12] J. Yang, Y. Liu, Z. Qin, Q. Chen, and X. Zhang, "Can Multimodal Large Language Models Generate and Detect Multimodal Social Media Fake News?," in Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2026.

[13] A. T. Kalai, O. Nachum, S. S. Vempala, and E. Zhang, "Evaluating large language models for accuracy incentivizes hallucinations," Nature, 2026.
```
