# Strategic Research Roadmap: NewsLies Program (Papers 1–3)

The mechanistic justification for this step is: Establishing the sequential research arc that progresses from empirical diagnosis of publisher shortcut learning (Paper 1) to evidence-retrieval claim verification (Paper 2) and causal reputation decoupling (Paper 3), ensuring rigorous epistemological continuity across the program.

---

## 1. Strategic Program Architecture

The NewsLies research program investigates the epistemological boundary between weak source-derived supervision and true factual verification in Arabic natural language processing. The program is structured into three sequentially dependent papers:

```
+-----------------------------------------------------------------------------+
|                                   PAPER 1                                   |
|   Shortcut Learning and Evaluation Vulnerabilities in Arabic News           |
|   Credibility Classification                                                |
|   - Scope: Task A & Task B (Weak publisher supervision)                     |
|   - Primary Finding: Classifiers learn publisher identity, not credibility  |
|   - Deliverable: Audited benchmark, leak-free splits, diagnostic probing     |
+--------------------------------------v--------------------------------------+
                                       |
                                       | Rules out publisher-level labels
                                       | for factual truth
                                       v
+-----------------------------------------------------------------------------+
|                                   PAPER 2                                   |
|   Evidence Before Verdict: Zero-Shot and Few-Shot Claim Verification        |
|   for Arabic Low-Resource Media                                             |
|   - Scope: Task C (Independent factual claim verification)                  |
|   - Methodology: Multi-hop evidence retrieval + stance alignment            |
|   - Deliverable: AVeriTeC-Ar benchmark, fine-grained factuality dataset     |
+--------------------------------------v--------------------------------------+
                                       |
                                       | Unifies prior reputation with
                                       | evidentiary reasoning
                                       v
+-----------------------------------------------------------------------------+
|                                   PAPER 3                                   |
|   Source Reputation Is Not Evidence: Causal Decoupling of Content and       |
|   Prior Beliefs in Misinformation Detection                                 |
|   - Scope: Causal mediation analysis & counterfactual inference             |
|   - Methodology: Structural Causal Model (SCM), do-calculus, backdoor adj.   |
|   - Deliverable: Causal framework preventing reputation override of facts   |
+-----------------------------------------------------------------------------+
```

---

## 2. Paper 1: Benchmark Protocol and Shortcut Learning

- **Working Title:** *Shortcut Learning and Evaluation Vulnerabilities in Arabic News Credibility Benchmarks: An Audited Evaluation Protocol*
- **Primary Objective:** Empirically demonstrate that high performance on weakly supervised Arabic news credibility benchmarks (Task A) is driven by publisher-identity memorization, duplicate leakage, and temporal confounding rather than textual credibility features.
- **Core Methodology:**
  - Audited multi-split evaluation protocol (Random Stratified, Source-Disjoint, Temporal, Source-Temporal).
  - DSU connected component duplicate deduplication preventing transitive leakage.
  - Controlled context length (128, 256, 512 tokens) and budget-equalized training regimes.
  - Linear diagnostic probes demonstrating high mutual information between frozen representations and publisher identity.
  - Feature interventions: Named entity masking, publisher stripping, and polarity inversion.
  - Cluster-aware bootstrap significance testing with Bonferroni correction and Cohen's $d$.
- **Target Venues:** ACL 2027 / EMNLP 2027 / COLING 2027 (Long Paper).
- **Current Status:** Foundation repaired, test suite 100% passing (26/26), benchmark protocol formalized, experiment plan complete.
- **Transition Criterion to Paper 2:** Establishing that publisher-level supervision cannot yield article-level factual verification, mandating retrieval-augmented claim-evidence architectures.

---

## 3. Paper 2: Evidence-Grounded Arabic Claim Verification

- **Working Title:** *Evidence Before Verdict: Fine-Grained Claim Verification for Arabic Media under Distribution Shift*
- **Primary Objective:** Move from article-level weak supervision to claim-level factual verification (Task C), constructing an evidence-retrieval benchmark adapted for Arabic morphology, dialectal divergence, and low-resource web search.
- **Core Methodology:**
  - Claim Extraction: Atomic claim decomposition using instruction-tuned Arabic LLMs.
  - Evidence Retrieval: Hybrid dense-sparse retrieval combining BM25 and multilingual dense encoders (e.g., Arabic-adapted BGE / ColBERT) across Arabic Wikipedia, regional fact-checking archives (Fatabyyano, Maharat, Misbar), and validated news databases.
  - Stance and Entailment Modeling: Cross-encoder textual entailment evaluating whether retrieved evidence supports, refutes, or is insufficient to verify the candidate claim.
  - Adversarial Testing: Generating synthetic counterfactual claims with subtle entity swaps to verify evidentiary dependence.
- **Key Artifacts:**
  - **AVeriTeC-Ar:** First comprehensive Arabic claim verification benchmark with multi-source evidence justification.
  - Evaluation protocol measuring Evidence Precision, Evidence Recall, and Claim Macro-F1.
- **Target Venues:** NeurIPS 2027 (Datasets & Benchmarks Track) / EMNLP 2027.
- **Transition Criterion to Paper 3:** Demonstrating that retrieval-augmented models frequently rely on source reputation as an empirical shortcut to override contradicting evidence.

---

## 4. Paper 3: Causal Decoupling of Reputation and Content

- **Working Title:** *Source Reputation Is Not Evidence: Causal Decoupling of Content and Prior Beliefs in Misinformation Detection*
- **Primary Objective:** Establish a causal inference framework that isolates source reputation as a prior belief from claim evidence, preventing the system from dismissing factual claims from low-credibility sources or crediting false claims from high-credibility sources.
- **Core Methodology:**
  - Structural Causal Model (SCM):
    $$S \rightarrow Y, \quad S \rightarrow X, \quad X \rightarrow E, \quad E \rightarrow Y^*$$
    where $S$ is publisher reputation, $X$ is article content, $E$ is retrieved evidence, and $Y^*$ is factual veracity.
  - Counterfactual Evaluation: Evaluate $P(Y^*_{\text{do}(E=e)} \mid S=s)$ to assess whether intervening on evidence forces the prediction regardless of publisher prior.
  - Causal Mediation Analysis: Decompose total effect into Natural Direct Effect (NDE) of reputation and Natural Indirect Effect (NIE) mediated through verified content.
  - Debiased Training: Interventional regularization via counterfactual data augmentation and backdoor adjustment.
- **Target Venues:** ICML 2028 / NeurIPS 2028 / JAIR.

---

## 5. Milestone Schedule and Dependencies

| Milestone | Phase | Target Horizon | Pre-conditions | Primary Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | Paper 1 Foundation | Q1 2027 | Audit and test suite complete | Repaired splits, regression suite, benchmark protocol |
| **M2** | Paper 1 Experiments | Q2 2027 | GPU compute allocation | Controlled multi-seed runs, probe evaluations, paper draft |
| **M3** | Paper 1 Submission | Q3 2027 | Peer review polish | Camera-ready Paper 1 |
| **M4** | Paper 2 Dataset Build | Q3 2027 | Web scrape & fact-checker APIs | AVeriTeC-Ar annotated claim-evidence corpus |
| **M5** | Paper 2 Benchmark | Q4 2027 | Hybrid retrieval pipeline | Arabic claim verification benchmark and baseline suite |
| **M6** | Paper 3 Causal Theory | Q1 2028 | Paper 2 verified baseline | SCM formalization, counterfactual augmentation |
| **M7** | Paper 3 Publication | Q2 2028 | Empirical ablation of prior vs evidence | Causal debiasing framework publication |
