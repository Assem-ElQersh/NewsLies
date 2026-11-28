# Reproducibility Guide: NewsLies Paper 1 Benchmark

The mechanistic justification for this step is: Documenting the exact computational environment, locked dependencies, deterministic snapshot cutoffs, cryptographic partition verification commands, and executable CLI modules to guarantee end-to-end reproducibility of the audited benchmark.

---

## 1. System Requirements and Hardware Environment

### Software Dependencies
- Operating System: Linux (x86_64, Ubuntu 22.04 LTS / 24.04 LTS)
- Python Version: Python `>=3.10,<3.14` (CI verified on Python 3.11 and 3.12; local reference environment verified on Python 3.13.9)
- Dependency Specifications:
  - [`pyproject.toml`](../pyproject.toml): PEP 621 project metadata and pytest configuration
  - [`requirements.txt`](../requirements.txt): Bounded semantic version constraints
  - [`requirements-lock.txt`](../requirements-lock.txt): Exact package versions verified in the reference test environment

### Hardware Specifications
- Unit Tests, Split Generation, Classical Baselines, and ONNX Inference: CPU-only (`>=8GB` RAM for test suite; `32GB` RAM recommended for full 606,912-article MinHash audit)
- Full Transformer Benchmark Grid (E3--E7 across 4 splits and 5 seeds): 1x NVIDIA GPU with `>=16GB` VRAM (e.g., NVIDIA T4 x2 on Kaggle, RTX 3090/4090, or A100)

---

## 2. Environment Setup

### Local / Server Installation
```bash
# Clone the repository (unified on main branch)
git clone https://github.com/Assem-ElQersh/NewsLies.git
cd NewsLies
git checkout main

# Create and activate environment
conda create -n newslies python=3.11 -y
conda activate newslies

# Install bounded dependencies (or use requirements-lock.txt for exact version locking)
pip install -r requirements.txt
```

### Kaggle Environment Fallback
The codebase automatically resolves input/output paths for both local and Kaggle environments via `src/data/loader.py` and `src/pipelines.py`:
- Input path: `/kaggle/input/arabic-fake-news-dataset-afnd/` with fallback to `data/AFND/AFND/`
- Splits path: `$NEWLIES_SPLITS_DIR` or `/kaggle/input/afnd-splits-v2/` with fallback to `data/splits/`
- Output path: `/kaggle/working/` with fallback to `experiments/`

---

## 3. Dataset Download and Ingestion Contract

The benchmark uses the Arabic Fake News Dataset (AFND) by Khalil et al. (2022).

1. Download the raw AFND archive from Mendeley Data or Kaggle:
   - Mendeley Data: https://doi.org/10.17632/p5ndh32xg7.1
2. Extract the dataset into `data/AFND/AFND/`:
   ```bash
   mkdir -p data/AFND/AFND
   unzip afnd-arabic-fake-news-dataset.zip -d data/AFND/AFND/
   ```
3. Run the raw data and near-duplicate audit (`src/pipelines.py::run_audit`):
   ```bash
   python notebooks/01_data_audit.py
   ```
   - Validates `sources.json` schema and checks all `source_id` entries against path traversal.
   - Applies canonical label validation (`credible: 0`, `not credible: 1`, `undecided: 2`).
   - Persists near-duplicate clusters alongside a cryptographic corpus manifest (`near_dup_clusters.parquet.manifest.json`) binding article IDs, text digests, row order, and LSH hyperparameters.

---

## 4. Leak-Free Split Generation and Invariant Verification

To generate all four evaluation split families with Disjoint-Set Union (DSU) duplicate containment, cross-publisher source-component linking, and deterministic temporal snapshot filtering (`as_of_timestamp: "2026-01-01T00:00:00Z"`):

```bash
python -m src.data.splits \
    --config configs/global.yaml \
    --output_dir data/splits \
    --as_of_timestamp 2026-01-01T00:00:00Z
```

Equivalent notebook driver:
```bash
python notebooks/02_split_generation.py
```

### Verification of Generated Partitions
Inspect `data/splits/split_manifest.json` (also written to `data/splits/split_metadata.json` for backward compatibility):
- `exact_duplicates_across_splits == 0`
- `near_duplicates_across_splits == 0`
- Every split family (`random`, `source_disjoint`, `temporal`, `source_temporal`) records:
  - A full **64-character (256-bit) SHA-256 fingerprint** computed over the complete `(train, val, test)` article-to-split assignment pairs, dataset content digest, configuration digest, and per-partition marginal distributions (`fingerprint_partitions`).
  - A complete `invariants` report from `validate_split_invariants()` verifying `duplicate_groups_crossing_splits == 0`, `source_overlap_count == 0` (for source-disjoint and source-temporal), and `date_boundary_violations == 0` (for temporal and source-temporal).

---

## 5. Running the Automated Test Suite and CI

Execute the regression and integration test suite locally:

```bash
python -m pytest tests/ -v
```

The test suite validates:
- [`tests/test_label_mapping.py`](../tests/test_label_mapping.py): Canonical label-to-ID invariance (`credible=0, not credible=1, undecided=2`) across all missing-class combinations, unexpected/null label rejection, and loader path/JSON contracts.
- [`tests/test_splits_duplicates.py`](../tests/test_splits_duplicates.py): Exact and near-duplicate DSU containment across both `random_split` and cross-publisher `source_disjoint_split`, plus `validate_split_invariants` enforcement.
- [`tests/test_fingerprint.py`](../tests/test_fingerprint.py): Full 64-character SHA-256 partition fingerprinting and end-to-end `generate_splits()` manifest verification across `train`, `val`, and `test`.
- [`tests/test_temporal_splits.py`](../tests/test_temporal_splits.py): Chronological ordering, boundary-crossing duplicate cluster exclusion/rejection, deterministic `as_of_timestamp` filtering, and source-temporal publisher disjointness.
- [`tests/test_statistical.py`](../tests/test_statistical.py): Cluster-aware bootstrap (10,000 default iterations), two-sided bootstrap pseudo-$p$-values, `bootstrap_standardized_diff`, `paired_cohens_dz`, single-class per-publisher recall/accuracy, MCE, and selective risk-coverage curves.
- [`tests/test_integration_pipeline.py`](../tests/test_integration_pipeline.py): Paired teacher/student knowledge distillation (`PairedDistillationDataset`), hierarchical `[CLS]`/`[SEP]` chunking and frozen encoder `.eval()` preservation, incomplete gradient accumulation normalization, stale-checkpoint protection, near-duplicate cache invalidation, diagnostic probes, feature interventions, and ONNX deployment manifest verification.

Continuous Integration is configured in [`.github/workflows/tests.yml`](../.github/workflows/tests.yml).

---

## 6. Baseline and Model Training

All training runners apply canonical label mapping (`LABEL_TO_ID`) and log experiment metadata and configuration hashes to `experiments/registry.json`.

### Classical Baselines
```bash
# TF-IDF (word + char n-grams) + LinearSVC / Logistic Regression
python -m src.models.train_classical \
    --config configs/tfidf.yaml \
    --split src \
    --seed 42

# LSTM Baseline
python -m src.models.train_classical \
    --config configs/lstm.yaml \
    --split src \
    --seed 42

# BiGRU + Attention Baseline
python -m src.models.train_classical \
    --config configs/bigru.yaml \
    --split src \
    --seed 42
```

### Pretrained Transformer Models
```bash
# AraBERTv0.2-base
python -m src.models.train_transformer \
    --config configs/arabert_v02.yaml \
    --max_length 256 \
    --split src \
    --seed 42

# MARBERT
python -m src.models.train_transformer \
    --config configs/marbert.yaml \
    --max_length 256 \
    --split src \
    --seed 42

# CAMeLBERT-MSA
python -m src.models.train_transformer \
    --config configs/camelbert_msa.yaml \
    --max_length 256 \
    --split src \
    --seed 42

# XLM-RoBERTa-base
python -m src.models.train_transformer \
    --config configs/xlm_roberta.yaml \
    --max_length 256 \
    --split src \
    --seed 42
```

---

## 7. Diagnostic Probing and Feature Interventions

### Diagnostic Probing Suite (`src/evaluation/probes.py`)
Note: The closed-set publisher identity probe (`target: source`) must be evaluated on held-out articles from known publishers observed in the probe training set (e.g., `train_rand.parquet` vs `test_rand.parquet`), never on unseen publisher classes from `source_disjoint`.

```bash
python -m src.evaluation.probes \
    --config configs/probes.yaml \
    --train_file data/splits/train_rand.parquet \
    --eval_file data/splits/test_rand.parquet \
    --target source \
    --output results/probes_report.json
```

### Feature Interventions Suite (`src/evaluation/interventions.py`)
Consumes [`configs/interventions.yaml`](../configs/interventions.yaml) and the tracked Arabic polarity lexicon [`data/lexicons/arabic_sentiment_lexicon.tsv`](../data/lexicons/arabic_sentiment_lexicon.tsv):

```bash
python -m src.evaluation.interventions \
    --config configs/interventions.yaml \
    --split data/splits/test_src.parquet \
    --output results/interventions_report.json
```

---

## 8. Statistical Evaluation and ONNX Deployment Verification

### Cluster-Aware Statistical Summary (`src/evaluation/statistical.py`)
```bash
python -m src.evaluation.statistical \
    --predictions_dir experiments \
    --bootstrap_n 10000 \
    --metric macro_f1 \
    --output_report results/statistical_summary.json
```

### ONNX Deployment Verification (`src/inference/benchmark.py`)
Verifies [`docs/deployment_manifest.json`](../docs/deployment_manifest.json) (checking the 64-character SHA-256 of `docs/model.onnx`, canonical class ordering, context length, and pinned Hugging Face revision) and benchmarks inference latency:

```bash
python -m src.inference.benchmark --model-dir docs --n 50
```

---

## 9. Component Implementation and Execution Status

| Component | Proposed | Configured | Implemented | Unit/Integration Tested | Full-Corpus GPU Grid Executed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Canonical global label mapping (`LABEL_TO_ID`) | Yes | Yes | Yes (`src/data/dataset.py`) | Yes (`tests/test_label_mapping.py`) | Ready |
| DSU duplicate-safe random & source-disjoint splits | Yes | Yes (`configs/global.yaml`) | Yes (`src/data/splits.py`) | Yes (`tests/test_splits_duplicates.py`) | Ready |
| Chronology-preserving temporal & source-temporal splits | Yes | Yes (`configs/global.yaml`) | Yes (`src/data/splits.py`) | Yes (`tests/test_temporal_splits.py`) | Ready |
| Full 64-char SHA-256 partition manifest fingerprinting | Yes | Yes | Yes (`src/data/splits.py`, `src/pipelines.py`) | Yes (`tests/test_fingerprint.py`) | Ready |
| Corpus-bound near-duplicate cache validation | Yes | Yes | Yes (`src/data/duplicates.py`, `src/pipelines.py`) | Yes (`tests/test_integration_pipeline.py`) | Ready |
| Paired teacher/student BiGRU distillation | Yes | Yes (`configs/distillation.yaml`) | Yes (`src/data/dataset.py`, `src/models/distillation.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending GPU run |
| Hierarchical `[CLS]`/`[SEP]` chunk encoder | Yes | Yes (`configs/hierarchical.yaml`) | Yes (`src/models/hierarchical.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending GPU run |
| Publisher stripping (`INT_STRIP_PUBLISHER`) | Yes | Yes (`configs/interventions.yaml`) | Yes (`src/evaluation/interventions.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Boilerplate stripping (`INT_STRIP_BOILERPLATE`) | Yes | Yes (`configs/interventions.yaml`) | Yes (`src/evaluation/interventions.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Named entity masking (`INT_MASK_ENTITIES`) | Yes | Yes (`configs/interventions.yaml`) | Yes (`src/evaluation/interventions.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Polarity intervention & lexicon (`INT_FLIP_POLARITY`) | Yes | Yes (`configs/interventions.yaml`, `data/lexicons/arabic_sentiment_lexicon.tsv`) | Yes (`src/evaluation/interventions.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Publisher identity probe (`text_to_publisher_linear`) | Yes | Yes (`configs/probes.yaml`) | Yes (`src/evaluation/probes.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Temporal period probe (`text_to_time_linear`) | Yes | Yes (`configs/probes.yaml`) | Yes (`src/evaluation/probes.py`) | Yes (`tests/test_integration_pipeline.py`) | Pending full AFND run |
| Selective prediction risk-coverage curves & AURC | Yes | Yes (`configs/global.yaml`) | Yes (`src/evaluation/calibration.py`) | Yes (`tests/test_statistical.py`) | Pending full AFND run |
| Cluster-aware 10k bootstrap, pseudo-$p$-value, $d_z$ | Yes | Yes (`configs/global.yaml`) | Yes (`src/evaluation/bootstrap.py`, `src/evaluation/statistical.py`) | Yes (`tests/test_statistical.py`) | Ready |
| ONNX deployment manifest & provenance pinning | Yes | Yes (`docs/deployment_manifest.json`) | Yes (`src/inference/pipeline.py`, `docs/js/app.js`) | Yes (`tests/test_integration_pipeline.py`) | Executed & Verified |
