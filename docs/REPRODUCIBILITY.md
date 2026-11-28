# Reproducibility Guide: NewsLies Paper 1 Benchmark

The mechanistic justification for this step is: Documenting the exact computational environment, hardware dependencies, data preparation steps, cryptographic verification commands, and execution scripts to guarantee end-to-end reproducibility of the audited benchmark.

---

## 1. System Requirements and Hardware Environment

### Software Dependencies
- Operating System: Linux (x86_64, Ubuntu 22.04 LTS / 24.04 LTS)
- Python Version: Python 3.10 to 3.13 (Anaconda / Miniconda recommended)
- Core Libraries:
  - `torch >= 2.0.0`
  - `transformers >= 4.35.0`
  - `scikit-learn >= 1.3.0`
  - `pandas >= 2.0.0`
  - `numpy >= 1.24.0`
  - `pytest >= 8.0.0`
  - `pyyaml >= 6.0`

### Hardware Specifications
- Minimum Compute: 1x NVIDIA GPU with $\ge 16\text{GB}$ VRAM (e.g., NVIDIA T4, RTX 3090, RTX 4090, or A100)
- Distributed / Multi-GPU: Compatible with 2x NVIDIA T4 (Kaggle environment) or 4x A100
- Host RAM: Minimum 32GB system memory for in-memory MinHash and near-duplicate graph operations
- Disk Space: 50GB available storage for dataset, preprocessed artifacts, and checkpoints

---

## 2. Environment Setup

### Local / Server Installation
```bash
# Clone the repository
git clone https://github.com/Assem-ElQersh/NewsLies.git
cd NewsLies
git checkout research/news-lies-paper1-foundation

# Create and activate conda environment
conda create -n newslies python=3.13 -y
conda activate newslies

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets scikit-learn pandas numpy pytest pyyaml dateutil
```

### Kaggle Environment Fallback
The codebase automatically resolves input/output paths for both local and Kaggle environments:
- Input path: `/kaggle/input/afnd-arabic-fake-news-dataset/` with fallback to `data/AFND/AFND/`
- Output path: `/kaggle/working/` with fallback to `data/splits/` and `experiments/`

---

## 3. Dataset Download and Ingestion

The benchmark uses the Arabic Fake News Dataset (AFND) by Khalil et al. (2022).

1. Download the raw AFND archive from Mendeley Data / Kaggle:
   - Mendeley Data: https://doi.org/10.17632/p5ndh32xg7.1
   - Kaggle: `kaggle datasets download -d assemelqersh/afnd-arabic-fake-news-dataset`
2. Extract the dataset into the configured directory:
   ```bash
   mkdir -p data/AFND/AFND
   unzip afnd-arabic-fake-news-dataset.zip -d data/AFND/AFND/
   ```
3. Dataset Structure Verification:
   The dataset root must contain:
   - Total raw articles: 606,912
   - Total unique news publishers: 134
   - Classes: `credible`, `not credible`, `undecided`

---

## 4. Leak-Free Split Generation

To generate the four cryptographic evaluation partitions with Disjoint Set Union (DSU) duplicate deduplication:

```bash
# Execute split generation pipeline
python -m src.data.splits \
    --config configs/global.yaml \
    --output_dir data/splits/
```

### Verification of Generated Partitions
Inspect the generated split metadata files (`data/splits/split_metadata.json`):
- Ensure `exact_duplicates_across_splits == 0`
- Ensure `near_duplicates_across_splits == 0`
- Verify cryptographic SHA-256 fingerprints recorded for each partition:
  - `random_stratified`
  - `source_disjoint`
  - `temporal`
  - `source_temporal`

---

## 5. Running the Regression Test Suite

Before launching experiments, verify that all core invariant tests pass:

```bash
python -m pytest tests/ -v
```

Expected output:
```
======================== 26 passed in 1.69s ========================
```

The test suite validates:
- `tests/test_splits_duplicates.py`: Exact and near-duplicate cluster indivisibility across splits (11 tests).
- `tests/test_fingerprint.py`: SHA-256 partition-level cryptographic fingerprint integrity (6 tests).
- `tests/test_temporal_splits.py`: Chronological ordering, date attrition reporting, and source-temporal isolation (4 tests).
- `tests/test_statistical.py`: Cluster-aware bootstrap, omitted-class resilience, Cohen's d, and Bonferroni correction (5 tests).

---

## 6. Baseline and Model Training

Execute controlled baseline runs across discrete context lengths and fixed seeds `[13, 42, 71, 101, 202]`:

### Classical Baselines
```bash
# TF-IDF + Logistic Regression Baseline
python -m src.models.train_classical \
    --config configs/tfidf.yaml \
    --split data/splits/source_disjoint.csv \
    --seed 42
```

### Deep Neural Transformers
```bash
# AraBERTv0.2-base (Context length 128, 256, 512)
python -m src.models.train_transformer \
    --config configs/arabert_v02.yaml \
    --max_length 256 \
    --split data/splits/source_disjoint.csv \
    --seed 42

# MARBERT
python -m src.models.train_transformer \
    --config configs/marbert.yaml \
    --max_length 256 \
    --split data/splits/source_disjoint.csv \
    --seed 42

# CAMeLBERT-MSA
python -m src.models.train_transformer \
    --config configs/camelbert_msa.yaml \
    --max_length 256 \
    --split data/splits/source_disjoint.csv \
    --seed 42

# XLM-RoBERTa-base
python -m src.models.train_transformer \
    --config configs/xlm_roberta.yaml \
    --max_length 256 \
    --split data/splits/source_disjoint.csv \
    --seed 42
```

---

## 7. Diagnostic Probing and Interventions

### Diagnostic Probing Suite
```bash
# Train linear probe to decode publisher identity from frozen representations
python -m src.evaluation.probes \
    --config configs/probes.yaml \
    --checkpoint checkpoints/arabert_v02_base/best_model.pt \
    --target publisher_id
```

### Test-Time Interventions
```bash
# Evaluate model resilience under NER entity masking and publisher stripping
python -m src.evaluation.interventions \
    --config configs/interventions.yaml \
    --checkpoint checkpoints/arabert_v02_base/best_model.pt \
    --split data/splits/source_disjoint.csv
```

---

## 8. Statistical Evaluation and Metrics Reporting

To generate publication-ready tables with 10,000 cluster-aware bootstrap iterations and 95% confidence intervals:

```bash
python -m src.evaluation.statistical \
    --predictions_dir experiments/predictions/ \
    --bootstrap_n 10000 \
    --output_report results/statistical_summary.json
```

Output metrics are automatically written to `results/output.json` and logged in `experiments/registry.json`.
