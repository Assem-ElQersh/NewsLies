import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import ClassicalDataset, PairedDistillationDataset, build_vocab
from src.data.duplicates import near_duplicate_audit_fast, validate_near_dup_cache
from src.evaluation.interventions import (
    apply_polarity_intervention,
    apply_structural_ablation,
    evaluate_interventions,
    mask_named_entities,
    normalize_arabic_orthography,
    strip_boilerplate,
    strip_publisher_markers,
)
from src.evaluation.probes import (
    derive_publication_quarters,
    resolve_target_column,
    run_publisher_probe,
    run_temporal_probe,
)
from src.inference.pipeline import CredibilityPipeline, validate_deployment_manifest
from src.models.bigru_attention import BiGRUAttention
from src.models.distillation import DistillationTrainer
from src.models.hierarchical import ChunkedBodyEncoder, HierarchicalClassifier
from src.training.scheduler import compute_total_optimizer_steps, get_scheduler
from src.training.trainer import Trainer


class _DummyHFTokenizer:
    """Simulates a HuggingFace subword tokenizer returning high token IDs (up to 50000)."""

    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def __call__(
        self,
        text,
        max_length=32,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ):
        words = str(text).split()[: max(1, max_length - 2)]
        # Assign large subword IDs (40000..49999) that would crash a small student vocabulary
        inner = [40000 + (abs(hash(w)) % 9000) for w in words]
        ids = [self.cls_token_id] + inner + [self.sep_token_id]
        mask = [1] * len(ids)
        if len(ids) < max_length:
            pad_len = max_length - len(ids)
            ids += [self.pad_token_id] * pad_len
            mask += [0] * pad_len
        return {
            "input_ids": torch.tensor([ids[:max_length]], dtype=torch.long),
            "attention_mask": torch.tensor([mask[:max_length]], dtype=torch.long),
        }


class _DummyTeacherModel(nn.Module):
    def __init__(self, vocab_limit: int = 60000, num_classes: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab_limit, 16)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, input_ids, attention_mask=None):
        x = self.emb(input_ids).mean(dim=1)
        return self.fc(x)


class _DummyEncoderWithDropout(nn.Module):
    def __init__(self, vocab_size: int = 500, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            cls_token_id=101,
            sep_token_id=102,
            pad_token_id=0,
        )
        self.emb = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.drop = nn.Dropout(0.5)

    def forward(self, input_ids, attention_mask=None):
        h = self.drop(self.emb(input_ids))
        return SimpleNamespace(last_hidden_state=h)


def test_paired_distillation_teacher_student_integration(tmp_path):
    """The mechanistic justification for this step is: verifying that PairedDistillationDataset
    and DistillationTrainer route high-ID subword tokens (40000+) exclusively to the teacher
    and small-vocabulary word IDs (0..19) exclusively to the BiGRU student without index
    out-of-range errors during training or ClassicalDataset evaluation.
    """
    texts = pd.Series([
        "أكد مصدر رسمي في القاهرة نجاح الخطة الاقتصادية",
        "نفى المتحدث الشائعات المتداولة حول القرار الجديد",
        "تقرير إخباري يستعرض تطورات الأحداث الإقليمية اليوم",
        "بيان عاجل من الوزارة حول الإجراءات المالية",
    ] * 4)
    labels = pd.Series([0, 1, 2, 0] * 4)

    teacher_tok = _DummyHFTokenizer()
    student_vocab = build_vocab(texts, vocab_size=20, seed=42)
    assert len(student_vocab) <= 20

    paired_ds = PairedDistillationDataset(
        texts,
        labels,
        teacher_tokenizer=teacher_tok,
        student_vocab=student_vocab,
        teacher_max_len=16,
        student_max_len=16,
    )
    sample_item = paired_ds[0]
    assert int(sample_item["teacher_input_ids"].max()) >= 40000
    assert int(sample_item["student_input_ids"].max()) < len(student_vocab)

    train_loader = DataLoader(paired_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(paired_ds, batch_size=4, shuffle=False)
    classical_eval_loader = DataLoader(
        ClassicalDataset(texts, labels, student_vocab, max_len=16),
        batch_size=4,
        shuffle=False,
    )

    teacher = _DummyTeacherModel(vocab_limit=60000, num_classes=3)
    student = BiGRUAttention(vocab_size=len(student_vocab), embed_dim=16, hidden_dim=8, num_classes=3)

    distiller = DistillationTrainer(
        student=student,
        teacher=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        device=torch.device("cpu"),
        alpha=0.5,
        T=2.0,
        lr=1e-2,
    )
    ckpt_path = str(tmp_path / "student_test.pt")
    best_val = distiller.fit(epochs=2, save_path=ckpt_path)
    assert os.path.exists(ckpt_path)
    assert 0.0 <= best_val <= 1.0

    # Evaluate using ClassicalDataset (verifying training/evaluation representation parity)
    eval_metrics = distiller.evaluate(classical_eval_loader)
    assert "macro_f1" in eval_metrics
    assert 0.0 <= eval_metrics["macro_f1"] <= 1.0


def test_hierarchical_chunking_special_tokens_and_frozen_eval_mode():
    """The mechanistic justification for this step is: verifying that ChunkedBodyEncoder
    places [CLS] at index 0 and [SEP] at the end of every generated chunk, and that
    calling HierarchicalClassifier.train() keeps the frozen encoder in .eval() mode with
    deterministic outputs.
    """
    chunker = ChunkedBodyEncoder(
        hidden_size=32, chunk_len=8, stride=4, cls_token_id=101, sep_token_id=102, pad_token_id=0
    )
    # Sequence: [CLS]=101, content=[10..21] (12 tokens), [SEP]=102
    seq = torch.tensor([[101, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 102]], dtype=torch.long)
    mask = torch.ones_like(seq)

    cids, cmask, counts = chunker.split_ids(seq, mask)
    assert counts == [3]
    for i in range(cids.size(0)):
        active_len = int(cmask[i].sum().item())
        assert int(cids[i, 0].item()) == 101, f"Chunk {i} does not start with [CLS]=101"
        assert int(cids[i, active_len - 1].item()) == 102, f"Chunk {i} does not end with [SEP]=102"

    dummy_enc = _DummyEncoderWithDropout(vocab_size=500, hidden_size=32)
    h_model = HierarchicalClassifier(
        dummy_enc, num_classes=3, chunk_len=8, stride=4, freeze_encoder=True
    )
    h_model.train()
    assert h_model.training is True
    assert h_model.encoder.training is False, "Frozen encoder must remain in eval() mode after model.train()!"

    # Verify deterministic encoder pass despite 0.5 dropout inside dummy_enc
    e1 = h_model._encode_passages(cids, cmask)
    e2 = h_model._encode_passages(cids, cmask)
    assert torch.allclose(e1, e2), "Frozen encoder produced non-deterministic outputs!"


def test_trainer_incomplete_grad_accum_and_stale_checkpoint_guard(tmp_path):
    """The mechanistic justification for this step is: verifying that Trainer steps the
    optimizer and scheduler the exact ceiling-divided number of times on incomplete
    accumulation windows, and refuses to load stale checkpoints when validation scores are NaN.
    """
    # 5 batches of size 2 = 10 items, grad_accum_steps = 2 => ceil(5/2) = 3 steps/epoch
    X = torch.randint(1, 20, (10, 8), dtype=torch.long)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=torch.long)
    ds = list(zip(X.split(2), y.split(2)))

    expected_steps = compute_total_optimizer_steps(len(ds), epochs=2, grad_accum_steps=2)
    assert expected_steps == 6

    model = BiGRUAttention(vocab_size=25, embed_dim=8, hidden_dim=8, num_classes=3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = get_scheduler(opt, warmup_steps=1, total_steps=expected_steps)
    trainer = Trainer(
        model,
        train_loader=ds,
        val_loader=ds,
        optimizer=opt,
        loss_fn=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
        scheduler=sched,
        grad_accum_steps=2,
    )
    ckpt_path = str(tmp_path / "valid_ckpt.pt")
    trainer.train(epochs=2, save_path=ckpt_path)
    assert trainer.optimizer_steps_taken == expected_steps
    assert os.path.exists(ckpt_path)

    # Now test stale checkpoint guard: pre-existing ckpt_path is present, but new trainer gets NaN monitor
    class _NaNMonitorTrainer(Trainer):
        def evaluate(self, loader):
            m = super().evaluate(loader)
            m[self.monitor] = float("nan")
            return m

    nan_trainer = _NaNMonitorTrainer(
        model,
        train_loader=ds,
        val_loader=ds,
        optimizer=opt,
        loss_fn=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="failed to produce a valid improving checkpoint"):
        nan_trainer.train(epochs=2, save_path=ckpt_path)


def test_near_duplicate_cache_manifest_invalidation_and_short_docs(tmp_path):
    """The mechanistic justification for this step is: verifying that near-duplicate cache
    manifests detect content mutations and row permutations even when total row count is
    unchanged, and that short documents (<5 words) and skipped LSH buckets are reported.
    """
    df = pd.DataFrame({
        "article_id": [f"art_{i}" for i in range(10)],
        "source": [f"source_{i % 3 + 1}" for i in range(10)],
        "label": ["credible" if i % 2 == 0 else "not credible" for i in range(10)],
        "title": [
            "خبر عاجل",  # 2 words + 2 words text = 4 words (<5)
            "خبر عاجل",  # exact/near dup of short doc (<5 words)
            "تفاصيل الاجتماع الوزاري الموسع لمناقشة الموازنة العامة للدولة في العاصمة",
            "تفاصيل الاجتماع الوزاري الموسع لمناقشة الموازنة العامة للدولة في العاصمة",
        ] + [f"عنوان مختلف تماما رقم {i} مع كلمات إضافية متنوعة" for i in range(4, 10)],
        "text": [
            "بيان رسمي",
            "بيان رسمي",
            "اجتمع مجلس الوزراء اليوم لمناقشة الخطة الاقتصادية الجديدة وإقرار الموازنة",
            "اجتمع مجلس الوزراء اليوم لمناقشة الخطة الاقتصادية الجديدة وإقرار الموازنة",
        ] + [f"محتوى نصي مستقل ومختلف كليا للمقال رقم {i} في هذا الاختبار" for i in range(4, 10)],
    })

    cache_file = str(tmp_path / "near_dup_clusters.parquet")
    rep = near_duplicate_audit_fast(df, threshold=0.8, num_perm=32, rows_per_band=4, persist_path=cache_file)

    assert rep["is_sampled"] is False
    assert rep["full_corpus_size"] == 10
    assert "skipped_lsh_buckets" in rep
    assert rep["short_docs_under_k_tokens"] >= 2
    assert rep["near_duplicate_clusters"] >= 2  # Both the short pair and long pair clustered!

    # Valid cache loads cleanly
    cached = validate_near_dup_cache(df, cache_file, threshold=0.8, num_perm=32, rows_per_band=4)
    assert len(cached) == 10

    # Mutate content of 1 article without changing row count => cache MUST be rejected
    df_mutated = df.copy()
    df_mutated.at[5, "text"] = "نص معدل بالكامل لا يطابق النسخة المخبأة سابقا"
    with pytest.raises(ValueError, match="Stale or incompatible near-duplicate cache"):
        validate_near_dup_cache(df_mutated, cache_file, threshold=0.8, num_perm=32, rows_per_band=4)

    # Reorder rows without changing row count => cache MUST be rejected
    df_reordered = df.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="Stale or incompatible near-duplicate cache"):
        validate_near_dup_cache(df_reordered, cache_file, threshold=0.8, num_perm=32, rows_per_band=4)


def test_probes_interventions_and_deployment_bundle(tmp_path):
    """The mechanistic justification for this step is: testing the diagnostic publisher
    and temporal probes, all six feature intervention families, the classical training CLI,
    and the ONNX deployment manifest validator end-to-end.
    """
    rng = np.random.RandomState(42)
    X_tr = rng.randn(40, 12)
    y_tr_src = np.array(["source_1", "source_2", "source_3", "source_4"] * 10)
    X_ev = rng.randn(20, 12)
    y_ev_src = np.array(["source_1", "source_2", "source_3", "source_4"] * 5)

    pub_res = run_publisher_probe(X_tr, y_tr_src, X_ev, y_ev_src, seed=42)
    assert pub_res["n_seen_classes"] == 4
    assert 0.0 <= pub_res["top1_accuracy"] <= 1.0

    # Passing 100% unseen publishers (source_disjoint) to publisher identity probe must raise ValueError
    with pytest.raises(ValueError, match="100% unseen publishers"):
        run_publisher_probe(X_tr, y_tr_src, X_ev, np.array(["source_99"] * 20))

    # Temporal probe
    dates_tr = [pd.Timestamp("2022-01-15", tz="UTC") + pd.Timedelta(days=20 * i) for i in range(40)]
    dates_ev = [pd.Timestamp("2022-02-01", tz="UTC") + pd.Timedelta(days=30 * i) for i in range(20)]
    tmp_res = run_temporal_probe(X_tr, dates_tr, X_ev, dates_ev, seed=42)
    assert "mean_squared_error" in tmp_res
    assert 0.0 <= tmp_res["accuracy"] <= 1.0

    # Interventions unit & pipeline test
    raw_text = "رويترز - كتب أحمد: أكد مصطفى الكاظمي في بغداد أن القرار صحيح. تابعونا على تطبيقنا"
    assert "[STRIPPED_SOURCE]" in strip_publisher_markers(raw_text)
    assert "تابعونا" not in strip_boilerplate(raw_text)
    assert "[MASK]" in mask_named_entities(raw_text)
    assert "اكد" in normalize_arabic_orthography("أَكَّدَ")
    inverted = apply_polarity_intervention(raw_text, action="invert")
    assert "نفى" in inverted or "كاذب" in inverted
    assert apply_structural_ablation("عنوان الخبر", "نص المتن الطويل", mode="headline_only") == "عنوان الخبر"

    df_eval = pd.DataFrame({
        "source": ["source_1", "source_2", "source_3"] * 4,
        "label": ["credible", "not credible", "undecided"] * 4,
        "title": ["رويترز: أكد الوزير القرار"] * 12,
        "text": ["تفاصيل الخبر في القاهرة. تابعونا الآن"] * 12,
    })
    assert resolve_target_column(df_eval, "publisher_id") == "source"
    int_rep = evaluate_interventions(
        df_eval,
        predict_fn=lambda txts: np.array([i % 3 for i in range(len(txts))]),
    )
    assert "publisher_stripping" in int_rep["interventions"]
    assert "polarity_inversion" in int_rep["interventions"]
    assert "named_entity_masking" in int_rep["interventions"]

    # Validate docs/deployment_manifest.json and ONNX CredibilityPipeline
    with open("docs/deployment_manifest.json", encoding="utf-8") as mf:
        manifest = json.load(mf)
    validate_deployment_manifest(manifest, "docs")
    pipe = CredibilityPipeline("docs")
    pred = pipe.predict("أعلنت الحكومة اليوم عن حزمة إجراءات اقتصادية جديدة")
    assert pred["predicted_class"] in (0, 1, 2)
    assert len(pred["probs"]) == 3
    assert abs(sum(pred["probs"]) - 1.0) < 1e-5


def test_cli_entrypoints_end_to_end(tmp_path):
    """The mechanistic justification for this step is: executing the CLI entry points
    for split generation, classical model training, diagnostic probing, feature
    interventions, and statistical comparison end-to-end to guarantee that every
    command documented in docs/REPRODUCIBILITY.md runs without error.
    """
    from src.data.splits import main as splits_main
    from src.evaluation.interventions import main as interventions_main
    from src.evaluation.probes import main as probes_main
    from src.evaluation.statistical import main as statistical_main
    from src.models.train_classical import main as classical_main

    n = 180
    base_date = pd.Timestamp("2022-01-01", tz="UTC")
    labels_cycle = ["credible", "not credible", "undecided"]
    sources = [f"source_{(i % 18) + 1}" for i in range(n)]
    src_to_lbl = {f"source_{s}": labels_cycle[(s - 1) % 3] for s in range(1, 19)}
    df = pd.DataFrame({
        "article_id": [f"art_{i:04d}" for i in range(n)],
        "source": sources,
        "label": [src_to_lbl[s] for s in sources],
        "title": [f"رويترز: أكد الوزير القرار رقم {i}" for i in range(n)],
        "text": [f"تفاصيل الخبر الاقتصادي في القاهرة رقم {i}. تابعونا الآن" for i in range(n)],
        "published_date": [base_date + pd.Timedelta(days=i * 3) for i in range(n)],
        "dup_group_id": [None] * n,
        "near_duplicate_cluster_id": [-1] * n,
    })
    annotated_path = tmp_path / "_annotated_full.parquet"
    splits_out = tmp_path / "splits"
    exp_out = tmp_path / "experiments"
    res_out = tmp_path / "results"
    df.to_parquet(annotated_path, index=False)

    # 1. Split generation CLI
    manifest = splits_main([
        "--config", "configs/global.yaml",
        "--input", str(annotated_path),
        "--output_dir", str(splits_out),
        "--seed", "42",
        "--as_of_timestamp", "2026-01-01T00:00:00Z",
    ])
    assert (splits_out / "split_manifest.json").exists()
    assert len(manifest["random"]["fingerprint"]) == 64

    # 2. Classical model training CLI
    cls_res = classical_main([
        "--config", "configs/tfidf.yaml",
        "--split", "rand",
        "--splits_dir", str(splits_out),
        "--output_dir", str(exp_out),
        "--seed", "42",
        "--no_registry",
    ])
    assert "macro_f1" in cls_res["metrics"]

    # 3. Diagnostic probes CLI
    probe_out = res_out / "probes.json"
    probe_res = probes_main([
        "--config", "configs/probes.yaml",
        "--split_dir", str(splits_out),
        "--target", "all",
        "--output", str(probe_out),
    ])
    assert probe_out.exists()
    assert "publisher_probe" in probe_res["probes"]
    assert "temporal_probe" in probe_res["probes"]

    # 4. Feature interventions CLI
    int_out = res_out / "interventions.json"
    int_res = interventions_main([
        "--config", "configs/interventions.yaml",
        "--split", str(splits_out / "test_rand.parquet"),
        "--output", str(int_out),
    ])
    assert int_out.exists()
    assert "publisher_stripping" in int_res["interventions"]

    # 5. Statistical evaluation CLI
    stat_out = res_out / "stats.json"
    stat_res = statistical_main([
        "--predictions_dir", str(exp_out),
        "--bootstrap_n", "100",
        "--output_report", str(stat_out),
    ])
    assert stat_out.exists()
    assert stat_res["models_evaluated"] == 1

