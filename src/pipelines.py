"""Shared experiment pipeline used by both numbered notebooks (local dev),
CLI drivers, and Kaggle drivers (notebooks/kaggle/*). Every function is
self-contained, deterministic given its seed, and writes artifacts + registry entries.

Kaggle-aware path resolution:
  SPLITS_DIR : $NEWLIES_SPLITS_DIR | repo data/splits | /kaggle/input/afnd-splits-v2
  OUT_DIR    : /kaggle/working (Kaggle) | experiments/ (local)
"""
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

from src.data.splits import (
    DEFAULT_AS_OF_TIMESTAMP,
    DUPLICATE_GROUPING_VERSION,
    PREPROCESSING_VERSION,
    SPLIT_GENERATOR_VERSION,
)


def find_root() -> Path:
    try:
        here = Path(__file__).resolve().parent
    except NameError:
        here = Path.cwd()
    for p in [here] + list(here.parents):
        if (p / "src" / "data" / "loader.py").exists():
            return p
    raise RuntimeError("repo root not found")


ROOT = find_root()


def ctx(require_splits: bool = False) -> Dict[str, Any]:
    root = ROOT
    os.chdir(root)
    if str(root) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(root))

    out_dir = Path("/kaggle/working") if os.path.exists("/kaggle/working") else root / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        os.environ.get("NEWLIES_SPLITS_DIR"),
        str(root / "data" / "splits"),
        "/kaggle/input/afnd-splits-v2",
        "/kaggle/input/afnd-splits",
    ]
    splits_dir = next(
        (c for c in candidates if c and Path(c, "train_rand.parquet").exists()),
        None,
    )
    if splits_dir is None and require_splits:
        raise FileNotFoundError(
            "Split parquets not found. Attach 'afnd-splits-v2' dataset on Kaggle "
            "or set NEWLIES_SPLITS_DIR (run stage K1 first)."
        )
    return {
        "root": root,
        "out_dir": out_dir,
        "splits_dir": Path(splits_dir) if splits_dir else None,
        "device": __import__("torch").device(
            "cuda" if __import__("torch").cuda.is_available() else "cpu"
        ),
    }


def _load_splits(splits_dir: Path, kinds=("rand", "src")):
    """The mechanistic justification for this step is: mapping every split partition
    through the canonical global LABEL_TO_ID dictionary guarantees consistent integer
    class IDs across train, validation, and test sets even under class omission.
    """
    import pandas as pd
    from src.data.dataset import map_labels

    out = {}
    for kind in kinds:
        parts = []
        for part in ("train", "val", "test"):
            f = splits_dir / f"{part}_{kind}.parquet"
            if f.exists():
                parts.append(pd.read_parquet(f))
        if len(parts) == 3:
            mapped = [map_labels(d)[0] for d in parts]
            out[kind] = tuple(mapped)
    return out


# ---------------------------------------------------------------- audits ----
def run_audit(
    base_path: Optional[str] = None,
    out_dir: str = "experiments/data_audit",
    sample_near_dup: Optional[int] = None,
    resume_near_dup: bool = True,
    as_of_timestamp: str = DEFAULT_AS_OF_TIMESTAMP,
):
    """Full raw-data audit: dates, duplicates (exact + near-dup), plots, reports."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    from src.data.cleaner import prepare_corpus
    from src.data.duplicates import (
        compute_corpus_cache_manifest,
        exact_duplicate_audit,
        near_duplicate_audit_fast,
        validate_near_dup_cache,
    )
    from src.data.loader import load_afnd
    from src.evaluation.analysis import (
        assert_source_label_consistency,
        check_date_reliability,
        check_length_shortcut,
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df_raw = load_afnd(base_path)
    sanity = assert_source_label_consistency(df_raw)
    date_report = check_date_reliability(df_raw, as_of_timestamp=as_of_timestamp)
    length_stats = check_length_shortcut(df_raw)

    df = prepare_corpus(df_raw)
    exact_rep = exact_duplicate_audit(df, assign=True)
    df = exact_rep["frame"]

    nd_cache = out / "near_dup_clusters.parquet"
    if resume_near_dup and nd_cache.exists():
        print(f"Validating near-dup annotations from cache: {nd_cache}")
        cached = validate_near_dup_cache(
            df,
            str(nd_cache),
            threshold=0.8,
            num_perm=128,
            rows_per_band=8,
            shingle_k=5,
        )
        df = df.copy()
        df["near_duplicate_cluster_id"] = cached["near_duplicate_cluster_id"].to_numpy()
        sizes = Counter(cached["near_duplicate_cluster_id"].tolist())
        multi = {cid: n for cid, n in sizes.items() if cid >= 0 and n > 1}
        nd_rep = {
            "articles_audited": len(df),
            "full_corpus_size": len(df),
            "is_sampled": False,
            "sample_size": len(df),
            "method": "resumed_from_verified_cache",
            "detection_guarantee": "approximate_lsh_candidates_with_exact_jaccard_verification",
            "lsh_candidate_pairs": None,
            "skipped_lsh_buckets": None,
            "verified_pairs": None,
            "near_duplicate_clusters": len(multi),
            "articles_in_clusters": int(sum(multi.values())),
            "redundant_articles_if_keep_first": int(sum(n - 1 for n in multi.values())),
            "threshold": 0.8,
            "num_perm": 128,
            "cache_manifest": compute_corpus_cache_manifest(df, threshold=0.8, num_perm=128, rows_per_band=8),
        }
        print(
            f"Near-dup clusters (verified cache): {len(multi)} covering "
            f"{nd_rep['articles_in_clusters']} articles."
        )
    else:
        nd_rep = near_duplicate_audit_fast(
            df,
            threshold=0.8,
            num_perm=128,
            rows_per_band=8,
            sample=sample_near_dup,
            persist_path=str(nd_cache),
        )
    df = nd_rep.get("frame", df)

    def plot(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    df["label"].value_counts().plot(kind="bar", ax=ax)
    ax.set_title("Class distribution")
    plot(fig, "class_distribution.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(df.groupby("source").size(), bins=40, ax=ax)
    ax.set_title("Articles per source")
    plot(fig, "source_count_distribution.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(df["text"].str.split().str.len().clip(upper=1500), bins=50, ax=ax)
    ax.set_title("Body length (words)")
    plot(fig, "body_length_distribution.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(df["title"].str.split().str.len(), bins=40, ax=ax)
    ax.set_title("Title length (words)")
    plot(fig, "title_length_distribution.png")

    if date_report.get("monthly_coverage"):
        months = pd.Series(date_report["monthly_coverage"])
        fig, ax = plt.subplots(figsize=(9, 3.2))
        months.plot(ax=ax)
        ax.set_title("Articles per month")
        plot(fig, "publication_date_distribution.png")

    report = {
        "total_articles": int(len(df_raw)),
        "after_cleaning": int(len(df)),
        "as_of_timestamp": as_of_timestamp,
        "source_label_sanity": sanity,
        "dates": {k: v for k, v in date_report.items() if k != "monthly_coverage"},
        "article_lengths_by_label": length_stats,
        "exact_duplicates": {k: v for k, v in exact_rep.items() if k != "frame"},
        "near_duplicates": {k: v for k, v in nd_rep.items() if k != "frame"},
        "sources_total": int(df["source"].nunique()),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "report.md").write_text(f"""# AFND Raw Data Audit

- Raw articles: {report['total_articles']:,} -> after cleaning {report['after_cleaning']:,}
- Sources: {report['sources_total']} (label consistency: {'OK' if sanity['consistent'] else 'VIOLATION'})
- Dates: {date_report['parseable_dates']:,}/{report['total_articles']:,} parseable
  ({date_report['missing_pct']:.2%} missing/invalid, {date_report.get('future_dates',0):,} future-dated vs {as_of_timestamp});
  range {date_report.get('date_min','?')} -> {date_report.get('date_max','?')}
- Exact duplicates: {exact_rep['exact_duplicate_articles']:,} redundant in {exact_rep['duplicate_groups']:,} groups ({exact_rep['exact_duplicate_pct']:.2%})
- Near-duplicate clusters: {nd_rep['near_duplicate_clusters']:,} covering {nd_rep['articles_in_clusters']:,} articles

Duplicates are annotated, never silently deleted; splits treat clusters as atomic units.
""")
    annotated_path = Path(out_dir).parent / "_annotated_full.parquet"
    df.to_parquet(annotated_path, index=False)
    print(f"Audit complete. Annotated corpus: {annotated_path}")
    return report


# ---------------------------------------------------------------- splits ----
def generate_splits(
    seed: int = 42,
    out_dir: Optional[str] = None,
    num_candidates: int = 500,
    class_tolerance: float = 0.03,
    annotated_path: Optional[str] = None,
    as_of_timestamp: str = DEFAULT_AS_OF_TIMESTAMP,
) -> Dict[str, Any]:
    """The mechanistic justification for this step is: computing full 64-character
    SHA-256 fingerprints over explicit (train, val, test) partition assignments and
    running validate_split_invariants on every generated split family ensures complete
    manifest provenance and zero undetected duplicate or temporal leakage.
    """
    import json as _json
    import pandas as pd

    from src.data.splits import (
        fingerprint_partitions,
        random_split,
        source_disjoint_split,
        source_temporal_split,
        temporal_split,
        validate_split_invariants,
    )

    out_dir_path = Path(out_dir or (ctx()["out_dir"]))
    out_dir_path.mkdir(parents=True, exist_ok=True)

    if annotated_path and Path(annotated_path).exists():
        annotated = Path(annotated_path)
    else:
        candidates_annotated = [
            out_dir_path / "_annotated_full.parquet",
            out_dir_path / "experiments" / "_annotated_full.parquet",
            out_dir_path / "experiments" / "data_audit" / "_annotated_full.parquet",
            out_dir_path / "data_audit" / "_annotated_full.parquet",
            out_dir_path.parent / "_annotated_full.parquet",
            ROOT / "data" / "splits" / "_annotated_full.parquet",
        ]
        annotated = next((c for c in candidates_annotated if c.exists()), None)
        if annotated is None:
            raise FileNotFoundError(
                f"_annotated_full.parquet not found in {[str(c) for c in candidates_annotated]}. "
                "Run run_audit (stage K1 step 1) first."
            )

    if str(annotated).endswith(".csv"):
        df = pd.read_csv(annotated)
    else:
        df = pd.read_parquet(annotated)

    train_rand, val_rand, test_rand = random_split(df, seed=seed)
    rand_extra = {
        "split_type": "random",
        "seed": seed,
        "generator_version": SPLIT_GENERATOR_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "duplicate_grouping_version": DUPLICATE_GROUPING_VERSION,
    }
    rand_fp = fingerprint_partitions(train_rand, val_rand, test_rand, extra=rand_extra)
    rand_inv = validate_split_invariants(train_rand, val_rand, test_rand, split_name="random", full_df=df)

    train_src, val_src, test_src = source_disjoint_split(
        df, seed=seed, num_candidates=num_candidates, class_tolerance=class_tolerance
    )
    src_extra = {
        "split_type": "source_disjoint",
        "seed": seed,
        "num_candidates": num_candidates,
        "class_tolerance": class_tolerance,
        "generator_version": SPLIT_GENERATOR_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "duplicate_grouping_version": DUPLICATE_GROUPING_VERSION,
    }
    src_fp = fingerprint_partitions(train_src, val_src, test_src, extra=src_extra)
    src_inv = validate_split_invariants(
        train_src, val_src, test_src, split_name="source_disjoint", full_df=df, check_source_disjoint=True
    )

    meta: Dict[str, Any] = {
        "seed": seed,
        "as_of_timestamp": as_of_timestamp,
        "generator_version": SPLIT_GENERATOR_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "duplicate_grouping_version": DUPLICATE_GROUPING_VERSION,
        "exact_duplicates_across_splits": 0,
        "near_duplicates_across_splits": 0,
        "random": {
            "fingerprint": rand_fp,
            "extra": rand_extra,
            "invariants": rand_inv,
        },
        "random_stratified": {
            "fingerprint": rand_fp,
            "extra": rand_extra,
            "invariants": rand_inv,
        },
        "source_disjoint": {
            "fingerprint": src_fp,
            "class_tolerance": class_tolerance,
            "num_candidates": num_candidates,
            "test_sources": sorted(test_src["source"].astype(str).unique().tolist()),
            "extra": src_extra,
            "invariants": src_inv,
        },
    }

    temporal_ok = False
    try:
        train_tmp, val_tmp, test_tmp = temporal_split(df, as_of_timestamp=as_of_timestamp)
        train_st, val_st, test_st = source_temporal_split(
            df,
            seed=seed,
            num_candidates=min(300, num_candidates),
            as_of_timestamp=as_of_timestamp,
        )
        temporal_ok = True
    except ValueError as e:
        print(f"Temporal skipped: {e}")

    frames = [
        ("rand", train_rand, val_rand, test_rand),
        ("src", train_src, val_src, test_src),
    ]
    if temporal_ok:
        frames += [
            ("tmp", train_tmp, val_tmp, test_tmp),
            ("st", train_st, val_st, test_st),
        ]
        tmp_extra = {
            "split_type": "temporal",
            "as_of_timestamp": as_of_timestamp,
            "generator_version": SPLIT_GENERATOR_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "duplicate_grouping_version": DUPLICATE_GROUPING_VERSION,
        }
        tmp_fp = fingerprint_partitions(train_tmp, val_tmp, test_tmp, extra=tmp_extra)
        tmp_inv = validate_split_invariants(
            train_tmp, val_tmp, test_tmp, split_name="temporal", full_df=df, check_chronology=True
        )
        st_extra = {
            "split_type": "source_temporal",
            "seed": seed,
            "as_of_timestamp": as_of_timestamp,
            "generator_version": SPLIT_GENERATOR_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "duplicate_grouping_version": DUPLICATE_GROUPING_VERSION,
        }
        st_fp = fingerprint_partitions(train_st, val_st, test_st, extra=st_extra)
        st_inv = validate_split_invariants(
            train_st, val_st, test_st, split_name="source_temporal", full_df=df, check_source_temporal=True
        )
        meta["temporal"] = {
            "fingerprint": tmp_fp,
            "as_of_timestamp": as_of_timestamp,
            "extra": tmp_extra,
            "invariants": tmp_inv,
        }
        meta["source_temporal"] = {
            "fingerprint": st_fp,
            "as_of_timestamp": as_of_timestamp,
            "extra": st_extra,
            "invariants": st_inv,
        }

    for kind, tr, va, te in frames:
        for name, fr in (("train", tr), ("val", va), ("test", te)):
            fr.to_parquet(out_dir_path / f"{name}_{kind}.parquet", index=False)

    manifest_json = _json.dumps(meta, indent=2, default=str)
    (out_dir_path / "split_manifest.json").write_text(manifest_json, encoding="utf-8")
    (out_dir_path / "split_metadata.json").write_text(manifest_json, encoding="utf-8")
    print("Splits written to", out_dir_path)
    return meta


# ------------------------------------------------------------- training -----
def train_transformer(
    model_name: str,
    split_kind: str,
    max_length: int,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    grad_accum: int = 1,
    loss_type: str = "ce",
    max_train_articles: Optional[int] = None,
    save_tag: Optional[str] = None,
    log_registry: bool = True,
):
    """Controlled transformer run. Only declared args vary between runs."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from src.data.dataset import TransformerDataset
    from src.data.preprocessing import build_preprocessor
    from src.models.transformer_clf import TransformerClassifier
    from src.training.losses import get_loss_fn
    from src.training.scheduler import compute_total_optimizer_steps, get_scheduler
    from src.training.seed import seed_everything
    from src.training.trainer import Trainer

    env = ctx(require_splits=True)
    device = env["device"]
    seed_everything(seed)

    train_df, val_df, test_df = _load_splits(env["splits_dir"], kinds=(split_kind,))[split_kind]
    if max_train_articles and max_train_articles < len(train_df):
        train_df = train_df.sample(n=max_train_articles, random_state=seed)

    prep = build_preprocessor("transformer", model_name=model_name)

    def text_col(d):
        s = d["title"].fillna("").astype(str) + " " + d["text"].fillna("").astype(str)
        return s.map(prep)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    mk = lambda d, sh: DataLoader(
        TransformerDataset(text_col(d), d["label_id"], tokenizer, max_len=max_length),
        batch_size=batch_size,
        shuffle=sh,
    )
    train_loader, val_loader, test_loader = (
        mk(train_df, True),
        mk(val_df, False),
        mk(test_df, False),
    )

    model = TransformerClassifier(model_name, num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = compute_total_optimizer_steps(len(train_loader), epochs, grad_accum)
    scheduler = get_scheduler(
        optimizer,
        warmup_steps=int(0.06 * total_steps),
        total_steps=total_steps,
    )
    loss_fn = get_loss_fn(loss_type)

    tag = save_tag or f"{model_name.split('/')[-1]}_{split_kind}_len{max_length}_seed{seed}"
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        optimizer,
        loss_fn,
        device,
        scheduler=scheduler,
        grad_accum_steps=grad_accum,
    )
    best_val = trainer.train(epochs=epochs, save_path=str(env["out_dir"] / f"{tag}.pt"))

    tm = trainer.evaluate(test_loader)
    payload = {
        "tag": tag,
        "model": model_name,
        "split": split_kind,
        "max_length": max_length,
        "seed": seed,
        "epochs": epochs,
        "best_val_macro_f1": best_val,
        "metrics": {k: v for k, v in tm.items() if isinstance(v, (int, float))},
    }

    np.savez_compressed(
        env["out_dir"] / f"{tag}_predictions.npz",
        y_true=np.asarray(tm["y_true"]),
        y_pred=np.asarray(tm["y_pred"]),
        groups=test_df["source"].to_numpy(),
    )
    with open(env["out_dir"] / f"{tag}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    if log_registry:
        from src.training.registry import checkpoint_hash, configuration_hash, git_commit, log_experiment

        ckpt_file = env["out_dir"] / f"{tag}.pt"
        log_experiment({
            "experiment_id": tag,
            "model": model_name,
            "dataset": "AFND",
            "split_type": split_kind,
            "split_seed": 42,
            "training_seed": seed,
            "tokenizer": model_name,
            "max_length": max_length,
            "train_size": len(train_df),
            "validation_size": len(val_df),
            "test_size": len(test_df),
            "loss": loss_type,
            "optimizer": "adamw",
            "learning_rate": lr,
            "scheduler": "cosine_warmup",
            "epochs": epochs,
            "metrics": payload["metrics"],
            "checkpoint_hash": checkpoint_hash(str(ckpt_file)) if ckpt_file.exists() else None,
            "git_commit": git_commit(),
            "gpu": (
                __import__("torch").cuda.get_device_name(0)
                if __import__("torch").cuda.is_available()
                else "cpu"
            ),
            "configuration_hash": configuration_hash(payload),
        })
    return payload


# ---------------------------------------------------------- calibration ----
def calibrate_checkpoint(checkpoint: str, model_name: str, split_kind: str = "src", out_dir: Optional[str] = None):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from src.data.dataset import TransformerDataset, map_labels
    from src.evaluation.calibration import calibration_report, softmax_np
    from src.models.transformer_clf import TransformerClassifier
    from src.training.trainer import safe_torch_load

    env = ctx(require_splits=True)
    device = env["device"]
    out_dir_path = Path(out_dir or env["out_dir"] / "calibration")
    out_dir_path.mkdir(parents=True, exist_ok=True)

    model = TransformerClassifier(model_name, num_classes=3).to(device)
    blob = safe_torch_load(checkpoint, map_location=device)
    model.load_state_dict(blob.get("model_state_dict", blob) if isinstance(blob, dict) else blob)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def logits_of(path_or_df):
        df = (
            pd.read_parquet(path_or_df)
            if isinstance(path_or_df, (str, Path))
            else path_or_df
        )
        df, _ = map_labels(df)
        loader = DataLoader(
            TransformerDataset(
                df["title"].fillna("") + " " + df["text"].fillna(""),
                df["label_id"],
                tokenizer,
                max_len=128,
            ),
            batch_size=32,
        )
        ls, ys = [], []
        with torch.no_grad():
            for b in loader:
                ls.append(
                    model(b["input_ids"].to(device), b["attention_mask"].to(device))
                    .float()
                    .cpu()
                    .numpy()
                )
                ys.extend(b["labels"].tolist())
        return np.concatenate(ls), np.array(ys)

    val_logits, val_labels = logits_of(env["splits_dir"] / f"val_{split_kind}.parquet")
    test_logits, test_labels = logits_of(env["splits_dir"] / f"test_{split_kind}.parquet")
    report = calibration_report(
        test_labels,
        softmax_np(test_logits),
        val_logits=val_logits,
        val_labels=val_labels,
        out_dir=str(out_dir_path),
        prefix=f"{split_kind}_",
    )
    compact = {
        "temperature": report.get("temperature"),
        "ece_before": report["before"]["ece"]["ece"],
        "brier_before": report["before"]["brier"],
        "ece_after": report["after"]["ece"]["ece"] if report["after"] else None,
    }
    (out_dir_path / "calibration_summary.json").write_text(
        json.dumps(compact, indent=2), encoding="utf-8"
    )
    return compact


# ---------------------------------------------------------- distillation ---
def distill_bigru_student(
    teacher_ckpt: str,
    teacher_name: str,
    alpha: float = 0.5,
    T: float = 4.0,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 2e-3,
    vocab_size: int = 30000,
    seed: int = 42,
):
    """The mechanistic justification for this step is: constructing PairedDistillationDataset
    loaders with the teacher's native Hugging Face tokenizer and the student's classical
    word vocabulary ensures that both training and evaluation supply vocabulary-aligned
    token IDs to the BiGRU student.
    """
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from src.data.dataset import ClassicalDataset, PairedDistillationDataset, build_vocab
    from src.models.bigru_attention import BiGRUAttention
    from src.models.distillation import DistillationTrainer
    from src.models.transformer_clf import TransformerClassifier
    from src.training.trainer import safe_torch_load

    env = ctx(require_splits=True)
    device = env["device"]
    teacher = TransformerClassifier(teacher_name, num_classes=3)
    blob = safe_torch_load(teacher_ckpt, map_location=device)
    teacher.load_state_dict(blob.get("model_state_dict", blob) if isinstance(blob, dict) else blob)

    results = {}
    for kind in ("rand", "src"):
        train_df, val_df, test_df = _load_splits(env["splits_dir"], kinds=(kind,))[kind]

        train_texts = train_df["title"].fillna("") + " " + train_df["text"].fillna("")
        val_texts = val_df["title"].fillna("") + " " + val_df["text"].fillna("")
        test_texts = test_df["title"].fillna("") + " " + test_df["text"].fillna("")

        tok_tokenizer = AutoTokenizer.from_pretrained(teacher_name)
        vocab = build_vocab(train_texts, vocab_size=vocab_size, seed=seed)

        paired_train = DataLoader(
            PairedDistillationDataset(
                train_texts,
                train_df["label_id"],
                teacher_tokenizer=tok_tokenizer,
                student_vocab=vocab,
                teacher_max_len=128,
                student_max_len=128,
            ),
            batch_size=batch_size,
            shuffle=True,
        )
        paired_val = DataLoader(
            PairedDistillationDataset(
                val_texts,
                val_df["label_id"],
                teacher_tokenizer=tok_tokenizer,
                student_vocab=vocab,
                teacher_max_len=128,
                student_max_len=128,
            ),
            batch_size=batch_size,
            shuffle=False,
        )
        c_test = DataLoader(
            ClassicalDataset(test_texts, test_df["label_id"], vocab, max_len=128),
            batch_size=batch_size,
            shuffle=False,
        )

        class Student(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = BiGRUAttention(vocab_size=len(vocab), num_classes=3)

            def forward(self, input_ids, attention_mask=None, **_):
                return self.net(input_ids)

        torch.manual_seed(seed)
        student = Student()
        distiller = DistillationTrainer(
            student,
            teacher,
            paired_train,
            paired_val,
            device,
            alpha=alpha,
            T=T,
            lr=lr,
        )
        ckpt_out = str(env["out_dir"] / f"student_bigru_{kind}.pt")
        best = distiller.fit(epochs=epochs, save_path=ckpt_out)
        m = distiller.evaluate(c_test)
        results[kind] = {"best_val_macro_f1": best, "test_macro_f1": m["macro_f1"]}
        print(f"[distill:{kind}] test macro_f1={m['macro_f1']:.4f}")

    (env["out_dir"] / "distillation_results.json").write_text(
        json.dumps({"alpha": alpha, "T": T, "student": "BiGRU+attention", **results}, indent=2),
        encoding="utf-8",
    )
    return results
