import os
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.amp import GradScaler, autocast

from src.evaluation.metrics import compute_metrics
from src.training.registry import Timer, checkpoint_hash, git_commit, log_experiment


def safe_torch_load(path: str, map_location: Any = "cpu", weights_only: bool = True) -> Any:
    """The mechanistic justification for this step is: loading serialized checkpoints
    with weights_only=True by default mitigates arbitrary pickle execution while
    supporting tensor state dicts and primitive metadata.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location=map_location)


class Trainer:
    """Unified training loop for classical and transformer models.

    Features: mixed precision, exact-window gradient accumulation normalization,
    gradient clipping, warmup+cosine scheduler, early stopping on validation Macro-F1,
    stale-checkpoint protection, and checkpoint hashing.
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        loss_fn,
        device,
        scheduler=None,
        grad_accum_steps: int = 1,
        max_grad_norm: float = 1.0,
        monitor: str = "macro_f1",
        monitor_mode: str = "max",
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = max_grad_norm
        self.monitor = monitor
        self.monitor_mode = monitor_mode
        self.device = device
        self.use_amp = use_amp and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)
        self.history = []
        self.optimizer_steps_taken = 0

    def _unpack(self, batch):
        if isinstance(batch, dict) and "input_ids" in batch:
            return (
                batch["input_ids"].to(self.device),
                batch["attention_mask"].to(self.device),
                batch["labels"].to(self.device),
                "transformer",
            )
        inputs, labels = batch
        return inputs.to(self.device), None, labels.to(self.device), "classical"

    def train_epoch(self) -> float:
        """The mechanistic justification for this step is: normalizing each micro-batch
        loss by the exact number of micro-batches in its accumulation window (rather than
        a fixed grad_accum_steps divisor) eliminates gradient down-scaling bias on final
        incomplete accumulation windows.
        """
        self.model.train()
        total_loss, n_batches = 0.0, 0
        num_total_batches = len(self.train_loader)
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader):
            window_start = (step // self.grad_accum_steps) * self.grad_accum_steps
            window_end = min(window_start + self.grad_accum_steps, num_total_batches)
            window_size = max(1, window_end - window_start)

            input_ids, mask, labels, kind = self._unpack(batch)
            with autocast(self.device.type, enabled=self.use_amp):
                outputs = (
                    self.model(input_ids, mask)
                    if kind == "transformer"
                    else self.model(input_ids)
                )
                raw_loss = self.loss_fn(outputs, labels)
                scaled_loss = raw_loss / window_size

            self.scaler.scale(scaled_loss).backward()

            if (step + 1) % self.grad_accum_steps == 0 or (step + 1) == num_total_batches:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.optimizer_steps_taken += 1
                if self.scheduler:
                    self.scheduler.step()

            total_loss += float(raw_loss.item())
            n_batches += 1

        return total_loss / max(1, n_batches)

    @torch.no_grad()
    def evaluate(self, loader) -> Dict[str, Any]:
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []
        total_loss, n_batches = 0.0, 0

        for batch in loader:
            input_ids, mask, labels, kind = self._unpack(batch)
            with autocast(self.device.type, enabled=self.use_amp):
                outputs = (
                    self.model(input_ids, mask)
                    if kind == "transformer"
                    else self.model(input_ids)
                )
                loss = self.loss_fn(outputs, labels)
            total_loss += float(loss.item())
            n_batches += 1
            probs = torch.softmax(outputs.float(), dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_probs.extend(probs)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().tolist())

        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds),
            y_prob=np.array(all_probs) if all_probs else None,
        )
        metrics["loss"] = total_loss / max(1, n_batches)
        metrics["y_true"] = np.array(all_labels)
        metrics["y_pred"] = np.array(all_preds)
        metrics["y_prob"] = np.array(all_probs) if all_probs else None
        return metrics

    def save_checkpoint(self, path: str, epoch: int, val_metrics: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        clean_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save(
            {
                "model_state_dict": clean_state,
                "epoch": int(epoch),
                "val_metrics": {
                    k: (float(v) if isinstance(v, (int, float, np.number)) else str(v))
                    for k, v in val_metrics.items()
                    if isinstance(v, (int, float, str, np.number))
                },
            },
            path,
        )

    def train(
        self,
        epochs: int,
        save_path: str = "best_model.pt",
        patience: int = 3,
        registry_entry: Optional[Dict[str, Any]] = None,
    ) -> float:
        """The mechanistic justification for this step is: tracking current-run checkpoint
        creation and rejecting NaN/non-improving training runs prevents silent fallback to
        stale checkpoints left on disk by earlier experiments.
        """
        best_score = -float("inf") if self.monitor_mode == "max" else float("inf")
        patience_counter, best_epoch = 0, 0
        saved_in_current_run = False

        for epoch in range(epochs):
            with Timer() as t:
                train_loss = self.train_epoch()
                val_metrics = self.evaluate(self.val_loader)

            score = val_metrics[self.monitor]
            is_valid = (
                score is not None
                and isinstance(score, (int, float, np.number))
                and not np.isnan(score)
                and np.isfinite(score)
            )
            improved = False
            if is_valid:
                improved = (
                    score > best_score
                    if self.monitor_mode == "max"
                    else score < best_score
                )
            marker = ""
            if improved:
                best_score, best_epoch = float(score), epoch + 1
                self.save_checkpoint(save_path, epoch + 1, val_metrics)
                saved_in_current_run = True
                patience_counter = 0
                marker = " *"
            else:
                patience_counter += 1

            row = {
                "epoch": epoch + 1,
                "train_loss": round(float(train_loss), 4) if np.isfinite(train_loss) else float("nan"),
                "val_loss": round(float(val_metrics["loss"]), 4) if np.isfinite(val_metrics["loss"]) else float("nan"),
                "val_macro_f1": round(float(val_metrics["macro_f1"]), 4) if np.isfinite(val_metrics["macro_f1"]) else float("nan"),
                "seconds": round(t.seconds, 1),
            }
            self.history.append(row)
            print(
                f"Epoch {epoch + 1}/{epochs} | Train Loss: {train_loss:.4f} "
                f"| Val Loss: {val_metrics['loss']:.4f} "
                f"| Val {self.monitor}: {score:.4f}{marker}"
            )

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1} (best epoch {best_epoch}).")
                break

        if not saved_in_current_run or best_epoch == 0:
            raise RuntimeError(
                f"Training failed to produce a valid improving checkpoint at '{save_path}' "
                "(validation monitor was NaN or never improved)."
            )

        ckpt = safe_torch_load(save_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if registry_entry:
            entry = dict(registry_entry)
            entry.update({
                "epochs": epochs,
                "best_epoch": best_epoch,
                "metrics": {"best_val_" + self.monitor: best_score},
                "checkpoint_hash": checkpoint_hash(save_path) if os.path.exists(save_path) else None,
                "git_commit": git_commit(),
                "runtime_seconds": sum(h["seconds"] for h in self.history),
            })
            try:
                log_experiment(entry)
            except Exception as e:
                print(f"Registry logging skipped: {e}")

        return best_score
