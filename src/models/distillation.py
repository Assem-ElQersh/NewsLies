import inspect
import os
import torch
import torch.nn as nn

from src.training.losses import distillation_loss


class SmallTransformerStudent(nn.Module):
    """Compact HF-encoder student."""

    def __init__(self, model_name: str, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls))


def freeze_bottom_layers(model: nn.Module, n_layers_to_freeze: int):
    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layer", None) or getattr(encoder, "encoder", None)
    layers = getattr(layers, "layer", None) if layers is not None else None
    if layers is not None:
        for layer in list(layers)[:n_layers_to_freeze]:
            for p in layer.parameters():
                p.requires_grad = False


class DistillationTrainer:
    """The mechanistic justification for this step is: decoupling teacher and student
    token representations via paired batch routing allows a subword-tokenized Transformer
    teacher to supervise a word-indexed BiGRU student without vocabulary ID mismatch or
    out-of-bounds embedding lookups.
    """

    def __init__(
        self,
        student,
        teacher,
        train_loader,
        val_loader,
        device,
        alpha: float = 0.5,
        T: float = 4.0,
        lr: float = 2e-3,
        max_grad_norm: float = 1.0,
        use_amp: bool = True,
        monitor: str = "macro_f1",
    ):
        self.student = student.to(device)
        self.teacher = teacher.to(device)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.alpha = alpha
        self.T = T
        self.max_grad_norm = max_grad_norm
        self.use_amp = use_amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.student.parameters() if p.requires_grad], lr=lr
        )
        self.monitor = monitor
        self.history = []
        self.save_path = None

    def _unpack_paired_batch(self, batch):
        """Extract teacher and student inputs from either PairedDistillationDataset,
        TransformerDataset, or ClassicalDataset tuple batches.
        """
        if isinstance(batch, dict):
            if "teacher_input_ids" in batch and "student_input_ids" in batch:
                t_ids = batch["teacher_input_ids"].to(self.device)
                t_mask = batch["teacher_attention_mask"].to(self.device)
                s_ids = batch["student_input_ids"].to(self.device)
                s_mask = (
                    batch["student_attention_mask"].to(self.device)
                    if "student_attention_mask" in batch and batch["student_attention_mask"] is not None
                    else None
                )
                labels = batch["labels"].to(self.device)
                return t_ids, t_mask, s_ids, s_mask, labels
            if "input_ids" in batch:
                ids = batch["input_ids"].to(self.device)
                mask = (
                    batch["attention_mask"].to(self.device)
                    if "attention_mask" in batch and batch["attention_mask"] is not None
                    else None
                )
                labels = batch["labels"].to(self.device)
                return ids, mask, ids, mask, labels
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            s_ids, labels = batch
            s_ids = s_ids.to(self.device)
            labels = labels.to(self.device)
            return None, None, s_ids, None, labels
        raise ValueError(f"Unsupported distillation batch format: {type(batch)}")

    def _forward_student(self, student_ids, student_mask=None):
        sig = inspect.signature(self.student.forward)
        params = list(sig.parameters.values())
        accepts_varargs = any(
            p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            for p in params
        )
        if accepts_varargs or len(params) >= 2:
            return self.student(student_ids, student_mask)
        return self.student(student_ids)

    def train_epoch(self):
        self.student.train()
        self.teacher.eval()
        total = 0.0
        for batch in self.train_loader:
            t_ids, t_mask, s_ids, s_mask, labels = self._unpack_paired_batch(batch)
            if t_ids is None:
                raise ValueError(
                    "Distillation training requires teacher_input_ids (use PairedDistillationDataset)."
                )
            with torch.no_grad():
                with torch.autocast(self.device.type, enabled=self.use_amp):
                    teacher_logits = self.teacher(t_ids, t_mask).float()
            with torch.autocast(self.device.type, enabled=self.use_amp):
                student_logits = self._forward_student(s_ids, s_mask).float()
            loss, _, _ = distillation_loss(
                student_logits, teacher_logits, labels, self.alpha, self.T
            )
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total += loss.item()
        return total / max(1, len(self.train_loader))

    @torch.no_grad()
    def evaluate(self, loader):
        from src.evaluation.metrics import compute_metrics

        self.student.eval()
        preds, labels_all = [], []
        for batch in loader:
            _, _, s_ids, s_mask, labels = self._unpack_paired_batch(batch)
            out = self._forward_student(s_ids, s_mask)
            preds.extend(out.argmax(dim=1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
        return compute_metrics(labels_all, preds)

    def fit(self, epochs: int, save_path: str = "student_best.pt", patience: int = 3):
        self.save_path = save_path
        best = -float("inf")
        patience_counter = 0
        best_state = None
        for epoch in range(epochs):
            tl = self.train_epoch()
            m = self.evaluate(self.val_loader)
            score = m[self.monitor]
            improved = (not torch.isnan(torch.tensor(score))) and (score > best)
            if improved:
                best = score
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.student.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1
            print(
                f"[distill] Epoch {epoch + 1}/{epochs} | loss {tl:.4f} | "
                f"val {self.monitor} {score:.4f}{' *' if improved else ''}"
            )
            if patience_counter >= patience:
                print(f"Early stopping (best epoch {epoch + 1 - patience_counter}).")
                break
        if best_state is None:
            raise RuntimeError("Distillation failed to produce a valid improving student checkpoint.")
        self.student.load_state_dict(best_state)
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            torch.save(
                {"model_state_dict": best_state, "val_" + self.monitor: float(best)},
                save_path,
            )
        return best
