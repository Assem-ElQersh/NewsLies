from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChunkedBodyEncoder(nn.Module):
    """The mechanistic justification for this step is: wrapping every overlapping body
    window with dedicated leading [CLS] and trailing [SEP] tokens ensures that position 0
    of every chunk is a genuine classification token representation rather than an
    arbitrary mid-document subword token.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        chunk_len: int = 512,
        stride: int = 256,
        cls_token_id: Optional[int] = None,
        sep_token_id: Optional[int] = None,
        pad_token_id: int = 0,
    ):
        super().__init__()
        if chunk_len < 3:
            raise ValueError("chunk_len must be >= 3 to accommodate [CLS], content, and [SEP] tokens.")
        self.chunk_len = chunk_len
        self.stride = stride
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.pad_token_id = pad_token_id
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )

    def split_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cls_token_id: Optional[int] = None,
        sep_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """input_ids: [B, L] -> padded chunks [total_chunks, <=chunk_len] with [CLS]...[SEP], masks, counts."""
        n = self.chunk_len
        inner_n = max(1, n - 2)
        inner_s = max(1, min(self.stride, inner_n))
        pad_id = self.pad_token_id if pad_token_id is None else pad_token_id

        chunks_ids: List[torch.Tensor] = []
        chunks_mask: List[torch.Tensor] = []
        counts: List[int] = []
        device = input_ids.device
        dtype = input_ids.dtype

        for ids, mask in zip(input_ids, attention_mask):
            valid_len = int(mask.sum().item())
            valid_ids = ids[:valid_len] if valid_len > 0 else ids[:1]

            c_id = cls_token_id if cls_token_id is not None else self.cls_token_id
            s_id = sep_token_id if sep_token_id is not None else self.sep_token_id
            if c_id is None:
                c_id = int(valid_ids[0].item()) if len(valid_ids) > 0 else 101
            if s_id is None:
                s_id = int(valid_ids[-1].item()) if len(valid_ids) > 1 else 102

            # Strip outer [CLS] and [SEP] before windowing inner content tokens
            content = valid_ids
            if len(content) > 0 and int(content[0].item()) == c_id:
                content = content[1:]
            if len(content) > 0 and int(content[-1].item()) == s_id:
                content = content[:-1]

            cls_tensor = torch.tensor([c_id], dtype=dtype, device=device)
            sep_tensor = torch.tensor([s_id], dtype=dtype, device=device)

            if len(content) == 0:
                chunk = torch.cat([cls_tensor, sep_tensor], dim=0)
                cmask = torch.ones(len(chunk), dtype=attention_mask.dtype, device=device)
                kept = [(chunk, cmask)]
            else:
                starts = list(range(0, len(content), inner_s))
                kept = []
                for st in starts:
                    seg = content[st : st + inner_n]
                    if len(seg) == 0:
                        continue
                    chunk = torch.cat([cls_tensor, seg, sep_tensor], dim=0)
                    cmask = torch.ones(len(chunk), dtype=attention_mask.dtype, device=device)
                    kept.append((chunk, cmask))
                    if st + inner_n >= len(content):
                        break

            counts.append(len(kept))
            for cids, cmask in kept:
                chunks_ids.append(cids)
                chunks_mask.append(cmask)

        max_len = max(len(c) for c in chunks_ids)
        padded_ids = torch.full((len(chunks_ids), max_len), pad_id, dtype=dtype, device=device)
        padded_mask = torch.zeros((len(chunks_ids), max_len), dtype=attention_mask.dtype, device=device)
        for i, (c, m) in enumerate(zip(chunks_ids, chunks_mask)):
            padded_ids[i, : len(c)] = c
            padded_mask[i, : len(m)] = m
        return padded_ids, padded_mask, counts

    def pool_from_groups(self, chunk_embeddings: torch.Tensor, group_slices: List[Tuple[int, int]]) -> torch.Tensor:
        """group_slices: list of (start, end) ranges per document."""
        pooled = []
        attn_scores = self.attention(chunk_embeddings).squeeze(-1)
        for start, end in group_slices:
            scores = attn_scores[start:end]
            weights = F.softmax(scores, dim=0)
            emb = chunk_embeddings[start:end]
            pooled.append((weights.unsqueeze(1) * emb).sum(dim=0))
        return torch.stack(pooled)


class HierarchicalClassifier(nn.Module):
    """The mechanistic justification for this step is: overriding .train() to keep the
    frozen backbone permanently in .eval() mode prevents parent training loops from
    reactivating encoder dropout, ensuring deterministic chunk representations.
    """

    def __init__(
        self,
        encoder_name_or_model: Union[str, nn.Module],
        num_classes: int = 3,
        chunk_len: int = 512,
        stride: int = 256,
        dropout: float = 0.1,
        freeze_encoder: bool = True,
        cls_token_id: Optional[int] = None,
        sep_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ):
        super().__init__()
        if isinstance(encoder_name_or_model, nn.Module):
            self.encoder = encoder_name_or_model
        else:
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(encoder_name_or_model)

        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

        cfg = getattr(self.encoder, "config", None)
        hidden = getattr(cfg, "hidden_size", 768)
        resolved_cls = cls_token_id if cls_token_id is not None else getattr(cfg, "cls_token_id", getattr(cfg, "bos_token_id", None))
        resolved_sep = sep_token_id if sep_token_id is not None else getattr(cfg, "sep_token_id", getattr(cfg, "eos_token_id", None))
        resolved_pad = pad_token_id if pad_token_id is not None else (getattr(cfg, "pad_token_id", 0) or 0)

        self.chunker = ChunkedBodyEncoder(
            hidden_size=hidden,
            chunk_len=chunk_len,
            stride=stride,
            cls_token_id=resolved_cls,
            sep_token_id=resolved_sep,
            pad_token_id=resolved_pad,
        )
        self.title_proj = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden * 2, num_classes)

    def train(self, mode: bool = True):
        """Ensure frozen encoder stays in eval() mode even when outer model.train() is called."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def _encode_passages(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
        if self.freeze_encoder:
            self.encoder.eval()
        embs = []
        ctx = torch.no_grad() if self.freeze_encoder else torch.enable_grad()
        with ctx:
            for i in range(0, input_ids.size(0), batch_size):
                out = self.encoder(
                    input_ids=input_ids[i : i + batch_size],
                    attention_mask=attention_mask[i : i + batch_size],
                )
                embs.append(out.last_hidden_state[:, 0, :].float())
        return torch.cat(embs, dim=0)

    def forward(
        self,
        title_ids=None,
        title_mask=None,
        body_ids=None,
        body_mask=None,
        cached_body_embs=None,
        group_slices=None,
    ):
        if title_ids is None:
            raise ValueError("title_ids required")
        if self.freeze_encoder:
            self.encoder.eval()
        ctx = torch.no_grad() if self.freeze_encoder else torch.enable_grad()
        with ctx:
            t_out = self.encoder(input_ids=title_ids, attention_mask=title_mask)
        title_emb = t_out.last_hidden_state[:, 0, :]

        if cached_body_embs is not None:
            body_doc = self.chunker.pool_from_groups(
                cached_body_embs.to(title_emb.device), group_slices
            )
        elif body_ids is not None:
            chunk_ids, chunk_mask, counts = self.chunker.split_ids(body_ids, body_mask)
            all_chunk_embs = self._encode_passages(chunk_ids, chunk_mask)
            slices, pos = [], 0
            for c in counts:
                slices.append((pos, pos + c))
                pos += c
            body_doc = self.chunker.pool_from_groups(
                all_chunk_embs.to(title_emb.device), slices
            )
        else:
            raise ValueError("body_ids or cached_body_embs required")

        fused = torch.cat(
            [self.dropout(self.title_proj(title_emb)), self.dropout(body_doc)], dim=1
        )
        return self.classifier(fused)


@torch.no_grad()
def cache_body_embeddings(
    encoder,
    tokenizer,
    texts,
    chunk_len: int = 512,
    stride: int = 256,
    encode_batch: int = 16,
    device="cuda",
    progress_every: int = 500,
    max_input_tokens: int = 2048,
):
    """Pre-compute frozen chunk embeddings for a corpus with explicit [CLS]/[SEP] wrapping."""
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    chunker = ChunkedBodyEncoder(
        chunk_len=chunk_len,
        stride=stride,
        cls_token_id=cls_id,
        sep_token_id=sep_id,
        pad_token_id=pad_id,
    )
    encoder.eval()
    all_embs, slices = [], []
    pos = 0
    for n_done, text in enumerate(texts):
        enc = tokenizer(
            str(text),
            truncation=True,
            max_length=max_input_tokens,
            return_tensors="pt",
        )
        ids = enc["input_ids"].squeeze(0)
        mask = enc["attention_mask"].squeeze(0)
        cids, cmask, _ = chunker.split_ids(
            ids.unsqueeze(0).to(device),
            mask.unsqueeze(0).to(device),
            cls_token_id=cls_id,
            sep_token_id=sep_id,
            pad_token_id=pad_id,
        )
        embs = []
        for i in range(0, cids.size(0), encode_batch):
            out = encoder(
                input_ids=cids[i : i + encode_batch],
                attention_mask=cmask[i : i + encode_batch],
            )
            embs.append(out.last_hidden_state[:, 0, :].float().cpu())
        block = torch.cat(embs, dim=0)
        all_embs.append(block)
        slices.append((pos, pos + block.size(0)))
        pos += block.size(0)
        if (n_done + 1) % progress_every == 0:
            print(f"Cached embeddings {n_done + 1}/{len(texts)}")
    return torch.cat(all_embs, dim=0), slices
