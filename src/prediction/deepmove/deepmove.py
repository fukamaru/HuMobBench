import os
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence, Optional, NamedTuple

import torch
from torch import Tensor, nn

from .module import (
    pad_ragged, FeatureEmbedding, HistoricalAttention, HistoricalEncoder
)


@dataclass(frozen=True)
class MobilityFeature:
    name: str
    path: str | Path
    dtype: str
    discrete: bool
    vocab_size: int
    channel_size: int
    hidden_size: int


class SessionIndex:
    def __init__(
            self, 
            user_ids: np.ndarray,
            starts: np.ndarray,
            ends: np.ndarray,
            session_order: np.ndarray | None = None
    ):
        pass
        


class DeepMoveSample(NamedTuple):
    current: Tensor
    history: Tensor
    target: Tensor
    user_id: int
    session_id: int


class DeepMoveBatch(NamedTuple):
    current: Tensor
    history: Tensor
    current_lengths: Tensor
    history_lengths: Tensor
    target: Tensor
    user_id: Tensor
    session_id: Tensor

    @property
    def offsets(self) -> Tensor:
        return torch.cat(
            [
                self.current_lengths.new_zeros(1),
                self.current_lengths.cumsum(dim=0)
            ]
        )

    def to(
            self, 
            device: torch.device | str,
            non_blocking: bool = True
    ):
        return DeepMoveBatch(
            current=self.current.to(
                device, non_blocking=non_blocking
            ),
            history=self.history.to(
                device, non_blocking=non_blocking
            ),
            current_lengths=self.current_lengths,
            history_lengths=self.history_lengths,
            target=self.target.to(
                device, non_blocking=non_blocking
            ),
            user_id=self.user_id.to(
                device, non_blocking=non_blocking
            ),
            session_id=self.session_id
        )


def collate_fn(
        samples: Sequence[DeepMoveSample]
) -> DeepMoveBatch:
    if not samples:
        raise ValueError("Empty batch")

    return DeepMoveBatch(
        current=torch.cat([
            s.current for s in samples
        ], dim=0),

        history=torch.cat([
            s.history for s in samples
        ], dim=0),

        current_lengths=torch.tensor([
            len(s.current) for s in samples
        ], dtype=torch.long),

        history_lengths=torch.tensor([
            len(s.history) for s in samples
        ], dtype=torch.long),

        target=torch.cat([
            s.target for s in samples
        ], dim=0),

        user_id=torch.tensor([
            s.user_id for s in samples
        ], dtype=torch.long),

        session_id=torch.tensor([
            s.session_id for s in samples
        ], dtype=torch.long)
    )


class DeepMove(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            embed_layer: nn.Module,
            pred_head: nn.Module,
            *,
            use_user_emb: bool = False,
            dropout: float = 0.1
    ) -> None:
        super().__init__()

        self.embedding = embed_layer
        self.pred_head = pred_head

        self.current_encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        self.history_encoder = HistoricalEncoder(
            hidden_size=hidden_size,
            dropout=dropout
        )

        self.attention = HistoricalAttention(
            hidden_size=hidden_size
        )

        self.user_embedding = (
            nn.Embedding(hidden_size)
            if use_user_emb
            else None
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
            self,
            batch: DeepMoveBatch
    ) -> Tensor:

        h_cur = self.embedding(batch.current)
        h_cur, mask_cur = pad_ragged(
            h_cur, batch.current_lengths
        )

        query, _ = self.current_encoder(
            self.dropout(h_cur)
        )

        h_his = self.embedding(batch.history)
        h_his, mask_his = self.history_encoder(
            x=h_his,
            lengths=batch.history_lengths
        )

        context = self.attention(
            query,
            h_his,
            mask_his
        )

        query = query[mask_cur]
        context = context[mask_cur]
        fused = [query, context]

        if self.user_embedding is not None:
            uid = self.user_embedding(batch.user_id)
            uid = torch.repeat_interleave(
                uid,
                batch.current_lengths.to(uid.device),
                dim=0,
                output_size=batch.current.size(0)
            )
            fused.append(uid)

        logits = self.pred_head(
            self.dropout(
                torch.cat(fused, dim=-1)
            )
        )

        return logits
