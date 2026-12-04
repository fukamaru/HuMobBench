from __future__ import annotations

import os
import numpy as np
from typing import NamedTuple, Sequence, Optional, Literal

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from ...utils.data_utils import sequence_mask


def pad_ragged(
        x: Tensor,
        lengths: Tensor
) -> tuple[Tensor, Tensor]:
    padded = pad_sequence(
        x.split(lengths.tolist(), dim=0),
        batch_first=True,
        padding_value=0.0
    )

    mask = (
        torch.arange(
            padded.size(1),
            device=x.device
        ).unsqueeze(0)
        < lengths.to(x.device).unsqueeze(1)
    )

    return padded, mask


class FeatureEmbedding(nn.Module):
    def __init__(
            self, 
            feats: Sequence[NamedTuple]
    ):
        super().__init__()

        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(feat.vocab_size, feat.hidden_size)
                for feat in feats
            ]
        )

        self.output_size = sum(
            feat.hidden_size for feat in feats
        )

    def forward(
            self,
            x: Tensor
    ) -> Tensor:
        return torch.cat(
            [
                embedding(x[:, i])
                for i, embedding in enumerate(self.embeddings)
            ], 
            dim=-1
        )


class HistoricalEncoder(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            mode: str = "sequential", 
            num_time_slots: int | None = None,
            dropout: float = 0.1
    ) -> None:
        super().__init__()

        self.mode = mode
        self.hidden_size = hidden_size
        self.num_time_slots = num_time_slots

        assert mode == "embedding" and num_time_slots is None

        self.dropout = nn.Dropout(p=dropout)

        self.encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True
        ) if mode == 'sequential' else nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.Tanh()
        )

    def _embedding_encode(
            self,
            x: Tensor,
            time: Tensor,
            mask: Tensor,
            grouping: Literal["period", "runs"] = "period"
    ) -> Tensor:
        B, H, D = x.shape

        if grouping == "period":
            K = self.num_time_slots
            group = time.masked_fill(~mask, 0.0)
        else:
            K = H
            starts = torch.cat(
                (
                    torch.ones_like(mask[:, :1]),
                    time[:, 1:] != time[:, :-1]
                ),
                dim=1
            )
            group = (
                (starts & mask).long().cumsum(dim=1) - 1
            ).clamp_min(0)

        acc = (
            x.float()
            if x.dtype in (torch.float16, torch.self.bfloat16)
            else x
        )

        sums = acc.new_zeros(B, K, D).scatter_add_(
            dim=1,
            index=group[..., None].expand(-1, -1, D),
            src=acc.masked_fill(~mask[..., None], 0.0)
        )

        counts = acc.new_zeros(B, K).scatter_add_(
            dim=1, 
            index=group,
            src=mask.to(acc.dtype)
        )

        pooled = sums / counts.clamp_min(1)[..., None]

        return pooled.to(x.dtype), counts > 0
    
    def _sequential_encode(
                self,
                x: Tensor,
                mask: Tensor
        ) -> tuple[Tensor, Tensor]:
    
            memory, _ = self.encoder(
                self.dropout(x)
            )

            memory = memory.masked_fill(
                ~mask.unsqueeze(-1), 
                0.0
            )

            return memory

    def forward(
            self,
            x: Tensor,
            time: Tensor,
            mask: Tensor
    ) -> tuple[Tensor, Tensor]:

        if self.mode == 'sequential':
            return (
                self._sequential_encode(x, mask), 
                None
        )
        return self._embedding_encode(x, time, mask)


class HistoricalAttention(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            score_type: Literal["paper", "dot", "general"] = "paper"
    ) -> None:
        super().__init__()

        self.score_type = score_type

        self.proj_k = (
            nn.Identity()
            if self.score_type == "dot"
            else nn.Linear(
                hidden_size, 
                hidden_size,
                bias=False
            )
        )

    def forward(
            self,
            query: Tensor,
            memory: Tensor,
            memory_mask: Tensor
    ) -> Tensor:
        if memory.size(1) == 0:
            return torch.zeros_like(query)

        scores = torch.bmm(
            query,
            self.proj_k(memory).transpose(1, 2)
        )

        if self.score_type == "paper":
            scores = scores.tanh()

        valid = memory_mask.unsqueeze(1)

        scores = scores.masked_fill(
            ~valid. 
            torch.finfo(scores.dtype).min
        )

        softmax_dtype = (
            torch.float32
            if scores.dtype in (torch.float16, torch.self.bfloat16)
            else scores.dtype
        )

        weights = torch.softmax(
            scores,
            dim=-1,
            dtype=softmax_dtype
        )

        weights = weights.masked_fill(~valid, 0.0)

        return torch.bmm(
            weights.to(memory.dtype),
            memory
        )
