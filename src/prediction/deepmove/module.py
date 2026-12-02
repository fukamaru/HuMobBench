from __future__ import annotations

import os
import numpy as np
from typing import NamedTuple, Sequence, Optional, Literal

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_sequence


def pad_ragged(
        x: Tensor,
        lengths: Tensor
) -> tuple[Tensor, Tensor]:
    padded = pack_sequence(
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
            num_slots: int,
            mode: str = "sequential", 
            dropout: float = 0.1
    ) -> None:
        super().__init__()

        self.mode = mode
        self.hidden_size = hidden_size
        self.num_slots = num_slots

        self.dropout = nn.Dropout(p=dropout)

        self.encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True
        ) if mode == 'sequential' else nn.Linear(hidden_size, hidden_size)

    def _embedding_encode(
            self,
            x: Tensor,
            lengths: Tensor,
            slots: Tensor
    ) -> tuple[Tensor, Tensor]:
        B = lengths.numel()
        K = self.num_slots
        N, E = x.shape

        owner = torch.repeat_interleave(
            torch.arange(B, device=x.device),
            lengths.to(x.device),
            output_size=N
        )

        group = owner * K + slots

        acc = (
            x.float()
            if x.dtype in (torch.float16, torch.bfloat16)
            else x
        )

        sums = acc.new_zeros(
            B * K, E
        ).index_add_(
            0, group, acc
        )

        counts = acc.new_zeros(
            B * K
        ).index_add_(
            0, group, acc.new_ones(N)
        )

        means = sums / counts.clamp_min(1).unsqueeze(-1)

        memory = torch.tanh(
            self.encoder(means.to(x.dtype))
        ).reshape(B, K, self.hidden_size)

        mask = counts.reshape(B, K) > 0

        memory = memory.masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )

        return memory, mask
    
    def _sequential_encode(
                self,
                x: Tensor,
                lengths: Tensor
        ) -> tuple[Tensor, Tensor]:
            x_padded, mask = pad_ragged(x, lengths)
    
            memory, _ = self.encoder(
                self.dropout(x_padded)
            )

            memory = memory.masked_fill(
                ~mask.unsqueeze(-1), 
                0.0
            )

            return memory, mask

    def forward(
            self,
            x: Tensor,
            lengths: Tensor,
            slots: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        B = lengths.numel()

        if x.size(0) == 0:
            return (
                x.new_zeros(B, 0, self.hidden_size),
                torch.zeros(
                    B, 0,
                    dtype=torch.bool,
                    device=x.device
                )
            )

        if self.mode == 'sequential':
            return self._sequential_encode(x, lengths)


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
