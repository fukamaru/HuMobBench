import os
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence, Optional, NamedTuple

import torch
from torch import Tensor, nn

from ...utils.data_utils import sequence_mask
from .module import (
    FeatureEmbedding, HistoricalAttention, HistoricalEncoder
)


class DeepMove(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            embed_layer: nn.Module,
            pred_head: nn.Module,
            mode: str,
            num_time_slots: int,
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
            mode=mode,
            num_time_slots=num_time_slots,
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
            current_loc: Tensor,
            current_time: Tensor,
            history_loc: Tensor,
            history_time: Tensor,
            current_lengths: Tensor,
            history_lengths: Tensor,
            user_ids: Tensor
    ) -> Tensor:
        """
        Params:
            - current_loc: [B, L] Tensor
            - current_time: [B, L] Tensor
            - history_loc: [B, H] Tensor
            - history_time: [B, H] Tensor
            - current_lengths: [B, ] Tensor
            - history_lengths: [B, ] Tensor
            - user_ids: [B, ] Tensor
        """

        current_x = self.embedding(current_loc, current_time)
        history_x = self.embedding(history_loc, history_time)

        current_mask = sequence_mask(current_lengths, current_loc.size(-1))
        history_mask = sequence_mask(history_lengths, history_loc.size(-1))

        query, _ = self.current_encoder(
            self.dropout(current_x)
        )

        if self.history_encoder.mode == "embedding":
            memory, history_mask = self.history_encoder(history_x, history_time, history_mask)
        else:
            memory, _ = self.history_encoder(history_x, history_mask)

        context = self.attention(
            query, 
            memory,
            history_mask
        )

        query = query.masked_fill(~current_mask, 0.0)
        context = context.masked_fill(~current_mask, 0.0)

        if self.user_embedding is not None:
            uid_emb = self.user_embedding(user_ids)
            uid_emb = torch.repeat_interleave(
                uid_emb,
                current_lengths.to(uid_emb.device),
                dim=0,
                output_size=current_loc.size(0)
            )
            fused = [query, context, uid_emb]
        else:
            fused = [query, context]

        return self.pred_head(
            self.dropout(
                torch.cat(fused, dim=-1)
            )
        )
