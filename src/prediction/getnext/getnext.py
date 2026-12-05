import math

import torch
from torch import Tensor, nn

from .module import TrajFlowMap, Fusion, Time2Vec, TransitionAttention, GCN, PositionalEncoding


class GETNext(nn.Module):
    def __init__(
            self,
            graph: TrajFlowMap,
            num_users: int,
            loc_dim: int,
            context_dim: int,
            graph_dim: int | tuple,
            attn_dim: int,
            num_heads: int,
            num_layers: int,
            ffn_dim: int,
            max_len: int = 512,
            dropout: float | None = None
    ) -> None:
        super().__init__()

        self.graph = graph
        self.has_loc_category = graph.has_loc_category

        self.gcn = GCN(
            graph.x.size(-1),
            graph_dim,
            loc_dim,
            dropout
        )

        self.transition = TransitionAttention(
            graph.x.size(-1),
            attn_dim
        )

        self.user_embedding = nn.Embedding(num_users, loc_dim)
        self.time_embedding = Time2Vec(context_dim)

        self.loc_user_fusion = Fusion(loc_dim, loc_dim)

        hidden_size = 2 * loc_dim + context_dim

        if self.has_loc_category:
            self.category_embedding = nn.Embedding(
                graph.num_category, context_dim
            )

            self.time_cate_fusion = Fusion(
                context_dim, context_dim
            )

            hidden_size += context_dim

        else:
            self.category_embedding = None
            self.time_cate_fusion = None

        self.hidden_size = hidden_size

        self.pe = PositionalEncoding(
            hidden_size, max_len, dropout
        )

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        self.register_buffer(
            "causal_mask",
            torch.ones(
                max_len, max_len, dtype=torch.bool
            ).triu(diagonal=1),
            persistent=False
        )

        self.lm_head = nn.Linear(hidden_size, graph.vocab_size)
        self.time_head = nn.Linear(hidden_size, 1)
        self.cate_head = (
            nn.Linear(hidden_size, graph.num_category)
            if self.self.has_loc_category
            else None
        )

    def forward(
            self,
            locations: Tensor,
            times: Tensor,
            users: Tensor | None = None,
            last_only: bool = False
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        batch_size, seq_len = locations.shape

        padding_mask = locations.eq(-1)
        valid_mask = ~padding_mask

        valid_locations = locations.masked_fill(padding_mask, 0)
        times = times.masked_fill(padding_mask, 0.0)

        loc_emb = self.gcn(self.graph)[valid_locations]

        user_emb = self.user_embedding(users)
        user_emb = user_emb.unsqueeze(1).expand(-1, seq_len, -1)

        spatial_emb = self.loc_user_fusion(user_emb, loc_emb)

        temporal_emb = self.time_embedding(times)

        if self.has_loc_category:
            cat_ids = self.graph.category[valid_locations]
            cat_emb = self.category_embedding(cat_ids)

            temporal_emb = self.time_cate_fusion(temporal_emb, cat_emb)

        x = torch.cat(
            (spatial_emb, temporal_emb), dim=-1
        )

        x = self.pe(x * math.sqrt(self.hidden_size))

        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        hidden_states = self.encoder(
            x,
            self.causal_mask[:seq_len, :seq_len],
            src_key_padding_mask=padding_mask
        )

        hidden_states = hidden_states.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        if last_only:
            last_idx = valid_mask.sum(dim=1) - 1
            batch_idx = torch.arange(batch_size, device=hidden_states.device)

            hidden_states = hidden_states[batch_idx, last_idx]
            valid_locations = valid_locations[batch_idx, last_idx]
            valid_mask = valid_mask[batch_idx, last_idx]

        logits = self.transition(
            self.lm_head(hidden_states),
            valid_locations,
            self.graph
        )

        logits = logits.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        time_pred = self.time_head(hidden_states).squeeze(-1)
        time_pred = time_pred.masked_fill(~valid_mask, 0.0)

        category_logits = None
        if self.cate_head is not None:
            category_logits = self.cate_head(hidden_states)
            category_logits = category_logits.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        return (
            logits,
            time_pred,
            category_logits,
            valid_mask
        )
