import math

import torch
from torch import Tensor, nn


class GraphFlashback(nn.Module):
    def __init__(
            self,
            num_users: int, 
            vocab_size: int,
            adjacency: Tensor,
            pref_index: Tensor,
            pref_weight: Tensor,
            *,
            hidden_size: int = 10,
            lambda_s: float,
            lambda_t: float = 0.1,
            chunk_size: int = 64,
            rnn_type: str = "rnn",
    ) -> None:
        
        super().__init__()

        if lambda_s < 0 or lambda_t < 0 or chunk_size <= 0:
            raise ValueError("Invalid Flashback configuration.")

        self.hidden_size = hidden_size
        self.lambda_t = lambda_t
        self.lambda_s = lambda_s
        self.chunk_size = chunk_size

        self.loc_embedding = nn.Embedding(vocab_size, hidden_size)
        self.user_embedding = nn.Embedding(num_users, hidden_size)

        self.register_buffer("adjacency", adjacency.coalesce())
        self.register_buffer("pref_index", pref_index)
        pref_weight = pref_weight / pref_weight.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        self.register_buffer("pref_weight", pref_weight)

        rnn_cls = {
            "rnn": nn.RNN,
            "gru": nn.GRU
        }[rnn_type.lower()]

        self.rnn = rnn_cls(hidden_size, hidden_size, batch_first=True)

    def graph_encode(
            self,
            user: Tensor,
            follow_official_implement: bool = True
    ) -> tuple[Tensor, Tensor]:
        
        x = self.loc_embedding.weight
        loc_emb = torch.sparse.mm(self.adjacency, x)

        x = x if follow_official_implement else loc_emb

        index = self.pref_index[user]
        weight = self.pref_weight[user]

        preference = torch.bmm(
            weight.unsqueeze(1),
            x[index]
        ).squeeze(1)

        return loc_emb, preference

    def flashback(
            self, 
            hidden_states: Tensor,
            loc_emb: Tensor,
            preference: Tensor,
            timestamps: Tensor,
            coords: Tensor,
            mask: Tensor
    ) -> Tensor:
        
        seq_len = hidden_states.size(1)
        positions = torch.arange(seq_len, device=hidden_states.device)

        log_pref = -torch.linalg.vector_norm(
            preference.float()[:, None, :] - loc_emb.float(),
            ord=2,
            dim=-1
        )

        coords = coords.float()
        outputs = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)

            dt = (
                timestamps[:, start:enumerate, None]
                - timestamps[:, None, :end]
            ).clamp_min(0)

            days = dt.float() / 86400.0
            phase = dt.remainder(86400).float() / 86400

            periodicity = torch.cos(math.pi * phase).square()

            log_time = (
                periodicity.clamp_min(1e-12).log()
                - self.lambda_t * days
            )

            distance = torch.cdist(
                coords[:, start:end],
                coords[:, :end],
                p=2,
                compute_mode="donot_use_mm_for_euclid_dist"
            )
            log_space = -self.lambda_s * distance

            score = (
                log_time + log_space + log_pref[:, None, :end]
            )

            causal = (
                positions[start:end, None] >= positions[None, :end]
            )
            valid = (
                causal.unsqueeze(0)
                & mask[:, None, :end]
                & mask[:, start:end, None]
            )

            score = score.masked_fill(~valid, -torch.finfo(score.dtype).max)

            score = score.masked_fill(~mask[:, start:end, None], 0.0)

            weight = torch.softmax(score, dim=-1)
            weight = weight.masked_fill(~valid, 0.0)

            aggregated = torch.bmm(
                weight,
                hidden_states[:, :end].float()
            )

            outputs.append(aggregated)

        return torch.cat(outputs, dim=1).to(hidden_states.device)

    def encode(
            self,
            user: Tensor,
            loc: Tensor,
            timestamps: Tensor,
            coords: Tensor,
            lengths: Tensor,
            mask: Tensor,
            h0: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        B, T = loc.shape
        mask = mask.bool()

        loc = loc.masked_fill(~mask, 0)
        timestamps = timestamps.masked_fill(~mask, 0)
        coords = coords.masked_fill(~mask.unsqueeze(-1), 0.0)

        loc_table, preference = self.graph_encode(user)

        x = loc_table[loc]
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        if h0 is None:
            h0 = x.new_zeros(1, B, self.hidden_size)

        hidden_states, _ = self.rnn(x, h0)

        hidden_states = hidden_states.masked_fill(~mask.unsqueeze(-1), 0.0)

        aggregated = self.flashback(
            hidden_states,
            x,
            preference,
            timestamps,
            coords,
            mask
        )

        return aggregated

    def forward(
            self,
            user: Tensor,
            loc: Tensor,
            timestamps: Tensor,
            coords: Tensor,
            lengths: Tensor,
            mask: Tensor,
            h0: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:

        hidden_states = self.encode(
            user, loc, timestamps, coords, lengths, mask, h0
        )

        valid = mask.bool()

        selected_hidden = hidden_states[valid]

        selected_user = user[:, None].expand_as(loc)[valid]

        hidden_states = torch.cat(
            (
                selected_hidden,
                self.user_embedding(selected_user)
            ),
            dim=-1
        )

        return hidden_states

