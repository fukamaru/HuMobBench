import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_sequence, unpack_sequence


def sequence_mask(
        lengths: Tensor,
        seq_len: int,
        device: torch.device | str | None = None
) -> Tensor:
    device = lengths.device if device is None else device
    positions = torch.arange(seq_len, device=device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


def compute_flashback_weighs(
        timestamps: Tensor,
        latitudes: Tensor,
        longitudes: Tensor,
        lengths: Tensor,
        lambda_t: float = 0.1,
        lambda_s: float = 100.0,
        eps: float = 1e-10
) -> Tensor:
    """Compute Flashback Weights.

    Params:
        - timestamps: [B, L] Tensor, Unix Timestamp.
        - latitudes: [B, L] Tensor, float latitudes without normalization.
        - longitudes: [B, L] Tensor, float longitudes without normalization.
        - lengths: [B, ] Tensor, real length for each sequence in the batch.
        - lambda_t: a float parameter for temporal weighting.
        - lambda_s: a float parameter for spatial weighting.
        - eps: epsilon for numberical stability.

    Return:
        a [B, L, L] weight Tensor.
        the weight [b, i, j] denotes the normalized contribution of
        hidden states j to hidden states i in sequence b.
    """
    seq_len = timestamps.size(1)
    device = timestamps.device

    valid = sequence_mask(lengths, seq_len, device)
    causal = torch.ones(
        seq_len, seq_len,
        dtype=torch.bool,
        device=device
    ).tril()
    mask = (
        causal & valid.unsqueeze(2) & valid.unsqueeze(1)
    )


    latitudes = latitudes.to(
        torch.promote_types(latitudes.dtype, torch.float32)
    )
    longitudes = longitudes.to(
        torch.promote_types(longitudes.dtype, torch.float32)
    )

    delta_t = (
        timestamps[:, None] - timestamps[None, :]
    ).abs()

    delta_days = delta_t.to(latitudes.dtype) / 86400.0

    phase = delta_t.remainder(86400).to(latitudes.dtype) / 86400.0
    periodicity = 0.5 * (1 + torch.cos(2 * math.pi * phase))

    delta_s = torch.hypot(
        latitudes[:, :, None] - latitudes[:, None, :],
        longitudes[:, :, None] - longitudes[:, None, :]
    )

    weights = periodicity * torch.exp(
        - lambda_t * delta_days
        - lambda_s * delta_s
    )

    weights = (weights + eps).masked_fill(~mask, 0.0)

    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)


class Flashback(nn.Module):
    def __init__(
            self, 
            embed_layer: nn.Module,
            pred_head: nn.Module,
            hidden_size: int,
            use_uid_emb: bool = False,
            lambda_t: float = 0.1,
            lambda_s: float = 100.0
    ):
        super().__init__()

        self.embed_layer = embed_layer
        self.pred_head = pred_head

        self.hidden_size = hidden_size
        self.lambda_t = lambda_t
        self.lambda_s = lambda_s

        self.rnn = nn.RNN(
            hidden_size, 
            hidden_size,
            batch_first=True,
            bidirectional=False
        )

        self.uid_embed = nn.Embedding(
            hidden_size, hidden_size
        ) if use_uid_emb else None

    def aggregate(
            self,
            hidden_states: Tensor,
            timestamps: Tensor,
            coordinates: Tensor
    ) -> Tensor:
        weights = compute_flashback_weighs(
            timestamps,
            coordinates,
            lambda_t=self.lambda_t,
            lambda_s=self.lambda_s
        )

        return (
            weights @ hidden_states.to(weights.dtype)
        ).to(hidden_states.dtype)

    def forward(
            self,
            locations: Tensor,
            timestamps: Tensor,
            latitudes: Tensor,
            longitudes: Tensor,
            user_ids: Tensor,
            lengths: Tensor
    ) -> Tensor:
        seq_len = locations.size(-1)
        valid = sequence_mask(lengths, seq_len)

        x = self.embed_layer(locations)

        hidden_states, _ = self.rnn(x)
        hidden_states = hidden_states.masked_fill(~valid, 0.0)

        weights = compute_flashback_weighs(
            timestamps, 
            latitudes,
            longitudes,
            lengths,
            self.lambda_t,
            self.lambda_s
        )

        hidden_states = torch.bmm(
            weights.to(hidden_states.dtype),
            hidden_states
        )

        if self.uid_embed is not None:
            uid_emb = self.uid_embed(user_ids)
            uid_emb = uid_emb[:, None, :].expand(-1, seq_len, -1)
            hidden_states = torch.cat([
                hidden_states, 
                uid_emb
            ], dim=-1)

        return self.pred_head(hidden_states), valid
