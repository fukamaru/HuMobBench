import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_sequence, unpack_sequence


def compute_flashback_weighs(
        timestamps: Tensor,
        latitudes: Tensor,
        longitudes: Tensor,
        valid: Tensor,
        lambda_t: float = 0.1,
        lambda_s: float = 100.0,
        eps: float = 1e-10
) -> Tensor:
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

    mask = (valid[:, :, None] & valid[:, None, :]).tril()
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
            lengths: Sequence[int]
    ) -> Tensor:
        x = self.embed_layer(locations)

        x_packed = pack_sequence(
            list(x.split(lengths)),
            enforce_sorted=False
        )

        hidden_packed, _ = self.rnn(x_packed)

        hidden_states = unpack_sequence(hidden_packed)

        coords = torch.stack((latitudes, longitudes), dim=-1)

        time_sequences = timestamps.split(lengths)
        coord_sequences = coords.split(lengths)
