import math
from typing import Sequence

import torch
from torch import Tensor, nn


def compute_flashback_weighs(
        timestamps: Tensor,
        coordinates: Tensor,
        lambda_t: float = 0.1,
        lambda_s: float = 100.0,
        eps: float = 1e-10
) -> Tensor:
    coordinates = coordinates.to(
        torch.promote_types(coordinates.dtype, torch.float32)
    )

    delta_t = (
        timestamps[:, None] - timestamps[None, :]
    ).abs()

    delta_days = delta_t.to(coordinates.dtype) / 86400.0

    phase = delta_t.remainder(86400).to(coordinates.dtype) / 86400.0
    periodicity = 0.5 * (1 + torch.cos(2 * math.pi * phase))

    delta_s = torch.linalg.vector_norm(
        coordinates[:, None, :] - coordinates[None, :, :],
        dim=-1
    )

    weights = periodicity * torch.exp(
        - lambda_t * delta_days
        - lambda_s * delta_s
    )

    weights = torch.tril(weights + eps)

    return weights / weights.sum(dim=-1, keepdim=True)
