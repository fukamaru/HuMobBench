import torch
from torch import Tensor, nn

from ...utils.data_utils import sequence_mask


def masked_softmax(
        scores: Tensor,
        mask: Tensor,
        dim: int = -1
) -> Tensor:
    scores = scores.float()

    scores = scores.masked_fill(
        ~mask, torch.finfo(scores.dtype).min
    )

    weights = torch.softmax(scores, dim)
    weights = weights.masked_fill(~mask, 0.0)

    return weights


class GeoDilatedLSTM(nn.Module):
    def __init__(
            self,
            input_size: int,
            hidden_size: int
    ) -> None:
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.cell = nn.LSTMCell(
            input_size,
            hidden_size
        )

    @staticmethod
    @torch.no_grad()
    def build_parent(
        latitudes: Tensor,
        longitudes: Tensor,
        mask: Tensor
    ) -> Tensor:
        coords = torch.cat(
            [latitudes, longitudes], 
            dim=-1,
        ).to(device=latitudes.device)

        steps = torch.arange(latitudes.size(1), device=coords.device)

        distance = (
            coords[:, :, None, :] -
            coords[:, None, :, :]
        ).square().sum(dim=-1)

        causal = steps[None, :] < steps[:, None]

        valid = (
            causal[None, :, :]
            & mask[:, :, None]
            & mask[:, None, :]
        )

        distance = distance.masked_fill(
            ~valid, torch.finfo(distance).max
        )

        parent = latitudes.size(1) - 1 - distance.flip(1).argmin(-1)

        parent = torch.where(
            mask & (steps[None, :] > 0),
            parent,
            torch.zeros_like(parent)
        )

        return parent

    def forward(
            self,
            x: Tensor,
            parent: Tensor,
            mask: Tensor
    ) -> Tensor:
        B, T, _ = x.size()

        batch_index = torch.arange(B, device=x.device)

        h0 = x.new_zeros(B, self.hidden_size)
        c0 = x.new_zeros(B, self.hidden_size)

        states = []

        for t in range(T):

            if t == 0:
                h_prev, c_prev = h0, c0

            else:
                state_bank = torch.stack(states, dim=1)

                prev = state_bank[batch_index, parent[:, t]]

                h_prev, c_prev = prev.unbind(dim=1)

            h, c = self.cell(
                x[:, t], 
                (h_prev, c_prev)
            )

            valid = mask[:, t, None]

            h = h.masked_fill(~valid, 0.0)
            c = c.masked_fill(~valid, 0.0)

            states.append(
                torch.stack((h, c), dim=1)
            )

        return torch.stack(states, dim=1)[:, :, 0]


class LongTermPreference(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            distance_eps: float = 1e-6
    ) -> None:
        super().__init__()

        self.distance_eps = distance_eps

        self.traj_proj = nn.Linear(
            hidden_size, 
            hidden_size,
            bias=False
        )

        self.geo_proj = nn.Linear(
            hidden_size,
            hidden_size,
            bias=False
        )

    def time_pool(
            self,
            history_hiddens: Tensor,
            history_slots: Tensor,
            history_mask: Tensor,
            query: Tensor,
            time_similarity: Tensor,
            owner: Tensor
    ) -> None:
        pass
