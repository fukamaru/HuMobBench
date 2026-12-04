from dataclasses import dataclass
from typing import Literal, Optional

import torch
from torch import Tensor, nn
from torch.distributions import Bernoulli, Categorical


@dataclass
class DITTOOutput:
    lm_log_probs: Tensor
    henshin_log_probs: Tensor
    imposter_log_probs: Tensor
    input_ids: Tensor

    @property
    def ditto_henshin_probs(self) -> Tensor:
        """The probability for DITTO to use henshin."""
        return self.henshin_log_probs[..., 1].exp()

    @property
    def sink_prob(self) -> Tensor:
        """The probability that DITTO henshin but de-henshin."""
        return self.imposter_log_probs[..., -1].exp()

    @property
    def imposter_probs(self) -> Tensor:
        """The probability distribution of DITTO impost to."""
        return self.imposter_log_probs[..., :-1].exp()

    @property
    def henshin_target_log_probs(self) -> Tensor:
        return (
            self.henshin_log_probs[..., 1:2]
            + self.imposter_log_probs[..., :-1]
        )

    @property
    def henshin_target_probs(self) -> Tensor:
        return self.henshin_target_log_probs.exp()

    @property
    def henshin_prob(self) -> Tensor:
        return self.henshin_target_probs.sum(dim=-1)

    @property
    def lm_log_weight(self) -> Tensor:
        return torch.logaddexp(
            self.henshin_log_probs[..., 0],
            self.henshin_log_probs[..., 1]
            + self.imposter_log_probs[..., -1]
        )

    def token_log_probs(self) -> Tensor:
        return scatter_logsumexp(
            lm_log_mass=(
                self.lm_log_probs
                + self.lm_log_weight.unsqueeze(-1)
            ),
            ditto_log_mass=self.henshin_target_log_probs,
            input_ids=self.input_ids
        )

    def log_prob(self, token_ids: Tensor) -> Tensor:
        lm_log_mass = (
            self.lm_log_probs.gather(
                dim=-1, index=token_ids.unsqueeze(-1)
            ).squeeze(-1)
            + self.lm_log_weight
        )

        matches = (
            self.input_ids[:, None, :]
            == token_ids[..., None]
        )

        ditto_log_mass = self.henshin_target_log_probs
        matches = matches & torch.isfinite(ditto_log_mass)

        ditto_log_mass = masked_logsumexp(
            ditto_log_mass, matches
        )

        return torch.logaddexp(
            lm_log_mass,
            ditto_log_mass
        )



@dataclass
class DITTOSamplingOutput:

    token_ids: Tensor
    route: Tensor
    henshin_target: Tensor
    ditto_henshin_prob: Tensor
    target_prob: Tensor
    total_ditto_prob: Tensor
    distribution: DITTOOutput | None = None

    @property
    def ditto_henshin(self) -> Tensor:
        return self.route == 1

    @property
    def ditto_henshin_dehenshin(self) -> Tensor:
        return self.route == 2

    @property
    def token_prob(self) -> Optional[Tensor]:
        if self.distribution is None:
            return None

        return self.distribution.log_prob(
            self.token_ids[:, None]
        ).exp().squeeze(-1)


def masked_logsumexp(
        scores: Tensor,
        mask: Tensor,
        dim: int = -1
) -> Tensor:
    has_valid = torch.any(dim=dim, keepdim=True)

    scores = scores.masked_fill(~mask, -torch.finfo(scores.dtype).max)

    scores = torch.where(has_valid, scores, 0.0)

    result = torch.logsumexp(scores, dim=dim)

    return result.masked_fill(
        ~has_valid.squeeze(dim),
        -torch.finfo(result.dtype).max
    )


def scatter_logsumexp(
        lm_log_mass: Tensor,
        ditto_log_mass: Tensor,
        input_ids: Tensor
) -> Tensor:
    Q = lm_log_mass.size(1)

    indices = input_ids[:, None, :].expand(-1, Q, -1)

    with torch.no_grad():
        shift = lm_log_mass.scatter_reduce(
            dim=-1,
            index=indices,
            src=ditto_log_mass,
            reduce="amax",
            include_self=True
        )

    lm_mass = (lm_log_mass - shift).exp()

    ditto_mass = (
        ditto_log_mass
        - shift.gather(dim=-1, index=indices)
    ).exp()

    total_mass = lm_mass.scatter_add(
        dim=-1,
        index=indices,
        src=ditto_mass
    )

    return total_mass.log() + shift


class HenshinGate(nn.Module):
    def __init__(
            self,
            hidden_size,
            mode: Literal["token", "expert"] = "expert"
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.mode = mode

        self.gate_proj = nn.Linear(
            hidden_size, 1, bias=False
        )

    def forward(
            self,
            hidden_states: Tensor,
            lm_logits: Tensor
    ) -> tuple[Tensor, Tensor]:
        henshin_logits = self.gate_proj(
            hidden_states
        ).squeeze(-1).float()

        if self.mode == "token":
            lm_logits = torch.logsumexp(
                lm_logits.float(), 
                dim=-1, 
                keepdim=True
            )
            routing_logits = torch.stack(
                [
                    lm_logits.float(), henshin_logits
                ],
                dim=-1
            )

            log_return, log_explore = nn.functional.log_softmax(
                routing_logits, dim=-1
            ).unbind(dim=-1)

        else:
            log_return = nn.functional.logsigmoid(henshin_logits)
            log_explore = nn.functional.logsigmoid(-henshin_logits)

        return log_return, log_explore

    @torch.no_grad()
    def sample(
        self, 
        henshin_log_probs: Tensor | tuple[Tensor, Tensor]
    ) -> Tensor:
        henshin_log_probs = henshin_log_probs if isinstance(henshin_log_probs, Tensor) else torch.cat(henshin_log_probs, dim=-1)

        if self.mode == "expert":

            log_odds = henshin_log_probs[..., 1] - henshin_log_probs[..., 0]

            return Bernoulli(
                logits=log_odds
            ).sample().bool()

        return Categorical(
            logits=henshin_log_probs
        ).sample().bool()


class Henshin(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            henshin_size: int | None = None,
            use_sink: bool = True
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.henshin_size = henshin_size if henshin_size is not None else hidden_size
        self.use_sink = use_sink
        self.scale = self.henshin_size ** -0.5

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.henshin_size,
            bias=False
        )

        self.k_proj = nn.Linear(
            self.hidden_size,
            self.henshin_size,
            bias=False
        )

        if use_sink:
            self.sink_key = nn.Parameter(
                torch.zeros(self.henshin_size)
            )
        else:
            self.register_buffer("sink_key", None)

    def forward(
            self,
            query_hidden: Tensor,
            context_hidden: Tensor,
            query_positions: Tensor,
            context_mask: Tensor | None = None
    ) -> Tensor:
        T = context_hidden.size(1)

        q = self.q_proj(query_hidden) * self.scale
        k = self.k_proj(context_hidden)

        scores = (
            q @ k.transpose(-1, -2)
        ).float()

        key_positions = torch.arange(
            T, device=scores.device
        )

        valid = (
            key_positions[None, None, :]
            <= query_positions[..., None]
        )

        if context_mask is not None:
            valid = valid & context_mask[:, None, :].bool()

        scores = scores.masked_fill(~valid, -torch.finfo(scores.dtype).max)

        if self.sink_key is not None:
            sink_score = nn.functional.linear(
                q, self.sink_key.unsqueeze(0)
            ).float()
        else:
            sink_score = torch.where(
                valid.any(dim=-1, keepdim=True),
                scores.new_full((), -torch.finfo(scores.dtype).max),
                scores.new_zeros(())
            )

        return nn.functional.log_softmax(
            torch.cat([scores, sink_score], dim=-1),
            dim=-1
        )


class DITTO(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            lm_head: nn.Module,
            henshin_size: int | None = None,
            use_sink: bool = True,
            mode: Literal["token", "expert"] = "expert"
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size

        self.lm_head = lm_head

        self.henshin_gate = HenshinGate(
            hidden_size,
            mode
        )
        
        self.imposter = Henshin(
            hidden_size,
            henshin_size,
            use_sink
        )

    @staticmethod
    def _select_queries(
        hidden_states: Tensor,
        lm_logits: Tensor,
        attention_mask: Tensor | None,
        query_positions: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        B, L, D = hidden_states.shape
        Q = lm_logits.size(1)

        if query_positions is None:
            positions = torch.arange(
                L, device=hidden_states.device
            )[None, :].expand(B, -1)

            if Q == L:
                return hidden_states, positions

            elif Q == 1:
                if attention_mask is None:
                    query_positions = positions[:, -1:]
                else:
                    query_positions = positions.masked_fill(
                        ~attention_mask.bool(), -1
                    ).amax(dim=-1, keepdim=True)

                    if (query_positions < 0).any():
                        raise ValueError("Empty context sequence.")

            else:
                raise ValueError("Explicit query_positions are required.")

        query_hidden = hidden_states.gather(
            dim=1,
            index=query_positions[..., None].expand(-1, -1, D)
        )

        return query_hidden, query_positions

    def forward(
            self, 
            hidden_states: Tensor,
            input_ids: Tensor,
            attention_mask: Tensor | None = None,
            query_positions: Tensor | None = None
    ) -> DITTOOutput:

        lm_logits = self.lm_head(hidden_states)

        query, positions = self._select_queries(
            hidden_states,
            lm_logits, 
            attention_mask,
            query_positions
        )

        lm_logits = lm_logits.float()

        lm_log_probs = nn.functional.log_softmax(lm_logits, dim=-1)

        henshin_log_probs = self.henshin_gate(query, lm_logits)

        imposter_log_probs = self.imposter(
            query,
            hidden_states,
            positions,
            attention_mask
        )

        return DITTOOutput(
            lm_log_probs=lm_log_probs,
            henshin_log_probs=henshin_log_probs,
            imposter_log_probs=imposter_log_probs,
            input_ids=input_ids
        )

    @torch.no_grad()
    def sample(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        query_positions: Tensor | None = None,
        return_distribution: bool = True
    ) -> DITTOSamplingOutput:

        lm_logits = self.lm_head(hidden_states)

        return


class ShinyDITTO(nn.Module):
    def __init__(
            self
    ) -> None:
        super().__init__()

    def forward(
            self,
            x: Tensor | tuple[Tensor]
    ) -> Tensor:
        pass
