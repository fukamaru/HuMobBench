import math

import torch
from torch import Tensor, nn


@torch.no_grad()
def knn(
    query: Tensor,
    key: Tensor,
    k: int,
    p: int = 2,
    exclude_self: bool = False,
    query_block: int = 256,
    key_block: int = 4096
) -> tuple[Tensor, Tensor]:
    
    query, key = query.float(), key.float()
    M, N = query.size(0), key.size(0)
    k = min(k, N - int(exclude_self))

    if k < 0:
        raise ValueError("Invalid number of neighbors.")

    indices = torch.empty(
        M, k, dtype=torch.long, device=query.device
    )
    distances = query.new_empty(M, k)

    if k == 0:
        return indices, distances

    for i in range(0, M, query_block):
        q = query[i:i+query_block]
        Q = q.size(0)

        best_dist = q.new_full((Q, k), torch.inf)
        best_idx = indices.new_zeros(Q, k)

        for j in range(0, N, key_block):
            keys = key[j:j+key_block]

            dist = torch.cdist(q, keys, p=p)
            col = torch.arange(
                j, j + keys.size(0), device=q.device
            )

            if exclude_self:
                row = torch.arange(i, i + Q, device=q.device)
                dist.masked_fill_(
                    row[:, None] == col[None, :],
                    torch.inf
                )

            dist = torch.cat((best_dist, dist), dim=-1)
            idx = torch.cat(
                (best_idx, col.expand(Q, -1)), dim=-1
            )

            best_dist, selected = dist.topk(
                k, largest=False, sorted=True
            )
            best_idx = idx.gather(-1, selected)

        indices[i:i+Q] = best_idx
        distances[i:i+Q] = best_dist

    return indices, distances


@torch.no_grad()
def build_stkg(
    locations: Tensor,
    user_offsets: Tensor,
    loc_coords: Tensor,
    spatial_k: int = 50
) -> Tensor:

    device = locations.device
    locations = locations.long()
    user_offsets = user_offsets.to(device=device, dtype=torch.long)
    loc_coords = loc_coords.to(device)

    num_users = user_offsets.numel() - 1
    vocab_size = loc_coords.size(0)

    def triplet(h: Tensor, r: int, t: Tensor) -> Tensor:
        return torch.stack(
            (h, torch.full_like(h, r), r),
            dim=-1
        )

    user = torch.repeat_interleave(
        torch.arange(num_users, device=device),
        user_offsets.diff(),
        output_size=locations.numel()
    )

    loc = locations + num_users

    # Visiting Graph
    visiting = triplet(user, 0, loc)

    same_user = user[:-1] == user[1:]

    # Temporal Graph    
    temporal = triplet(loc[:-1][same_user], 1, loc[1:][same_user])

    # Spatial Graph
    lat, lon = loc_coords.float().deg2rad().unbind(-1)

    xyz = torch.stack(
        (
            lat.cos() * lon.cos(),
            lat.cos() * lon.sin(),
            lat.sin()
        ), 
        dim=-1
    )

    neighbors, _ = knn(
        xyz, xyz, spatial_k, exclude_self=True
    )

    src = torch.arange(vocab_size, device=device)
    src = src[:, None].expand_as(neighbors).reshape(-1) + num_users
    dst = neighbors.reshape(-1) + num_users

    spatial = torch.cat(
        (
            triplet(src, 2, dst),
            triplet(dst, 2, src)
        ),
        dim=0
    )

    triplet = [visiting, temporal, spatial]

    return torch.cat(triplet, dim=0).unique(dim=0)


class TransE(nn.Module):
    def __init__(
            self,
            num_users: int,
            vocab_size: int,
            dim: int = 100,
            p: int = 1
    ) -> None:
        super().__init__()

        self.num_users = num_users
        self.p = p

        self.entity = nn.Embedding(num_users + vocab_size, dim)
        self.relation = nn.Embedding(4, dim)

        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def forward(
            self,
            triplets: Tensor
    ) -> Tensor:
        h, r, t = triplets.unbind(-1)

        return torch.linalg.vector_norm(
            self.entity(h) + self.relation(r) - self.entity(t),
            ord=self.p,
            dim=-1
        )


@torch.no_grad()
def build_graphs(
    kge: TransE,
    k_transition: int = 100,
    k_preference: int = 100,
    lambda_loc: float = 1.0
) -> tuple[Tensor, Tensor, Tensor]:

    if lambda_loc < 0:
        raise ValueError("lambda_loc must be non-negative.")

    if k_preference <= 0:
        raise ValueError("k_preference must be positive.")

    num_users = kge.num_users
    user, loc = kge.entity.weight.split(
        [
            num_users, 
            kge.entity.num_embeddings - num_users
        ]
    )

    vocab_size = loc.size(0)

    index, distance = knn(
        loc + kge.relation.weight[1],
        loc,
        k_transition,
        p=kge.p,
        exclude_self=True
    )

    weight = torch.exp(-(distance - distance[:, :1]))
    weight = lambda_loc * weight

    degree = 1.0 + weight.sum(dim=-1, keepdim=True)

    weight = weight / degree
    self_weight = degree.squeeze(-1).reciprocal()

    nodes = torch.arange(vocab_size, device=loc.device)

    row = nodes[:, None].expand_as(index).reshape(-1)
    row = torch.cat((row, nodes))
    col = torch.cat((index.reshape(-1), nodes))

    adjacency = torch.sparse_coo_tensor(
        indices=torch.stack((row, col)),
        values=torch.cat((weight.reshape(-1), self_weight)),
        size=(vocab_size, vocab_size)
    ).coalesce()

    pref_index, distance = knn(
        user + kge.relation.weight[0],
        loc,
        k_preference,
        p=kge.p
    )

    pref_weight = torch.exp(
        -(distance - distance[:, :1])
    )

    return adjacency, pref_index, pref_weight
