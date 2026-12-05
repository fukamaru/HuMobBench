import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TrajFlowMap(nn.Module):
    def __init__(
            self,
            x: Tensor,
            adj: Tensor,
            category: Tensor | None = None,
            num_category: int = 0
    ) -> None:
        """
        Params
            - x: [V, D] Feature Embeddings over Full Vocabulary
            - category: [V] Location Categories
            - adj: [V, V] Normalized Sparse Adjacent Matrix
        """
        super().__init__()

        adj = adj.coalesce()
        vocab_size = x.size(0)

        self.vocab_size = vocab_size
        self.num_category = num_category

        row = adj.indices()[0]
        degree = torch.bincount(row, minlength=vocab_size)

        row_ptr = F.pad(degree.cumsum(0), (1, 0))

        self.register_buffer("x", x)
        self.register_buffer("category", category)
        self.register_buffer("adj", adj)
        self.register_buffer("row_ptr", row_ptr)

    @property
    def vocab_size(self) -> int:
        return self.vocab_size

    @property
    def has_loc_category(self) -> bool:
        return self.category is not None


@torch.no_grad()
def build_flow_graph(
    locations,
    session_offsets,
    loc_coords: Tensor,
    loc_category: Tensor | None = None,
    num_category: int | None = None,
    train_session_ids = None
) -> TrajFlowMap:

    coords = torch.as_tensor(loc_coords, dtype=torch.float32, device="cpu")
    offsets = torch.as_tensor(session_offsets, dtype=torch.long, device="cpu")

    vocab_size = coords.size(0)
    num_sessions = offsets.numel() - 1

    frequency = torch.zeros(vocab_size)
    edges = []

    if train_session_ids is None:
        train_session_ids = range(num_sessions)

    for sid in train_session_ids:
        start = int(offsets[sid])
        end = int(offsets[sid + 1])

        if start == end:
            continue

        session = locations[start:end]

        if isinstance(session, Tensor):
            session = session.to(device="cpu", dtype=torch.long)
        else:
            session = torch.tensor(session, dtype=torch.long, device="cpu")

        if session.numel() > 1:
            edges.append(
                torch.stack((session[1:], session[:-1]), dim=0)
            )

    nodes = torch.arange(vocab_size)
    edges.append(torch.stack((nodes, nodes)))

    edge_index = torch.cat(edges, dim=1)

    adj = torch.sparse_coo_tensor(
        edge_index,
        torch.ones(edge_index.size(1)),
        size=(vocab_size, vocab_size)
    ).coalesce()

    row = adj.indices()[0]
    weight = adj.values()

    degree = torch.zeros(vocab_size)
    degree.index_add_(0, row, weight)

    adj = torch.sparse_coo_tensor(
        adj.indices(),
        weight / degree[row],
        size=(vocab_size, vocab_size)
    ).coalesce()

    features = [frequency.unsqueeze(-1), coords]

    if loc_category is not None:
        category = torch.as_tensor(
            loc_category, dtype=torch.long, device="cpu"
        )

        if num_category is None:
            num_category = int(category.max()) + 1

        features.append(
            F.one_hot(category, num_category).float()
        )
    else:
        category = None
        num_category = 0

    x = torch.cat(features, dim=-1)

    return TrajFlowMap(
        x, adj, category, num_category
    )


class GraphConv(nn.Module):
    def __init__(
            self,
            input_size: int,
            output_size: int,
    ) -> None:
        super().__init__()

        self.linear = nn.Linear(input_size, output_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_size))

    def forward(
            self,
            x: Tensor, 
            adj: Tensor
    ) -> Tensor:
        x = self.linear(x)

        with torch.autocast(
            device_type=x.device.type, enabled=False
        ):
            x = torch.sparse.mm(adj, x.to(adj.dtype))

        return x + self.bias


class GCN(nn.Module):
    def __init__(
            self,
            input_size: int,
            hidden_size: int | tuple[int],
            output_size: int,
            dropout: float | None = 0.0
    ) -> None:
        super().__init__()

        hidden_size = (hidden_size) if isinstance(hidden_size, int) else hidden_size

        hidden_size = (input_size, *hidden_size, output_size)

        self.layers = nn.ModuleList(
            GraphConv(a, b)
            for a, b in zip(hidden_size[:-1], hidden_size[1:])
        )

        self.dropout = nn.Dropout(dropout) if dropout is not None else None

    def forward(
            self,
            graph: TrajFlowMap
    ) -> Tensor:
        x = graph.x

        for layer in self.layers[:-1]:
            x = F.leaky_relu(
                layer(x, graph.adj), 
                negative_slope=0.2
            )

        x = self.dropout(x) if self.dropout is not None else x

        return self.layers[-1](x, graph.adj)


class TransitionAttention(nn.Module):
    def __init__(
            self,
            input_size: int,
            hidden_size: int
    ) -> None:
        super().__init__()

        self.proj = nn.Linear(input_size, hidden_size, bias=False)

        self.source = nn.Linear(hidden_size, 1, bias=False)
        self.target = nn.Linear(hidden_size, 1, bias=False)

    def forward(
            self,
            logits: Tensor,
            loc_ids: Tensor,
            graph: TrajFlowMap
    ) -> Tensor:
        shape = logits.shape
        vocab_size = graph.vocab_size

        logits = logits.reshape(-1, vocab_size)
        ids = loc_ids.reshape(-1)

        z = self.proj(graph.x)

        src = self.source(z).squeeze(-1)
        dst = self.target(z).squeeze(-1)

        s = src[ids]

        out = logits + F.leaky_relu(s[:, None] + dst[None, :], negative_slope=0.2)

        start = graph.row_ptr[ids]
        count = graph.row_ptr[ids + 1] - start

        rows = torch.arange(ids.numel(), device=ids.device)
        rows = rows.repeat_interleave(count)

        offset = count.cumsum(0) - count

        edge_pos = (
            start[rows]
            + torch.arange(rows.numbel(), device=ids.device)
            - offset[rows]
        )

        cols = graph.adj.indices()[1, edge_pos]
        weights = graph.adj.values()[edge_pos]

        correction = F.leaky_relu(
            s[rows] + dst[cols],
            negative_slope=0.2
        ) * weights

        out.index_put_(
            (rows, cols),
            correction.to(out.dtype),
            accumulate=True
        )

        return out.reshape(shape)


class Time2Vec(nn.Module):
    def __init__(
            self,
            dim: int
    ) -> None:
        super().__init__()

        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, dim - 1)

    def forward(self, t: Tensor) -> Tensor:
        t = t.unsqueeze(-1)

        return torch.cat(
            [
                torch.sin(self.periodic(t)),
                self.linear(t)
            ],
            dim=-1
        )


class Fusion(nn.Module):
    def __init__(
            self,
            dim1: int,
            dim2: int
    ) -> None:
        super().__init__()

        dim = dim1 + dim2

        self.linear = nn.Linear(dim, dim)

    def forward(
            self,
            x: Tensor,
            y: Tensor
    ) -> Tensor:
        return F.leaky_relu(
            self.linear(
                torch.cat([x, y], dim=-1)
            ),
            negative_slope=0.2
        )


class PositionalEncoding(nn.Module):
    def __init__(
            self,
            dim: int,
            max_len: int,
            dropout: float | None = None
    ) -> None:
        super().__init__()

        position = torch.arange(max_len).float().unsqueeze(1)

        scale = torch.exp(
            torch.arange(0, dim, 2).float()
            * (-math.log(10000.0) / dim)
        )

        pe = torch.zeros(max_len, dim)

        pe[:, 0::2] = torch.sin(position * scale)
        pe[:, 1::2] = torch.cos(position * scale)

        self.register_buffer("pe", pe, persistent=False)

        self.dropout = nn.Dropout(dropout) if dropout is not None else None

    def forward(
            self, 
            x: Tensor
    ) -> Tensor:
        if x.size(1) > self.pe.size(0):
            raise ValueError("Sequence exceeds max_len.")

        if self.dropout is None:
            return (
                x + self.pe[:x.size(1)].to(x.dtype)
            )

        return self.dropout(
            x + self.pe[:x.size(1)].to(x.dtype)
        )
