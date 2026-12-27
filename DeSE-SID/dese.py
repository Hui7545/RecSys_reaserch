"""Bottom-up DeSE with weighted neighbor attention and balanced SID assignments.

The item graph uses sparse COO. Pooled graphs are dense. Matrices use
receiver rows and sender columns, with symmetric input adjacency.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def attribute_graph(projected: torch.Tensor, neighbors: int) -> torch.Tensor:
    """Equations 7–8: exact non-self top-K, unit edges, then symmetrize."""
    size = projected.shape[0]
    k = min(neighbors, size - 1)
    norm = projected.square().sum(dim=1)
    chunks = []
    for start in range(0, size, 512):
        stop = min(start + 512, size)
        distance = norm[start:stop, None] + norm - 2 * (projected[start:stop] @ projected.T)
        local = torch.arange(stop - start, device=projected.device)
        distance[local, start + local] = torch.inf
        chunks.append(distance.topk(k, largest=False, dim=1).indices.flatten())
    source = torch.cat(chunks)
    target = torch.arange(size, device=projected.device).repeat_interleave(k)
    edges = torch.stack((target, source))
    indices = torch.cat((edges, edges.flip(0)), dim=1)
    values = projected.new_full((indices.shape[1],), 0.5)
    return torch.sparse_coo_tensor(indices, values, (size, size)).coalesce()


class StructureLearning(nn.Module):
    """Build the discrete SLL topology from the current item or cluster features."""

    def __init__(self, input_dim: int, hidden_dim: int, neighbors: int, beta: float, dropout: float):
        super().__init__()
        self.neighbors = neighbors
        self.beta = beta
        # The paper's binary kNN has no gradient to the independent MLP.
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        ).requires_grad_(False)

    def forward(self, behavior: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        if self.neighbors == 0 or self.beta == 0:
            return behavior
        with torch.no_grad():
            semantic = attribute_graph(self.projection(features), self.neighbors)
        if behavior.is_sparse:
            return (behavior + self.beta * semantic).coalesce()
        return behavior + self.beta * semantic.to_dense()


def propagate(graph: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Compute W @ X in row order on a coalesced, fixed sparse leaf graph.

    CUDA sparse matmul can accumulate the same row in different orders. Even
    small changes can flip near-tied SID labels. A weighted embedding bag sums
    each sorted row without expanding all edge-by-channel messages.
    """
    if not graph.is_sparse:
        return graph @ values
    row, col = graph.indices()
    rows = torch.arange(graph.size(0) + 1, device=values.device)
    offsets = torch.searchsorted(row.contiguous(), rows)
    return F.embedding_bag(
        col.contiguous(), values, offsets, mode="sum",
        per_sample_weights=graph.values(), include_last_offset=True,
    )


def graph_mean(graph: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Weighted neighbor mean in Eq. 10, with zero messages for empty rows."""
    volume = propagate(graph, values.new_ones((len(values), 1)))
    return propagate(graph, values) / torch.where(volume > 0, volume, 1.0)


def attention_messages(graph: torch.Tensor, features: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Neighbor softmax of LeakyReLU([e_i || e_j] theta) + log(edge weight)."""
    receiver_weight, sender_weight = theta.chunk(2)
    receiver = features @ receiver_weight
    sender = features @ sender_weight
    if graph.is_sparse:
        graph = graph.coalesce()
        row, col = graph.indices()
        weight = graph.values()
        positive = weight > 0
        row, col = row[positive], col[positive]
        scores = F.leaky_relu(receiver[row] + sender[col])
        # A per-row shift cancels out of softmax. Empty rows have no edge entries.
        peak = receiver.new_full(receiver.shape, -torch.inf)
        peak.scatter_reduce_(0, row, scores.detach(), reduce="amax")
        mass = weight[positive] * (scores - peak[row]).exp()
        total = torch.zeros_like(receiver).index_add_(0, row, mass)
        alpha = mass / total[row]
        return torch.zeros_like(features).index_add_(0, row, alpha[:, None] * features[col])

    positive = graph > 0
    scores = F.leaky_relu(receiver[:, None] + sender)
    scores = scores.masked_fill(~positive, -torch.inf)
    # Empty rows contribute zero, including in the backward pass.
    peak = scores.detach().amax(dim=1, keepdim=True)
    peak = peak.masked_fill(~positive.any(dim=1, keepdim=True), 0.0)
    mass = graph * (scores - peak).exp()
    total = mass.sum(dim=1, keepdim=True)
    alpha = mass / torch.where(total > 0, total, 1.0)
    return alpha @ features


def pool_graph(graph: torch.Tensor, assignment: torch.Tensor) -> torch.Tensor:
    """Coarsen a behavioral adjacency with the current soft assignment (Eq. 12)."""
    return assignment.T @ propagate(graph, assignment)


class ASS(nn.Module):
    """Cosine assignment over trainable prototypes followed by Eq. 12 pooling."""

    def __init__(self, hidden_dim: int, clusters: int):
        super().__init__()
        self.embedding = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.assignment = nn.Linear(hidden_dim, clusters, bias=False)
        self.attention = nn.Linear(2 * hidden_dim, 1, bias=False)

    @torch.no_grad()
    def _initialize_prototypes(self, unit: torch.Tensor, steps: int) -> None:
        """Warm-start the rows of the assignment matrix with spherical k-means."""
        count = self.assignment.out_features
        sample = torch.randperm(len(unit), device=unit.device)[:count]
        centers = unit[sample]
        for _ in range(steps):
            labels = (unit @ centers.T).argmax(dim=1)
            sums = torch.zeros_like(centers).index_add_(0, labels, unit)
            # Keep the previous direction for empty clusters and cancelling sums.
            centers = torch.where(sums.norm(dim=1, keepdim=True) > 0, F.normalize(sums, dim=1), centers)
        self.assignment.weight.copy_(centers)

    def forward(
        self, features: torch.Tensor, behavior: torch.Tensor, enhanced: torch.Tensor,
        repeats: torch.Tensor | None = None, *, temperature: float = 0.025, init_steps: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attention_graph = enhanced if repeats is None else enhanced + repeats
        messages = attention_messages(attention_graph, features, self.attention.weight[0])
        # Carry node identity past the neighbor mean, especially on dense pooled graphs.
        residual = 0.5 * features
        mixed = messages + residual
        unit = F.normalize(mixed - mixed.mean(dim=0), dim=1)
        if init_steps:
            self._initialize_prototypes(unit, init_steps)
        scores = unit @ F.normalize(self.assignment.weight, dim=1).T
        assignment = (scores / temperature).softmax(dim=1)
        hidden = F.relu(graph_mean(enhanced, self.embedding(features))) + residual
        return assignment, assignment.T @ hidden, pool_graph(behavior, assignment)


class DeSE(nn.Module):
    """One global stack. The feature graph is rebuilt at every ASS input."""

    def __init__(
        self, input_dim: int, widths: tuple[int, ...], *, hidden_dim: int,
        neighbors: int, beta: float, dropout: float,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim, bias=False)
        self.structures = nn.ModuleList(
            StructureLearning(input_dim if i == 0 else hidden_dim, hidden_dim, neighbors, beta, dropout)
            for i in range(len(widths))
        )
        self.layers = nn.ModuleList(ASS(hidden_dim, width) for width in widths)

    def forward(
        self, features: torch.Tensor, behavior: torch.Tensor, repeats: torch.Tensor | None = None,
        *, temperature: float = 0.025, init_steps: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        leaf_graph = self.structures[0](behavior, features)
        projected = self.input_projection(features)
        leaf_embedding = F.relu(graph_mean(leaf_graph, projected)) + 0.5 * projected
        current = leaf_embedding
        enhanced = leaf_graph
        assignments = []
        for i, layer in enumerate(self.layers):
            # Normalize the input to the next layer, keeping the pooled sum S.T @ H.
            current = F.normalize(current, dim=1) * math.sqrt(current.size(1))
            if i:
                enhanced = self.structures[i](behavior, current)
            assignment, current, behavior = layer(
                current, behavior, enhanced, repeats, temperature=temperature, init_steps=init_steps,
            )
            assignments.append(assignment)
            # The same S coarsens binary edges and extra transition counts. Only
            # attention uses both. Rebuild semantic edges instead of pooling them.
            if repeats is not None and i + 1 < len(self.layers):
                repeats = pool_graph(repeats, assignment)
        return assignments, leaf_graph, leaf_embedding


def assignment_regularization(
    assignments: list[torch.Tensor], balance_weight: float, entropy_weight: float,
) -> torch.Tensor:
    """Encourage broad catalog coverage and decisive adjacent assignments."""
    n = assignments[0].size(0)
    mass = assignments[0].new_full((n,), 1.0 / n)
    loss = mass.new_zeros(())
    for assignment in assignments:
        # Equivalent to mean_rows(S_1 @ ... @ S_l) without forming the product.
        mass = mass @ assignment
        width = assignment.size(1)
        if width == 1:
            continue
        relative = mass * width
        kl_uniform = (relative * relative.clamp_min(1e-15).log()).mean()
        row_entropy = -(assignment * assignment.clamp_min(1e-15).log()).sum(dim=1).mean()
        loss = loss + balance_weight * kl_uniform / math.log(width)
        loss = loss + entropy_weight * row_entropy / math.log(width)
    return loss


def direct_assignments(assignments: list[torch.Tensor]) -> list[torch.Tensor]:
    """Equation 3, in fine-to-coarse order. The item identity is implicit."""
    direct = [assignments[0]]
    for assignment in assignments[1:]:
        direct.append(direct[-1] @ assignment)
    return direct


def structural_entropy(
    graph: torch.Tensor, assignments: list[torch.Tensor], *,
    cluster_masses: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Equations 2–6 on the enhanced leaf graph, including items and the root link."""
    ones = assignments[0].new_ones((graph.size(0), 1))
    degree = propagate(graph, ones).flatten()
    total = degree.sum()
    if graph.is_sparse:
        row, col = graph.indices()
        diagonal = torch.zeros_like(degree).index_add_(0, row, graph.values() * (row == col))
    else:
        diagonal = graph.diagonal()
    volume = degree
    cut = degree - diagonal
    entropy = degree.new_zeros(())
    eps = 1e-6  # The reference implementation's log safeguard.
    for assignment, direct in zip(assignments, direct_assignments(assignments)):
        parent_volume = direct.T @ degree
        expected_volume = assignment @ parent_volume
        entropy = entropy + cut @ torch.log2((expected_volume + eps) / (volume + eps))
        # diag(C.T @ W_leaf @ C) without materializing edge-by-cluster tensors.
        volume = parent_volume
        internal = (direct * propagate(graph, direct)).sum(dim=0)
        cut = volume - internal
        if cluster_masses is not None:
            cluster_masses.append((volume / total, internal / total))
    entropy = entropy + cut @ torch.log2((total + eps) / (volume + eps))
    return entropy / total


def sample_nonedges(graph: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Sample one directed, off-diagonal nonedge per positive edge of W_leaf."""
    size = graph.size(0)
    row, col = graph.indices()
    diagonal = torch.arange(size, device=row.device) * (size + 1)
    off_diagonal = row != col
    occupied = row[off_diagonal] * size + col[off_diagonal]
    excluded = torch.cat((occupied, diagonal)).sort().values
    available = size * size - excluded.numel()
    if available == 0:
        raise ValueError("The enhanced graph is complete. No negative edge exists for Eq. 13.")
    offsets = excluded - torch.arange(excluded.numel(), device=row.device)
    ranks = torch.randint(available, row.shape, device=row.device, generator=generator)
    indices = ranks + torch.searchsorted(offsets, ranks, right=True)
    return torch.stack((indices // size, indices % size))


def edge_cross_entropy(
    graph: torch.Tensor, embedding: torch.Tensor, generator: torch.Generator,
) -> torch.Tensor:
    """Equation 13 on the initial leaf embedding, |W| = number of positive entries."""
    positive = graph.indices()
    negative = sample_nonedges(graph, generator)
    source, target = torch.cat((positive, negative), dim=1)
    logits = 2.0 - torch.linalg.vector_norm(embedding[source] - embedding[target], dim=1)
    labels = torch.zeros_like(logits)
    labels[:positive.size(1)] = 1.0
    return F.binary_cross_entropy_with_logits(logits, labels, reduction="sum") / positive.size(1)
