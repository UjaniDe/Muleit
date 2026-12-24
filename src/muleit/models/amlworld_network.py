"""The graph network fixed in docs/amlworld-plan.md: Multi-PNA with edge updates, two layers.

It follows the published code (github.com/IBM/Multi-GNN), with one difference our time rule needs:
the payment being scored is never a link in its own graph. Its details go in at the end instead, and
are updated the same way as every other payment's.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import BatchNorm, PNAConv
from torch_geometric.utils import degree

from muleit.models import amlworld_inputs as inputs
from muleit.models.amlworld_graph import IN, OUT, WAYS, Graph, Sample

LAYERS, TOWERS, BATCH, DROPOUT = 2, 5, 1_024, 0.1
LAUNDERING_WEIGHT = 7.0
NORMAL_PER_LAUNDERING = 100  # normal payments in one training pass, for each laundering one
CODES = {
    "currency_received": len(inputs.CURRENCIES),
    "currency_paid": len(inputs.CURRENCIES),
    "payment_type": len(inputs.TYPES),
    "hour": 24,
}
NUMBERS = 5  # two amounts, same bank, partner number, time before the scored payment
CALIBRATION_BATCHES = 20
NAMES = {IN: "in", OUT: "out"}


@dataclass(frozen=True)
class Links:
    source: torch.Tensor
    target: torch.Tensor
    numbers: torch.Tensor
    codes: torch.Tensor


@dataclass(frozen=True)
class Batch:
    is_ego: torch.Tensor
    links: dict[str, Links]
    scored: Links  # source and target are the scored payment's sender and receiver

    def to(self, device: str) -> "Batch":
        def move(links: Links) -> Links:
            return Links(*(getattr(links, name).to(device) for name in links.__annotations__))

        links = {name: move(found) for name, found in self.links.items()}
        return Batch(self.is_ego.to(device), links, move(self.scored))


class Details:
    """Turns sampled payments into numbers. Scales come from training payments only."""

    def __init__(self, graph: Graph, training: slice):
        own = graph.payments.own
        amounts = np.stack([np.log1p(own[name]) for name in inputs.OWN[:2]], axis=1)
        plain = np.column_stack([amounts, own["same_bank"], np.log1p(graph.ports)])
        self.graph = graph
        self.numbers = torch.from_numpy(self.scaled(plain, plain[training]).astype(np.float32))
        codes = np.column_stack([own[name] for name in CODES]).astype(np.uint8)
        self.codes = torch.from_numpy(codes)
        self.gap_scale = 0.0, 1.0

    @staticmethod
    def scaled(values: np.ndarray, known: np.ndarray) -> np.ndarray:
        spread = known.std(axis=0)
        return (values - known.mean(axis=0)) / np.where(spread > 0, spread, 1)

    def calibrate(self, batches: list[np.ndarray]) -> dict[str, torch.Tensor]:
        """Sets the scale for time gaps and counts links per account, which PNA needs."""
        gaps, counts = [], {name: torch.zeros(1, dtype=torch.long) for name in NAMES.values()}
        for scored in batches:
            sample = self.graph.sample(scored)
            for way, name in NAMES.items():
                edges = sample.edges[way]
                gaps.append(self.gaps(sample, edges.payment, sample.scored_by[edges.target]))
                found = torch.bincount(degree(edges.target, len(sample.account), torch.long))
                size = max(len(found), len(counts[name]))
                counts[name] = sum(
                    nn.functional.pad(part, (0, size - len(part))) for part in (found, counts[name])
                )
        every = torch.cat(gaps)
        self.gap_scale = float(every.mean()), max(float(every.std()), 1e-6)
        return counts

    def gaps(self, sample: Sample, payment: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
        time = self.graph.time
        return torch.log1p((time[sample.scored][owner] - time[payment]).float())

    def links(
        self, sample: Sample, way: tuple, source: torch.Tensor, target: torch.Tensor, payment
    ) -> Links:
        middle, spread = self.gap_scale
        gap = (self.gaps(sample, payment, sample.scored_by[target]) - middle) / spread
        # An account sees the number it gave the partner at the other end.
        port = 3 + WAYS.index(way)
        numbers = torch.column_stack([self.numbers[payment][:, [0, 1, 2, port]], gap])
        return Links(source, target, numbers, self.codes[payment].long())

    def batch(self, scored: np.ndarray) -> Batch:
        sample = self.graph.sample(scored)
        links = {
            name: self.links(sample, way, edges.source, edges.target, edges.payment)
            for way, name in NAMES.items()
            for edges in [sample.edges[way]]
        }
        own = self.links(sample, IN, sample.sender, sample.receiver, sample.scored)
        return Batch(sample.is_ego, links, own)


class Embed(nn.Module):
    """One linear layer over the numbers and one-hot codes, without building the one-hot table."""

    def __init__(self, width: int):
        super().__init__()
        self.numbers = nn.Linear(NUMBERS, width)
        self.codes = nn.ModuleList(nn.Embedding(size, width) for size in CODES.values())

    def forward(self, links: Links) -> torch.Tensor:
        total = self.numbers(links.numbers)
        for place, codes in enumerate(self.codes):
            total = total + codes(links.codes[:, place])
        return total


def edge_update(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, width))


class Network(nn.Module):
    def __init__(self, width: int, degrees: dict[str, torch.Tensor]):
        super().__init__()
        self.accounts = nn.Linear(2, width)  # a constant, and whether it is being scored
        self.embed = nn.ModuleDict({name: Embed(width) for name in degrees})
        self.convs = nn.ModuleList(
            nn.ModuleDict(
                {
                    name: PNAConv(
                        width,
                        width,
                        aggregators=["mean", "min", "max", "std"],
                        scalers=["identity", "amplification", "attenuation"],
                        deg=counts,
                        edge_dim=width,
                        towers=TOWERS,
                        divide_input=False,
                    )
                    for name, counts in degrees.items()
                }
            )
            for _ in range(LAYERS)
        )
        self.norms = nn.ModuleList(BatchNorm(width) for _ in range(LAYERS))
        # After the last layer only the scored payment is read, and it is updated as an IN link.
        self.updates = nn.ModuleList(
            nn.ModuleDict({name: edge_update(width) for name in names})
            for names in [list(degrees)] * (LAYERS - 1) + [["in"]]
        )
        self.read = nn.Sequential(
            nn.Linear(3 * width, 50),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(50, 25),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(25, 1),
        )

    def listen(self, layer: int, x: torch.Tensor, links: dict[str, Links], about: dict) -> list:
        return [
            conv(x, torch.stack([links[name].source, links[name].target]), about[name])
            for name, conv in self.convs[layer].items()
        ]

    def update(self, layer: int, name: str, x: torch.Tensor, ends: tuple, about) -> torch.Tensor:
        seen = torch.cat([x[ends[0]], x[ends[1]], about], dim=1)
        return about + self.updates[layer][name](seen) / 2

    def forward(self, batch: Batch) -> torch.Tensor:
        ego, links = batch.is_ego, batch.links
        x = self.accounts(torch.stack([torch.ones_like(ego), ego], dim=1).float())
        about = {name: self.embed[name](found) for name, found in links.items()}
        ends = batch.scored.source, batch.scored.target
        payment = self.embed["in"](batch.scored)

        told = self.listen(0, x, links, about)
        x = (x + self.norms[0](sum(told) / len(told)).relu()) / 2
        payment = self.update(0, "in", x, ends, payment)

        # Only the scored accounts are read after this layer, so only links into them still matter.
        near, keep = {}, ego.clone()
        for name, found in links.items():
            close = ego[found.target].nonzero().squeeze(1)
            near[name] = Links(*(getattr(found, part)[close] for part in Links.__annotations__))
            keep[near[name].source] = True
            joined = near[name].source, near[name].target
            about[name] = self.update(0, name, x, joined, about[name][close])
        place = keep.cumsum(0) - 1
        x, ego = x[keep], ego[keep]
        near = {
            name: Links(place[found.source], place[found.target], found.numbers, found.codes)
            for name, found in near.items()
        }
        told = self.listen(1, x, near, about)
        x = (x[ego] + self.norms[1]((sum(told) / len(told))[ego]).relu()) / 2
        place = ego.cumsum(0) - 1
        ends = tuple(place[(keep.cumsum(0) - 1)[end]] for end in ends)
        payment = self.update(1, "in", x, ends, payment)
        return self.read(torch.cat([x[ends[0]].relu(), x[ends[1]].relu(), payment], 1)).squeeze(1)


def shuffled(
    numbers: np.ndarray, rng: np.random.Generator, size: int = BATCH
) -> Iterator[np.ndarray]:
    order = rng.permutation(numbers)
    yield from (order[at : at + size] for at in range(0, len(order), size))


def average_loss(found: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Divided by the total weight, so larger weights don't act like a larger learning rate."""
    total = nn.functional.binary_cross_entropy_with_logits(
        found, labels.float(), weight, reduction="sum"
    )
    return total / weight.sum()


def learn(
    network: Network,
    batch: Batch,
    labels: torch.Tensor,
    weight: torch.Tensor,
    optimiser: torch.optim.Optimizer,
) -> float:
    network.train()
    loss = average_loss(network(batch), labels, weight)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    return float(loss.detach())


@torch.no_grad()
def score(network: Network, batch: Batch) -> np.ndarray:
    network.eval()
    return network(batch).cpu().numpy()
