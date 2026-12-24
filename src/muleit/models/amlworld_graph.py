"""Samples each payment's neighbourhood with pyg-lib, using strictly earlier minutes only.

pyg-lib keeps neighbours whose time equals the time it is given, so it is given the minute before
the payment being scored. Every sample is then checked again, and a later payment stops the run.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import HeteroData
from torch_geometric.sampler import EdgeSamplerInput, HeteroSamplerOutput, NeighborSampler

from muleit.models import amlworld_inputs as inputs

FIRST, SECOND = 15, 10  # payments in, and as many out, for each account at each step
# Messages flow from source to target. IN brings news of money received, OUT of money sent.
IN = ("account", "paid", "account")
OUT = ("account", "paid_by", "account")
WAYS = (IN, OUT)


@dataclass(frozen=True)
class Edges:
    source: torch.Tensor  # places in the sample's list of nodes
    target: torch.Tensor
    payment: torch.Tensor  # places in the list of all payments


@dataclass(frozen=True)
class Sample:
    """Separate small graphs, one for each payment being scored."""

    scored: torch.Tensor
    account: torch.Tensor  # used to join copies and in tests, never an input
    scored_by: torch.Tensor  # which scored payment each node belongs to
    is_ego: torch.Tensor
    sender: torch.Tensor  # the node of each scored payment's sender
    receiver: torch.Tensor
    edges: dict[tuple[str, str, str], Edges]


def port_numbers(payments: inputs.Payments) -> np.ndarray:
    """The sender's number among the receiver's payers, and the receiver's among the payees.

    One more than the number of different partners first seen in earlier minutes. It is fixed when
    the pair first meets.
    """
    sender, receiver, minutes = payments.sender, payments.receiver, payments.minutes
    pair = sender * (int(max(sender.max(), receiver.max())) + 1) + receiver
    _, first, same = np.unique(pair, return_index=True, return_inverse=True)
    met = np.sort(first)
    numbers = []
    for account in (receiver, sender):
        history = inputs.History(account[met], minutes[met])
        numbers.append(1 + history.ask(account[first], minutes[first]).count[same])
    return np.stack(numbers, axis=1)


class Graph:
    def __init__(self, payments: inputs.Payments):
        self.payments, self.minutes = payments, payments.minutes
        self.ports = port_numbers(payments)
        self.sender = torch.from_numpy(payments.sender.astype(np.int64))
        self.receiver = torch.from_numpy(payments.receiver.astype(np.int64))
        self.time = torch.from_numpy(payments.minutes.astype(np.int64))
        self.size = int(max(self.sender.max(), self.receiver.max())) + 1
        data = HeteroData()
        data["account"].num_nodes = self.size
        data[IN].edge_index = torch.stack([self.sender, self.receiver])
        data[OUT].edge_index = torch.stack([self.receiver, self.sender])
        for way in WAYS:
            data[way].time = self.time
        self.sampler = NeighborSampler(
            data,
            num_neighbors={way: [FIRST, SECOND] for way in WAYS},
            time_attr="time",
            temporal_strategy="last",
        )

    def draw(self, scored: np.ndarray, until: np.ndarray) -> HeteroSamplerOutput:
        """The raw sample: payments up to and including the minute `until`."""
        numbers = torch.from_numpy(np.asarray(scored, np.int64))
        found = self.sampler.sample_from_edges(
            EdgeSamplerInput(
                input_id=None,
                row=self.sender[numbers],
                col=self.receiver[numbers],
                time=torch.from_numpy(np.asarray(until, np.int64)),
                input_type=IN,
            )
        )
        # The sampler sorts its own copy of the links and returns places in that copy.
        order = self.sampler.edge_permutation
        found.edge = {way: order[way][found.edge[way]] for way in WAYS}
        return found

    def sample(self, scored: np.ndarray) -> Sample:
        found = self.draw(scored, self.minutes[scored] - 1)
        numbers = torch.from_numpy(np.asarray(scored, np.int64))
        # The sender's and receiver's samples are drawn apart. Join copies of the same account.
        keys = found.batch["account"] * self.size + found.node["account"]
        nodes, place = keys.unique(return_inverse=True)
        scored_by, account = nodes // self.size, nodes % self.size
        edges = {}
        for way in WAYS:
            source, target = place[found.row[way]], place[found.col[way]]
            payment, owner = found.edge[way], scored_by[target]
            if not bool((self.time[payment] < self.time[numbers][owner]).all()):
                raise RuntimeError("A sampled payment is not earlier than the one being scored")
            # A payment reached from both ends is kept once.
            once = (owner * len(self.time) + payment).unique(return_inverse=True)[1]
            first = torch.full((int(once.max()) + 1 if len(once) else 0,), len(once))
            first.scatter_reduce_(0, once, torch.arange(len(once)), "amin")
            edges[way] = Edges(source[first], target[first], payment[first])
        owners = torch.arange(len(numbers)) * self.size
        ends = [
            torch.searchsorted(nodes, owners + account_of[numbers])
            for account_of in (self.sender, self.receiver)
        ]
        is_ego = torch.zeros(len(nodes), dtype=torch.bool)
        is_ego[ends[0]] = is_ego[ends[1]] = True
        return Sample(numbers, account, scored_by, is_ego, ends[0], ends[1], edges)
