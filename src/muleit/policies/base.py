"""What every rule must look like."""

from dataclasses import dataclass
from typing import Protocol

from muleit.sim.observation import Observation


@dataclass(frozen=True)
class HoldRequest:
    account: str
    amount: int


class Rule(Protocol):
    """One rule playing one case. It may remember what it has seen."""

    def decide(self, observation: Observation) -> list[HoldRequest]:
        """Called whenever there is news. Never more than `observation.requests_left`."""
        ...
