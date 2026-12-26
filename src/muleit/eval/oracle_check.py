"""Is the oracle really close to the best possible? Checked by trying every choice in tiny cases.

The best is found with hindsight: each choice is played to the end, then the best one is kept.
Everyone plays by the same rules, so a request is never for more than the stolen money there then.

Every choice of mule account and moment is tried. Trying the innocent accounts too would take about
half an hour a case, so they are credited instead: each unused hold counts as saving the most stolen
money an innocent account ever had, with no harm. Nobody could do better than that, so it can only
make the check harder for the oracle.
"""

import pickle
from dataclasses import dataclass, replace

from muleit.eval.play import PreparedCase
from muleit.eval.scoring import score_case
from muleit.ledger.tracing import Tracer
from muleit.sim.case import Case
from muleit.sim.events import Event, PlaceHold, SettleTransfer
from muleit.sim.settings import Settings
from muleit.sim.simulation import Simulation
from muleit.sim.truth import Truth


def tiny_settings(settings: Settings) -> Settings:
    """At most 5 mules and 2 holds. Everything about time stays the same."""
    return replace(
        settings,
        accounts=40,
        shops=5,
        mules=(2, 5),
        fan_out=(2, 4),
        most_payments=6,
        hold_requests=2,
    )


@dataclass(frozen=True)
class Best:
    saved_paise: int
    """With the generous credit for innocent accounts. The oracle is compared with this."""
    from_mules_paise: int
    """From the mule accounts alone, every choice of which was tried."""
    tried: int
    """How many different sets of holds were played to the end."""


def best_with_hindsight(prepared: PreparedCase, method: type[Tracer], holds: int = 2) -> Best:
    case, truth = prepared.copy(method)
    case.simulation.run_until(case.first_complaint)
    search = _Search(case, prepared.left[method])
    search.explore(_freeze(case, truth), holds, "hold")
    return Best(search.best, search.best_from_mules, search.tried)


def _freeze(case: Case, truth: Truth) -> bytes:
    # What has already happened isn't needed to carry on, and copying it takes most of the time.
    case.simulation.done.clear()
    case.simulation.refused.clear()
    truth.touched.clear()
    return pickle.dumps((case, truth), pickle.HIGHEST_PROTOCOL)


class _Watcher:
    """Notes what happens to the stolen money while a copy of the case plays on."""

    def __init__(self, truth: Truth, mules: set[str]) -> None:
        self._truth = truth
        self._mules = mules
        self.changes: dict[str, list[tuple[int, bool]]] = {m: [] for m in truth.accounts & mules}
        """For each mule account, when money moved and whether it was coming in."""
        self.most = {a: truth.stolen(a) for a in truth.accounts - mules}
        """The most stolen money each innocent account has had."""
        self._seen = len(truth.touched)

    def __call__(self, event: Event, simulation: Simulation) -> None:
        for time, account in self._truth.touched[self._seen :]:
            if account in self._mules:
                came_in = isinstance(event, SettleTransfer)
                self.changes.setdefault(account, []).append((time, came_in))
            else:
                self.most[account] = max(self.most.get(account, 0), self._truth.stolen(account))
        self._seen = len(self._truth.touched)


class _Search:
    def __init__(self, case: Case, left: int) -> None:
        self._mules = {account.name for account in case.world.accounts if account.kind.is_mule}
        banks = case.simulation.banks
        self._delays = {mule: case.bank_delays[banks[mule]] for mule in self._mules}
        self._left = left
        self.best = 0
        self.best_from_mules = 0
        self.tried = 0

    def explore(self, state: bytes, holds: int, name: str) -> None:
        """Play on with no more holds, then with each possible next hold."""
        case, truth = pickle.loads(state)  # only ever our own bytes, made in this process
        start = case.simulation.now
        watcher = _Watcher(truth, self._mules)
        case.simulation.listeners.append(watcher)
        case.simulation.run_until(case.end)
        self.tried += 1
        saved = score_case(case, truth, self._left).saved_paise
        credit = sum(sorted(watcher.most.values(), reverse=True)[:holds])
        self.best_from_mules = max(self.best_from_mules, saved)
        self.best = max(self.best, saved + credit)
        just_landed = case.simulation.holds.get(name)
        if not holds or (just_landed and not just_landed.applied):
            return  # a hold that caught nothing is the same as not asking
        moments = self._moments(watcher.changes, start, case.end)
        case, truth = pickle.loads(state)
        for time in sorted(moments):
            case.simulation.run_until(time)
            here = None
            for account in sorted(moments[time]):
                if amount := truth.stolen(account) - truth.held_stolen(account):
                    here = here or _freeze(case, truth)
                    self._try(here, account, amount, holds - 1, f"{name}-{time}-{account}")

    def _try(self, state: bytes, account: str, amount: int, holds: int, name: str) -> None:
        case, truth = pickle.loads(state)
        time = case.simulation.now + self._delays[account]
        case.simulation.schedule(PlaceHold(time, name, name, account, amount))
        self.explore(_freeze(case, truth), holds, name)

    def _moments(
        self, changes: dict[str, list[tuple[int, bool]]], start: int, end: int
    ) -> dict[int, set[str]]:
        """Every moment to ask that could make a difference, and for which accounts.

        What a request achieves depends only on what had happened in that account when it was made,
        and what had happened when it lands. So one moment between each two changes is enough.
        """
        moments: dict[int, set[str]] = {}
        for account, found in changes.items():
            delay = self._delays[account]
            times = {start}
            for time, came_in in found:
                # A hold goes before a payment at the same instant, so it can stop it. One
                # microsecond later is just after the payment.
                times |= {time, time - delay} | (set() if came_in else {time - delay + 1})
            for time in times:
                if start <= time <= end - delay:
                    moments.setdefault(time, set()).add(account)
        return moments
