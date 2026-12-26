"""Money saved and harm done, as docs/m2-plan.md section 5 defines them."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, median

from muleit.sim.case import Case
from muleit.sim.payments import HOUR
from muleit.sim.truth import Truth
from muleit.sim.world import Kind

DAY_HOURS = 24


@dataclass(frozen=True)
class HeldPerson:
    """An innocent person or shop who had money held."""

    account: str
    is_shop: bool
    hours: float
    """From the first hold until the case ends."""
    paise: int
    share_of_balance: float


@dataclass(frozen=True)
class Score:
    """One player in one case."""

    saved_paise: int
    """Stolen money held at the end."""
    left_paise: int
    """Stolen money still in the system at the victim's first complaint, before anyone acted."""
    stolen_paise: int
    paise_hours: float
    """Innocent people's money held, times the hours it was held."""
    held: tuple[HeldPerson, ...]

    @property
    def saved_share(self) -> float:
        return self.saved_paise / self.left_paise

    @property
    def harm(self) -> float:
        """0.10 is like holding a tenth of the stolen amount for one day."""
        return self.paise_hours / (self.left_paise * DAY_HOURS)


def score_case(case: Case, truth: Truth, left_paise: int) -> Score:
    """Call it when the case has run to its end.

    All money held in an innocent account is harm, even the stolen part: a shop that was paid in
    good faith can't spend it.
    """
    kinds = {account.name: account.kind for account in case.world.accounts}
    paise_hours = 0.0
    people: dict[str, HeldPerson] = {}
    for hold in sorted(case.simulation.holds.values(), key=lambda hold: hold.time):
        kind = kinds[hold.account]
        if kind.is_mule or not hold.applied:
            continue
        hours = (case.end - hold.time) / HOUR
        paise_hours += hold.applied * hours
        before = people.get(hold.account)
        paise = hold.applied + (before.paise if before else 0)
        people[hold.account] = HeldPerson(
            account=hold.account,
            is_shop=kind is Kind.SHOP,
            hours=before.hours if before else hours,
            paise=paise,
            share_of_balance=paise / hold.balance,
        )
    return Score(
        saved_paise=sum(truth.held_stolen(account) for account in truth.accounts),
        left_paise=left_paise,
        stolen_paise=case.victim.amount,
        paise_hours=paise_hours,
        held=tuple(people.values()),
    )


def summarise(scores: Sequence[Score]) -> dict[str, float | None]:
    """One player over many cases."""
    held = [person for score in scores for person in score.held]
    left = sum(score.left_paise for score in scores)
    can_save = [score for score in scores if score.left_paise]

    def per_100(count: int) -> float:
        return 100 * count / len(scores)

    def middle(values: list[float]) -> float | None:
        return median(values) if values else None

    return {
        "cases": len(scores),
        "cases_with_nothing_left": len(scores) - len(can_save),
        "money_saved": mean(score.saved_share for score in can_save),
        "rupee_share_saved": sum(score.saved_paise for score in scores) / left,
        # Added up first, so one tiny case can't decide it. This is what the budget is checked on.
        "harm": sum(score.paise_hours for score in scores) / (left * DAY_HOURS),
        "harm_average_of_cases": mean(score.harm for score in can_save),
        "people_held_per_100_cases": per_100(sum(not person.is_shop for person in held)),
        "shops_held_per_100_cases": per_100(sum(person.is_shop for person in held)),
        "held_over_24_hours_per_100_cases": per_100(sum(p.hours > DAY_HOURS for p in held)),
        "hours_held_middle": middle([person.hours for person in held]),
        "hours_held_longest": max((person.hours for person in held), default=None),
        "rupees_held_middle": middle([person.paise / 100 for person in held]),
        "share_of_balance_held_middle": middle([person.share_of_balance for person in held]),
    }
