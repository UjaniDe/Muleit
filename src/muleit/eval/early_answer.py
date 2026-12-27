"""The quick answer: does a trained model beat the best simple rule before anyone complains?

For each left-out tactic, everything is chosen on the other two. docs/early-action-plan.md fixes
the budget, the marks and the number of settings.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import repeat

import numpy as np

from muleit.eval.early_replay import EarlyCase, record, replay
from muleit.eval.practice import gap_interval
from muleit.models import early_trees
from muleit.policies.early import COLUMNS, early_rules
from muleit.sim.criminals import Tactic
from muleit.sim.settings import Settings

BUDGET, MOST_HARM = 5.0, 5.5
"""Hours that innocent payments wait, per 1,000. Every stopped payment waits one hour."""
MOST_HARM_APART = 1.10
LEAST_STOPPED, LEAST_GAP, CLOSE = 0.10, 0.05, 0.05
RATES = 0.5, 1, 2, 3, 4, 5, 6, 8, 10
"""The model's limits: innocent payments stopped per 1,000 on the tuning cases. With 4 settings of
the trees, that makes 36."""
KEEP_INNOCENT = 0.2
"""Trains on one innocent payment in five, each counted five times."""
PAYMENTS_PER_SCAM = 100_000
"""A guess at real life. See the plan."""

Names = Mapping[str, Mapping[Tactic, list[tuple[int, Tactic]]]]


@dataclass(frozen=True)
class Played:
    """What a list of settings did. One row for each case, one column for each setting."""

    saved: np.ndarray
    """Share of the case's stolen money."""
    alerts: np.ndarray
    """Right ones."""
    wrong: np.ndarray
    """Innocent payments stopped."""
    innocent: np.ndarray
    """All innocent payments, for each case."""

    def only(self, rows: np.ndarray) -> "Played":
        return Played(self.saved[rows], self.alerts[rows], self.wrong[rows], self.innocent[rows])

    def harm(self) -> np.ndarray:
        return 1000 * self.wrong.sum(axis=0) / self.innocent.sum()

    def mixed(self, mix: "Mix") -> "Played":
        """The average of the coin flip, so that luck with the coin adds no noise."""
        weights = np.zeros(self.saved.shape[1] + 1)  # the last one stops nothing
        weights[mix.first] += mix.weight
        weights[mix.second] += 1 - mix.weight
        used = weights[:-1, None]
        return Played(self.saved @ used, self.alerts @ used, self.wrong @ used, self.innocent)


@dataclass(frozen=True)
class Mix:
    """Use setting `first` in this share of cases, `second` in the rest. -1 means stop nothing."""

    first: int
    second: int
    weight: float
    saved: float


def best_mix(saved: np.ndarray, harm: np.ndarray, budget: float) -> Mix:
    """The one or two settings that save most, on average, with harm no higher than the budget."""
    saved, harm = np.append(saved, 0.0), np.append(harm, 0.0)
    nothing = len(saved) - 1

    def place(n: int) -> int:
        return -1 if n == nothing else int(n)

    inside = np.flatnonzero(harm <= budget)
    best = max(inside, key=lambda n: (saved[n], -harm[n]))
    found = Mix(place(best), place(best), 1.0, float(saved[best]))
    for low in inside:
        for high in np.flatnonzero(harm > budget):
            weight = (harm[high] - budget) / (harm[high] - harm[low])
            both = weight * saved[low] + (1 - weight) * saved[high]
            if both > found.saved:
                found = Mix(place(low), place(high), float(weight), float(both))
    return found


def play(case: EarlyCase, stops: np.ndarray) -> tuple[list[float], list[int], list[int], int]:
    """`stops` has a row for each setting and a column for each payment."""
    results = [replay(case, stopped) for stopped in stops]
    return (
        [saved / case.stolen_paise for saved, _ in results],
        [alerts for _, alerts in results],
        stops[:, case.innocent].sum(axis=1).tolist(),
        int(case.innocent.sum()),
    )


def play_all(cases: list[EarlyCase], stops: list[np.ndarray], run: Callable) -> Played:
    found = list(run(play, cases, stops, chunksize=10))
    return Played(*(np.array(column) for column in zip(*found, strict=True)))


def training_rows(cases: list[EarlyCase]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Payments, hours, labels and weights. A mule's payment that is mostly its own money is left
    out: it is neither a good example of a scam nor an innocent payment."""
    payments = np.concatenate([case.payments for case in cases])
    hours = np.concatenate([case.hour for case in cases])[:, None]
    innocent = np.concatenate([case.innocent for case in cases])
    stolen = ~innocent & (np.concatenate([case.stolen_share for case in cases]) >= 0.5)
    kept = innocent | stolen
    weights = np.where(innocent, 1 / KEEP_INNOCENT, 1.0)
    return payments[kept], hours[kept], stolen[kept], weights[kept]


def answer_for(
    gap: float,
    interval: tuple[float, float],
    stopped: float,
    harm: tuple[float, float],
    shortcut_is_close: bool,
) -> tuple[str, list[str]]:
    """Yes, no or unclear, with the reasons. `stopped` is the best player's share."""
    no = []
    if stopped < LEAST_STOPPED:
        no.append("the best early player stops under 10% of the stolen money")
    if gap < LEAST_GAP:
        no.append("the model is not 5 points better than the best rule")
    if no:
        return "no", no
    unclear = []
    if interval[0] <= 0:
        unclear.append("the interval includes 0")
    if max(harm) > MOST_HARM or max(harm) > MOST_HARM_APART * min(harm):
        unclear.append("harm is off")
    if shortcut_is_close:
        unclear.append("a shortcut comes close to the full model")
    return ("unclear", unclear) if unclear else ("yes", [])


def summary(played: Played, stolen: np.ndarray) -> dict:
    """`played` has one column: a player's frozen mix."""
    harm = float(played.harm()[0])
    right, wrong = float(played.alerts.sum()), float(played.wrong.sum())
    each_scam = right / len(stolen)
    in_real_life = harm / 1000 * PAYMENTS_PER_SCAM
    return {
        "cases": len(stolen),
        "stolen_money_stopped": float(played.saved.mean()),
        "of_all_rupees": float((played.saved[:, 0] * stolen).sum() / stolen.sum()),
        "harm": harm,
        "right_alerts_per_scam": each_scam,
        "alerts_that_are_right_in_our_simulator": right / (right + wrong) if right else 0.0,
        "alerts_that_are_right_at_1_scam_in_100000_payments_GUESS": (
            each_scam / (each_scam + in_real_life) if right else 0.0
        ),
    }


def quick_answer(names: Names, settings: Settings, early_days: int, run: Callable) -> dict:
    tactics = list(names["answer"])

    def recorded(part: str, keep: float = 1.0) -> dict[Tactic, list[EarlyCase]]:
        return {
            t: list(
                run(record, chosen, repeat(settings), repeat(early_days), repeat(keep), chunksize=5)
            )
            for t, chosen in names[part].items()
        }

    training = recorded("training", KEEP_INNOCENT)
    tuning, answers = recorded("tuning"), recorded("answer")
    rules = early_rules()

    def play_rules(cases: list[EarlyCase]) -> dict[str, Played]:
        return {
            kind: play_all(
                cases, [np.array([r.stops(c.payments) for r in tried]) for c in cases], run
            )
            for kind, tried in rules.items()
        }

    ruled = {t: play_rules(tuning[t]) for t in tactics}
    ruled_answers = {t: play_rules(answers[t]) for t in tactics}
    parts: dict[str, dict[str, Played]] = {}
    chosen: dict[str, dict] = {}
    for left_out in tactics:
        others = [t for t in tactics if t is not left_out]
        mixes = {}
        for kind in rules:
            tuned = _join([ruled[t][kind] for t in others])
            mixes[kind] = best_mix(tuned.saved.mean(axis=0), tuned.harm(), BUDGET)
        best = max(mixes, key=lambda kind: mixes[kind].saved)
        found = {kind: ruled_answers[left_out][kind].mixed(mixes[kind]) for kind in rules}
        found["best rule"] = found[best]
        chosen[left_out.value] = {
            "best_rule": best,
            "rules": {
                kind: _describe(mix, [str(r) for r in rules[kind]]) for kind, mix in mixes.items()
            },
        }
        payments, hours, labels, weights = training_rows([c for t in others for c in training[t]])
        tuning_cases = [case for t in others for case in tuning[t]]
        for player, column in (("model", None), ("amount alone", 0), ("time of day alone", -1)):
            if column is None:
                values, use = payments, COLUMNS
            elif column == 0:
                values, use = payments[:, :1], COLUMNS[:1]
            else:
                values, use = hours, ("hour",)
            found[player], how = _model(
                (values, labels, weights, use), tuning_cases, answers[left_out], run
            )
            chosen[left_out.value][player] = how
        parts[left_out.value] = found

    stolen = {t.value: np.array([c.stolen_paise for c in answers[t]], dtype=float) for t in tactics}
    all_stolen = np.concatenate(list(stolen.values()))
    whole = {
        player: _join([parts[t.value][player] for t in tactics])
        for player in parts[tactics[0].value]
    }
    table = {player: summary(played, all_stolen) for player, played in whole.items()}
    gaps = whole["model"].saved[:, 0] - whole["best rule"].saved[:, 0]
    gap, interval = float(gaps.mean()), gap_interval(gaps.tolist())
    full = table["model"]["stolen_money_stopped"]
    close = [
        name
        for name in ("amount alone", "time of day alone")
        if table[name]["stolen_money_stopped"] > full - CLOSE
    ]
    verdict, why = answer_for(
        gap,
        interval,
        max(full, table["best rule"]["stolen_money_stopped"]),
        (table["best rule"]["harm"], table["model"]["harm"]),
        bool(close),
    )
    return {
        "answer": verdict,
        "why": why,
        "gap": gap,
        "gap_interval": interval,
        "gap_in_rupees": table["model"]["of_all_rupees"] - table["best rule"]["of_all_rupees"],
        "shortcuts_that_come_close": close,
        "table": table,
        "by_left_out_tactic": {
            name: {
                "gap": float((d := p["model"].saved[:, 0] - p["best rule"].saved[:, 0]).mean()),
                "gap_interval": gap_interval(d.tolist()),
                "table": {player: summary(played, stolen[name]) for player, played in p.items()},
            }
            for name, p in parts.items()
        },
        "chosen": chosen,
        "each_case": [
            {
                "seed": seed,
                "stolen_rupees": case.stolen_paise / 100,
                "best_rule": round(float(parts[t.value]["best rule"].saved[n, 0]), 4),
                "model": round(float(parts[t.value]["model"].saved[n, 0]), 4),
            }
            for t in tactics
            for n, ((seed, _), case) in enumerate(zip(names["answer"][t], answers[t], strict=True))
        ],
    }


def _join(played: list[Played]) -> Played:
    return Played(
        *(
            np.concatenate([getattr(p, name) for p in played])
            for name in ("saved", "alerts", "wrong", "innocent")
        )
    )


def _describe(mix: Mix, settings: list[str]) -> dict:
    def name(place: int) -> str:
        return "stop nothing" if place == -1 else settings[place]

    return {
        "in_this_share_of_cases": mix.weight,
        "use": name(mix.first),
        "otherwise": name(mix.second),
        "saved_on_tuning_cases": mix.saved,
    }


def _model(
    rows: tuple, tuning: list[EarlyCase], answers: list[EarlyCase], run: Callable
) -> tuple[Played, dict]:
    values, labels, weights, columns = rows

    def inputs(case: EarlyCase) -> np.ndarray:
        if columns == ("hour",):
            return case.hour[:, None]
        return case.payments[:, : len(columns)]

    cases = [*tuning, *answers]
    ends = np.cumsum([len(case.innocent) for case in cases])[:-1]
    data = np.concatenate([inputs(case) for case in cases])
    is_innocent = np.concatenate([case.innocent for case in tuning])
    limits: list[str] = []
    stops: list[list[np.ndarray]] = [[] for _ in cases]
    for setting in early_trees.SETTINGS:
        model = early_trees.train(values, labels, weights, setting, columns)
        scores = early_trees.predict(model, data)
        innocent_scores = scores[: len(is_innocent)][is_innocent]
        for rate in RATES:
            limit = np.quantile(innocent_scores, 1 - rate / 1000)
            limits.append(f"{setting}, stops {rate} in 1,000")
            for n, of_case in enumerate(np.split(scores > limit, ends)):
                stops[n].append(of_case)
    ready = [np.array(of_case) for of_case in stops]
    tuned = play_all(tuning, ready[: len(tuning)], run)
    mix = best_mix(tuned.saved.mean(axis=0), tuned.harm(), BUDGET)
    return play_all(answers, ready[len(tuning) :], run).mixed(mix), _describe(mix, limits)
