"""Loads the simulator's numbers from settings.toml, and refuses any without a source."""

import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

FILE = Path(__file__).with_name("settings.toml")

Range = tuple[int, int]
"""Lowest and highest, both possible."""
Spread = tuple[float, float]
"""A log-normal curve: many small values, a few large ones. Its centre, then its width."""


@dataclass(frozen=True)
class Settings:
    accounts: int
    banks: int
    shops: int
    mules: Range
    new_mule_share: float
    new_person_share: float
    new_account_days: int
    oldest_account_days: int
    person_opening: Spread
    new_account_opening: Spread
    shop_opening: Spread
    normal_days: int
    waking_hours: Range
    night_share: float
    person_payments_a_day: float
    shop_payments_a_day: float
    person_payment: Spread
    """Centre is the average here, because that is what the source gives. Elsewhere, the middle."""
    shop_payment: Spread
    """Centre is the average."""
    paid_to_shops_share: float
    contacts: int
    stranger_share: float
    outside_share: float
    salary_chance_a_day: float
    salary: Spread
    withdrawals_a_day: float
    withdrawal: Spread
    cash_day_limit: int
    batch_share: float
    instant_day_limit: int
    instant_seconds: Range
    batch_every_minutes: int
    batch_credit_minutes: int
    reporting_delay_minutes: int
    scam_amount: Spread
    complaint_curve: tuple[tuple[float, float], ...]
    """Hours after the scam, and the share of victims who have complained by then."""
    hours_after_complaint: int
    wrong_complaint_chance: float
    wrong_amount_factor: tuple[float, float]
    repeat_complaint_chance: float
    repeat_after_hours: Range
    false_complaint_chance: float
    mule_delay_minutes: Spread
    thai_mule_delay_minutes: Spread
    retry_minutes: Spread
    seconds_between: Range
    mule_cut: tuple[float, float]
    fan_out: Range
    layers: Range
    cash_out_share: float
    small_payment: Range
    most_payments: int
    shop_purchase: Spread
    wait_hours: Spread
    bank_delay_minutes: Range
    hold_requests: int
    harm_budget: float
    mule_score_auc: float
    weak_mule_score_auc: float
    shop_looks_like_mule: float
    collector_share: float
    collections_a_day: float
    collection_payers: Range
    collection_payment: Spread
    collection_hours: int
    large_transfers_a_day: float
    large_transfer_known_payee: float
    large_transfer_passed_on: float
    bills_on_payday: float
    pass_on_minutes: Spread
    pass_on_share: tuple[float, float]
    pass_on_pieces: Range
    pass_on_outside_or_cash: tuple[float, float]


def _read(path: Path) -> dict[str, dict[str, Any]]:
    entries = tomllib.loads(path.read_text())
    expected = {field.name for field in fields(Settings)}
    if wrong := expected ^ entries.keys():
        raise ValueError(f"Settings missing or not recognised: {sorted(wrong)}")
    for name, entry in entries.items():
        if entry.keys() != {"value", "source"} or not entry["source"]:
            raise ValueError(f"{name} needs exactly a value and a source")
    return entries


def _as_tuple(value: Any) -> Any:
    return tuple(map(_as_tuple, value)) if isinstance(value, list) else value


def load(path: Path = FILE) -> Settings:
    values = {name: entry["value"] for name, entry in _read(path).items()}
    return Settings(**{name: _as_tuple(value) for name, value in values.items()})


def sources(path: Path = FILE) -> dict[str, str]:
    return {name: entry["source"] for name, entry in _read(path).items()}


def with_thai_speed(settings: Settings) -> Settings:
    """For the separate check only. The main result always uses `load()` as it is."""
    return replace(settings, mule_delay_minutes=settings.thai_mule_delay_minutes)
