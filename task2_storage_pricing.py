from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd


DateInput = str | pd.Timestamp


def build_price_estimator(csv_file: str | Path) -> Callable[[str], float]:
    """
    Build a date -> price estimator from monthly natural gas snapshots.

    Historical dates are interpolated.
    Future dates are linearly extrapolated for one additional year.
    """
    path = Path(csv_file)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)
    df["Dates"] = pd.to_datetime(df["Dates"], format="%m/%d/%y")
    df["Prices"] = pd.to_numeric(df["Prices"])
    df = df.sort_values("Dates").reset_index(drop=True)

    x = df["Dates"].map(pd.Timestamp.toordinal).astype(float).to_numpy()
    y = df["Prices"].to_numpy(dtype=float)

    historical_start = df["Dates"].min()
    historical_end = df["Dates"].max()
    forecast_end = historical_end + pd.DateOffset(years=1)

    slope, intercept = np.polyfit(x, y, 1)

    def estimate_price(date_str: str) -> float:
        query_date = pd.to_datetime(date_str)
        if query_date < historical_start or query_date > forecast_end:
            raise ValueError(
                f"Date out of range. Allowed: {historical_start.date()} to {forecast_end.date()}"
            )

        q = float(query_date.toordinal())
        if query_date <= historical_end:
            return float(np.interp(q, x, y))
        return float(slope * q + intercept)

    return estimate_price


def price_storage_contract(
    injection_dates: Sequence[DateInput],
    withdrawal_dates: Sequence[DateInput],
    injection_volumes: Sequence[float],
    withdrawal_volumes: Sequence[float],
    max_storage_volume: float,
    max_injection_rate: float,
    max_withdrawal_rate: float,
    storage_cost_per_unit_per_day: float,
    injection_prices: Sequence[float] | None = None,
    withdrawal_prices: Sequence[float] | None = None,
    price_fn: Callable[[str], float] | None = None,
    fixed_storage_cost: float = 0.0,
    require_empty_at_end: bool = True,
) -> float:
    """
    Price a natural gas storage contract from the desk perspective.

    Cash-flow sign convention:
    - Injecting gas is a purchase (negative cash flow).
    - Withdrawing gas is a sale (positive cash flow).
    - Storage costs are deducted from value.
    """
    if len(injection_dates) != len(injection_volumes):
        raise ValueError("injection_dates and injection_volumes must have the same length.")
    if len(withdrawal_dates) != len(withdrawal_volumes):
        raise ValueError("withdrawal_dates and withdrawal_volumes must have the same length.")
    if max_storage_volume <= 0:
        raise ValueError("max_storage_volume must be positive.")
    if max_injection_rate <= 0 or max_withdrawal_rate <= 0:
        raise ValueError("max injection/withdrawal rates must be positive.")
    if storage_cost_per_unit_per_day < 0:
        raise ValueError("storage_cost_per_unit_per_day cannot be negative.")
    if fixed_storage_cost < 0:
        raise ValueError("fixed_storage_cost cannot be negative.")

    def _resolve_prices(
        dates: Sequence[DateInput], explicit_prices: Sequence[float] | None, side: str
    ) -> list[float]:
        if explicit_prices is not None:
            if len(explicit_prices) != len(dates):
                raise ValueError(f"{side}_prices length must match {side}_dates length.")
            return [float(p) for p in explicit_prices]
        if price_fn is None:
            raise ValueError(
                f"Missing {side}_prices. Provide explicit prices or pass price_fn."
            )
        return [float(price_fn(str(pd.to_datetime(d).date()))) for d in dates]

    inj_prices = _resolve_prices(injection_dates, injection_prices, "injection")
    wdr_prices = _resolve_prices(withdrawal_dates, withdrawal_prices, "withdrawal")

    events: list[tuple[pd.Timestamp, str, float, float]] = []
    for date, volume, price in zip(
        injection_dates, injection_volumes, inj_prices, strict=False
    ):
        vol = float(volume)
        if vol < 0:
            raise ValueError("Injection volumes must be non-negative.")
        if vol > max_injection_rate:
            raise ValueError(
                f"Injection volume {vol} exceeds max_injection_rate {max_injection_rate}."
            )
        events.append((pd.to_datetime(date), "inject", vol, float(price)))

    for date, volume, price in zip(
        withdrawal_dates, withdrawal_volumes, wdr_prices, strict=False
    ):
        vol = float(volume)
        if vol < 0:
            raise ValueError("Withdrawal volumes must be non-negative.")
        if vol > max_withdrawal_rate:
            raise ValueError(
                f"Withdrawal volume {vol} exceeds max_withdrawal_rate {max_withdrawal_rate}."
            )
        events.append((pd.to_datetime(date), "withdraw", vol, float(price)))

    if not events:
        return -float(fixed_storage_cost)

    events.sort(key=lambda x: x[0])

    contract_value = 0.0
    inventory = 0.0
    prev_date = events[0][0]

    for date, action, volume, price in events:
        holding_days = (date - prev_date).days
        if holding_days < 0:
            raise ValueError("Event dates must be valid and sortable.")

        # Carrying cost for inventory held between event dates.
        contract_value -= inventory * storage_cost_per_unit_per_day * holding_days

        if action == "inject":
            inventory += volume
            if inventory > max_storage_volume + 1e-9:
                raise ValueError(
                    "Storage capacity breached. Reduce injections or increase max_storage_volume."
                )
            contract_value -= price * volume
        else:
            inventory -= volume
            if inventory < -1e-9:
                raise ValueError(
                    "Inventory went negative. Withdrawals exceed injected volume."
                )
            contract_value += price * volume

        prev_date = date

    contract_value -= fixed_storage_cost

    if require_empty_at_end and abs(inventory) > 1e-9:
        raise ValueError(
            "Final inventory is not zero. Add withdrawal events or set require_empty_at_end=False."
        )

    return float(contract_value)


def _find_price_csv() -> Path:
    candidates = [
        Path("Nat_Gas (1).csv"),
        Path("Nat_Gas.csv"),
        Path(r"C:\Users\rishi\Downloads\Nat_Gas (1).csv"),
        Path(r"C:\Users\rishi\Downloads\Nat_Gas.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find Nat_Gas CSV in local folder or Downloads.")


def run_sample_scenarios() -> None:
    csv_path = _find_price_csv()
    estimate_price = build_price_estimator(csv_path)

    print(f"Using data: {csv_path}")

    # Scenario 1: one inject, one withdraw
    value_1 = price_storage_contract(
        injection_dates=["2024-04-30"],
        withdrawal_dates=["2024-12-31"],
        injection_volumes=[100_000.0],
        withdrawal_volumes=[100_000.0],
        max_storage_volume=250_000.0,
        max_injection_rate=150_000.0,
        max_withdrawal_rate=150_000.0,
        storage_cost_per_unit_per_day=0.0008,
        price_fn=estimate_price,
        fixed_storage_cost=20_000.0,
    )
    print(f"Scenario 1 contract value: {value_1:,.2f}")

    # Scenario 2: multiple injections and withdrawals
    value_2 = price_storage_contract(
        injection_dates=["2024-03-31", "2024-04-30"],
        withdrawal_dates=["2024-11-30", "2024-12-31"],
        injection_volumes=[80_000.0, 70_000.0],
        withdrawal_volumes=[70_000.0, 80_000.0],
        max_storage_volume=300_000.0,
        max_injection_rate=100_000.0,
        max_withdrawal_rate=100_000.0,
        storage_cost_per_unit_per_day=0.0007,
        price_fn=estimate_price,
        fixed_storage_cost=30_000.0,
    )
    print(f"Scenario 2 contract value: {value_2:,.2f}")


def run_basic_tests() -> None:
    # Test 1: simple hand-check (no storage cost).
    simple = price_storage_contract(
        injection_dates=["2026-01-01"],
        withdrawal_dates=["2026-02-01"],
        injection_volumes=[1_000_000.0],
        withdrawal_volumes=[1_000_000.0],
        max_storage_volume=1_500_000.0,
        max_injection_rate=1_000_000.0,
        max_withdrawal_rate=1_000_000.0,
        storage_cost_per_unit_per_day=0.0,
        injection_prices=[2.0],
        withdrawal_prices=[3.0],
    )
    assert abs(simple - 1_000_000.0) < 1e-9

    # Test 2: same trade with fixed storage cost.
    with_fixed = price_storage_contract(
        injection_dates=["2026-01-01"],
        withdrawal_dates=["2026-02-01"],
        injection_volumes=[1_000_000.0],
        withdrawal_volumes=[1_000_000.0],
        max_storage_volume=1_500_000.0,
        max_injection_rate=1_000_000.0,
        max_withdrawal_rate=1_000_000.0,
        storage_cost_per_unit_per_day=0.0,
        injection_prices=[2.0],
        withdrawal_prices=[3.0],
        fixed_storage_cost=400_000.0,
    )
    assert abs(with_fixed - 600_000.0) < 1e-9

    # Test 3: inventory breach should fail.
    failed = False
    try:
        price_storage_contract(
            injection_dates=["2026-01-01", "2026-01-02"],
            withdrawal_dates=["2026-02-01"],
            injection_volumes=[800_000.0, 800_000.0],
            withdrawal_volumes=[100_000.0],
            max_storage_volume=1_000_000.0,
            max_injection_rate=1_000_000.0,
            max_withdrawal_rate=1_000_000.0,
            storage_cost_per_unit_per_day=0.0,
            injection_prices=[2.0, 2.0],
            withdrawal_prices=[3.0],
            require_empty_at_end=False,
        )
    except ValueError:
        failed = True
    assert failed

    print("Basic tests passed.")


if __name__ == "__main__":
    run_basic_tests()
    run_sample_scenarios()
