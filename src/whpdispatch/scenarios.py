"""Scenario comparison helpers."""

from __future__ import annotations

import dataclasses

from .baseline import rule_based_dispatch
from .lp import solve_dispatch
from .model import BatterySpec, DispatchResult, SiteData

SCENARIO_NAMES = ("no DER", "PV+wind", "PV+wind+battery", "PV+wind+battery+WHP")


def compare_scenarios(site: SiteData, battery: BatterySpec | None) -> dict[str, DispatchResult]:
    """Solve the optimal dispatch for four nested asset configurations.

    ==========================  ====  =====  =======  ====
    scenario                    PV    wind   battery  WHP
    ==========================  ====  =====  =======  ====
    ``no DER``                  no    no     no       no
    ``PV+wind``                 yes   yes    no       no
    ``PV+wind+battery``         yes   yes    yes      no
    ``PV+wind+battery+WHP``     yes   yes    yes      yes
    ==========================  ====  =====  =======  ====

    All scenarios use the same load, tariff and grid limits, so differences
    between rows are attributable to the added asset. Investment costs are
    not part of the comparison.
    """
    no_whp = site.without(whp=True)
    return {
        "no DER": solve_dispatch(site.without(pv=True, wind=True, whp=True), None),
        "PV+wind": solve_dispatch(no_whp, None),
        "PV+wind+battery": solve_dispatch(no_whp, battery),
        "PV+wind+battery+WHP": solve_dispatch(site, battery),
    }


def compare_with_baseline(
    site: SiteData, battery: BatterySpec | None
) -> tuple[DispatchResult, DispatchResult]:
    """Rule-based dispatch and an LP dispatch on an equal footing.

    The rule-based dispatcher ends at whatever SoC its rules produce. To keep
    the comparison fair, the LP is solved with the same initial SoC and with
    the terminal SoC fixed to the rule-based final SoC, so neither method
    gains by leaving the battery emptier. The rule-based dispatch is then a
    feasible point of the LP and the LP cost cannot exceed the rule-based
    cost.

    Returns
    -------
    (rule_based, lp)
    """
    base = rule_based_dispatch(site, battery)
    if battery is None or battery.energy_kwh <= 0:
        return base, solve_dispatch(site, battery)
    matched = dataclasses.replace(
        battery,
        terminal="fixed",
        terminal_soc=float(base.soc_kwh[-1]) / battery.energy_kwh,
    )
    return base, solve_dispatch(site, matched)


_COLUMNS: tuple[tuple[str, str, int], ...] = (
    # header, format, width
    ("total cost", "{:,.0f}", 11),
    ("energy", "{:,.0f}", 9),
    ("demand", "{:,.0f}", 8),
    ("export rev", "{:,.0f}", 10),
    ("peak kW", "{:,.0f}", 8),
    ("import MWh", "{:,.1f}", 10),
    ("RE curt MWh", "{:,.2f}", 11),
    ("WHP MWh", "{:,.1f}", 8),
    ("self-suff %", "{:.1f}", 11),
    ("cycles", "{:.2f}", 7),
    ("CO2 t", "{:,.1f}", 7),
)


def _fmt(value: float | str | None, fmt: str) -> str:
    """Format a table cell; ``None`` becomes ``-`` and ``-0.00`` becomes ``0.00``."""
    if value is None:
        return "-"
    text = fmt.format(value)
    if text.startswith("-") and not any(ch in "123456789" for ch in text):
        text = text[1:]
    return text


def scenario_rows(results: dict[str, DispatchResult]) -> list[dict[str, float | str | None]]:
    """Scenario indicators as a list of dictionaries (one per scenario).

    Energies are converted to MWh and emissions to tonnes.
    """
    rows: list[dict[str, float | str | None]] = []
    for name, r in results.items():
        em = r.emissions_kg
        rows.append(
            {
                "scenario": name,
                "total cost": r.total_cost,
                "energy": r.energy_cost,
                "demand": r.demand_cost,
                "export rev": r.export_revenue,
                "peak kW": r.peak_import_kw,
                "import MWh": r.import_energy_kwh / 1e3,
                "RE curt MWh": r.curtailment_kwh / 1e3,
                "WHP MWh": r.whp_energy_kwh / 1e3,
                "self-suff %": 100.0 * r.self_sufficiency,
                "cycles": r.battery_cycles,
                "CO2 t": None if em is None else em / 1e3,
            }
        )
    return rows


def format_scenario_table(results: dict[str, DispatchResult]) -> str:
    """Fixed-width text table of :func:`scenario_rows`.

    Columns: total cost, energy cost, demand charge, export revenue (all in
    currency), peak grid import [kW], grid import [MWh], PV + wind
    curtailment [MWh], WHP energy used [MWh], self-sufficiency [%],
    equivalent full battery cycles, grid-import emissions [t CO2].
    """
    rows = scenario_rows(results)
    name_w = max(len("scenario"), *(len(str(r["scenario"])) for r in rows))
    header = f"{'scenario':<{name_w}}" + "".join(f" {h:>{w}}" for h, _, w in _COLUMNS)
    lines = [header, "-" * len(header)]
    for r in rows:
        cells = []
        for h, fmt, w in _COLUMNS:
            cells.append(f" {_fmt(r[h], fmt):>{w}}")
        lines.append(f"{r['scenario']:<{name_w}}" + "".join(cells))
    return "\n".join(lines)
