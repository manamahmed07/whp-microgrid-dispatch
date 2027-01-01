"""Optimality checks: LP vs rule-based baseline, monotonicity, brute force."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from whpdispatch import (
    BatterySpec,
    SiteData,
    compare_scenarios,
    compare_with_baseline,
    rule_based_dispatch,
    solve_dispatch,
    synthetic_site,
)

BATTERY = BatterySpec(energy_kwh=2000.0, power_kw=1000.0, initial_soc=0.5, throughput_cost=0.01)


# --------------------------------------------------------------------------
# LP cost <= rule-based cost
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_lp_cost_not_above_rule_based(seed: int) -> None:
    """With matched initial and final SoC the baseline is LP-feasible, so LP <= baseline."""
    site = synthetic_site(days=4, dt_h=0.5, seed=seed)
    base, lp = compare_with_baseline(site, BATTERY)
    assert base.method == "rule-based" and lp.method == "lp"
    assert lp.soc_initial_kwh == pytest.approx(base.soc_initial_kwh)
    assert lp.soc_kwh[-1] == pytest.approx(base.soc_kwh[-1], abs=1e-6)
    assert lp.total_cost <= base.total_cost + 1e-6
    # on these sites (time-of-use price and demand charge) the gain is material
    assert lp.total_cost < 0.99 * base.total_cost


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_lp_cost_not_above_rule_based_without_battery(seed: int) -> None:
    site = synthetic_site(days=3, dt_h=1.0, seed=seed)
    base, lp = compare_with_baseline(site, None)
    assert lp.total_cost <= base.total_cost + 1e-6


def test_rule_based_equals_lp_when_nothing_to_optimise() -> None:
    """Flat price, no demand charge, no export value, no battery: greedy is optimal."""
    site = synthetic_site(days=2, dt_h=1.0, seed=7, export_price=0.0, demand_charge_per_kw_month=0.0)
    site = dataclasses.replace(site, import_price=0.12)
    base = rule_based_dispatch(site, None)
    lp = solve_dispatch(site, None)
    assert lp.total_cost == pytest.approx(base.total_cost, rel=1e-9)
    np.testing.assert_allclose(lp.grid_import_kw, base.grid_import_kw, atol=1e-6)


# --------------------------------------------------------------------------
# Adding assets never increases the optimal cost
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_adding_assets_never_increases_cost(seed: int) -> None:
    site = synthetic_site(days=4, dt_h=0.5, seed=seed)
    res = compare_scenarios(site, BATTERY)
    cost = [res[k].total_cost for k in ("no DER", "PV+wind", "PV+wind+battery", "PV+wind+battery+WHP")]
    assert cost[1] <= cost[0] + 1e-6
    assert cost[2] <= cost[1] + 1e-6
    assert cost[3] <= cost[2] + 1e-6  # adding WHP never increases the optimal cost
    # WHP contributes energy and does not raise the peak on these sites
    assert res["PV+wind+battery+WHP"].whp_energy_kwh > 0.0
    assert res["PV+wind+battery+WHP"].import_energy_kwh < res["PV+wind+battery"].import_energy_kwh


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_larger_whp_never_increases_cost(seed: int) -> None:
    costs = [
        solve_dispatch(synthetic_site(days=3, dt_h=1.0, seed=seed, whp_rated_kw=kw), BATTERY).total_cost
        for kw in (0.0, 100.0, 200.0, 400.0, 800.0)
    ]
    assert all(b <= a + 1e-6 for a, b in zip(costs, costs[1:]))


# --------------------------------------------------------------------------
# Brute force on a tiny instance
# --------------------------------------------------------------------------
def _brute_force_cost(site: SiteData, bat: BatterySpec, n_grid: int) -> tuple[float, float]:
    """Exhaustive search over the net battery power in steps 1 and 2 of a 3-step problem.

    Independent of the library code. b > 0 is discharge, b < 0 is charge [kW];
    the step-3 action is whatever returns the battery to its initial energy
    (cyclic condition). Given the battery actions, the rest of the dispatch
    is trivial: use PV up to the need, export the surplus up to the limit if
    that earns money, import any deficit.

    Returns (minimum cost, grid spacing in kW).
    """
    assert site.n_steps == 3 and bat.self_discharge_per_hour == 0.0
    dt = site.dt_h
    p_ch, p_dis = bat.max_charge_kw, bat.max_discharge_kw
    grid = np.linspace(-p_ch, p_dis, n_grid)
    b1, b2 = np.meshgrid(grid, grid, indexing="ij")
    e0 = bat.initial_soc_kwh

    def delta_e(b: np.ndarray) -> np.ndarray:  # change of stored energy for net power b
        return np.where(b >= 0, -b * dt / bat.eta_discharge, -b * dt * bat.eta_charge)

    e1 = e0 + delta_e(b1)
    e2 = e1 + delta_e(b2)
    need = e0 - e2  # energy change required in step 3 [kWh]
    b3 = np.where(need >= 0, -need / (dt * bat.eta_charge), -need * bat.eta_discharge / dt)
    ok = (
        (e1 >= bat.soc_min_kwh - 1e-12) & (e1 <= bat.soc_max_kwh + 1e-12)
        & (e2 >= bat.soc_min_kwh - 1e-12) & (e2 <= bat.soc_max_kwh + 1e-12)
        & (b3 >= -p_ch - 1e-12) & (b3 <= p_dis + 1e-12)
    )

    cost = np.zeros_like(b1)
    peak = np.zeros_like(b1)
    exp_lim = np.inf if site.export_limit_kw is None else site.export_limit_kw
    for t, b in enumerate((b1, b2, b3)):
        net = site.load_kw[t] - b - site.pv_avail_kw[t]  # >0 deficit, <0 surplus
        imp = np.maximum(net, 0.0)
        exp = np.minimum(np.maximum(-net, 0.0), exp_lim) if site.export_price[t] > 0 else 0.0
        cost += dt * (site.import_price[t] * imp - site.export_price[t] * exp)
        cost += dt * bat.throughput_cost * np.abs(b)
        peak = np.maximum(peak, imp)
    cost += site.demand_charge * peak
    cost[~ok] = np.inf
    return float(cost.min()), float(grid[1] - grid[0])


@pytest.mark.parametrize(
    "demand_charge, export_limit",
    [(0.0, None), (2.0, None), (2.0, 10.0), (0.5, 0.0)],
)
def test_brute_force_agrees_with_lp(demand_charge: float, export_limit: float | None) -> None:
    site = SiteData(
        dt_h=1.0,
        load_kw=np.array([40.0, 120.0, 60.0]),
        pv_avail_kw=np.array([90.0, 10.0, 0.0]),
        import_price=np.array([0.10, 0.30, 0.20]),
        export_price=0.03,
        demand_charge=demand_charge,
        export_limit_kw=export_limit,
    )
    bat = BatterySpec(energy_kwh=60.0, power_kw=40.0, eta_charge=0.9, eta_discharge=0.9,
                      soc_min=0.1, soc_max=1.0, initial_soc=0.5, terminal="cyclic",
                      throughput_cost=0.005)
    lp = solve_dispatch(site, bat)
    bf_cost, h = _brute_force_cost(site, bat, n_grid=801)
    assert h == pytest.approx(0.1)

    # every brute-force point is LP-feasible, so it cannot beat the LP ...
    assert bf_cost >= lp.total_cost - 1e-7
    # ... and the best grid point is within the grid resolution of the optimum:
    # moving each of the two free actions by at most h changes the cost by at
    # most h * (price * dt + throughput + demand charge), and the induced
    # change of the third action is amplified by at most 1 / (eta_ch * eta_dis).
    sens = float(np.max(site.import_price)) * site.dt_h + bat.throughput_cost + demand_charge
    bound = 2.0 * h * sens * (1.0 + 1.0 / (bat.eta_charge * bat.eta_discharge))
    assert bf_cost - lp.total_cost <= bound
