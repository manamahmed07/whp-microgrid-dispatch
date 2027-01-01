"""Physical consistency of optimal and rule-based dispatch on synthetic weeks."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from whpdispatch import (
    BatterySpec,
    InfeasibleDispatchError,
    SiteData,
    rule_based_dispatch,
    solve_dispatch,
    synthetic_site,
)

BATTERY = BatterySpec(
    energy_kwh=2000.0,
    power_kw=1000.0,
    eta_charge=0.94,
    eta_discharge=0.96,
    self_discharge_per_hour=0.0005,
    soc_min=0.1,
    soc_max=0.95,
    initial_soc=0.5,
    throughput_cost=0.01,
)


def _check_physics(res, site: SiteData, bat: BatterySpec, tol: float = 1e-6) -> None:
    assert np.max(np.abs(res.power_balance_residual())) < tol
    assert np.max(np.abs(res.soc_residual())) < tol
    assert res.soc_kwh.min() >= bat.soc_min_kwh - tol
    assert res.soc_kwh.max() <= bat.soc_max_kwh + tol
    for arr in (res.grid_import_kw, res.grid_export_kw, res.pv_kw, res.wind_kw, res.whp_kw,
                res.charge_kw, res.discharge_kw):
        assert arr.min() >= -tol
    assert np.all(res.pv_kw <= site.pv_avail_kw + tol)
    assert np.all(res.wind_kw <= site.wind_avail_kw + tol)
    assert np.all(res.whp_kw <= site.whp_upper_kw + tol)
    assert np.all(res.whp_kw >= site.whp_lower_kw - tol)
    assert res.charge_kw.max() <= bat.max_charge_kw + tol
    assert res.discharge_kw.max() <= bat.max_discharge_kw + tol
    if site.export_limit_kw is not None:
        assert res.grid_export_kw.max() <= site.export_limit_kw + tol
    if site.import_limit_kw is not None:
        assert res.grid_import_kw.max() <= site.import_limit_kw + tol


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_lp_solution_is_physically_consistent(seed: int) -> None:
    site = synthetic_site(days=7, dt_h=0.5, seed=seed)
    res = solve_dispatch(site, BATTERY)
    _check_physics(res, site, BATTERY)
    # cyclic terminal condition
    assert res.soc_kwh[-1] == pytest.approx(res.soc_initial_kwh, abs=1e-6)
    assert res.soc_initial_kwh == pytest.approx(1000.0)
    # reported cost (recomputed from the arrays) equals the solver objective
    assert res.total_cost == pytest.approx(res.objective, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_simultaneous_charge_and_discharge(seed: int) -> None:
    site = synthetic_site(days=7, dt_h=0.5, seed=seed)
    res = solve_dispatch(site, BATTERY)
    assert res.charge_kw.max() > 1.0 and res.discharge_kw.max() > 1.0  # battery is used
    assert np.max(np.minimum(res.charge_kw, res.discharge_kw)) < 1e-6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_simultaneous_import_and_export(seed: int) -> None:
    site = synthetic_site(days=7, dt_h=0.5, seed=seed)
    res = solve_dispatch(site, BATTERY)
    assert np.max(np.minimum(res.grid_import_kw, res.grid_export_kw)) < 1e-6


def test_free_initial_soc_cyclic() -> None:
    site = synthetic_site(days=3, dt_h=1.0, seed=4)
    bat = dataclasses.replace(BATTERY, initial_soc=None)
    res = solve_dispatch(site, bat)
    _check_physics(res, site, bat)
    assert res.soc_kwh[-1] == pytest.approx(res.soc_initial_kwh, abs=1e-6)
    # a free initial SoC can only help
    fixed = solve_dispatch(site, BATTERY)
    assert res.total_cost <= fixed.total_cost + 1e-6


def test_fixed_terminal_soc_is_met() -> None:
    site = synthetic_site(days=2, dt_h=1.0, seed=5)
    bat = dataclasses.replace(BATTERY, terminal="fixed", terminal_soc=0.8)
    res = solve_dispatch(site, bat)
    _check_physics(res, site, bat)
    assert res.soc_kwh[-1] == pytest.approx(0.8 * 2000.0, abs=1e-6)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rule_based_solution_is_physically_consistent(seed: int) -> None:
    site = synthetic_site(days=7, dt_h=0.5, seed=seed)
    res = rule_based_dispatch(site, BATTERY)
    _check_physics(res, site, BATTERY, tol=1e-9)
    assert np.max(np.minimum(res.charge_kw, res.discharge_kw)) == 0.0


def test_whp_minimum_stable_output_bounds() -> None:
    """With whp_min_kw the unit is off below the minimum and at/above it otherwise."""
    site = synthetic_site(days=7, dt_h=0.5, seed=1, whp_min_fraction=0.5, export_limit_kw=None)
    assert site.whp_min_kw == pytest.approx(200.0)
    off = np.asarray(site.whp_avail_kw) < 200.0
    assert off.any() and (~off).any()
    for res in (solve_dispatch(site, BATTERY), rule_based_dispatch(site, BATTERY)):
        _check_physics(res, site, BATTERY)
        np.testing.assert_allclose(res.whp_kw[off], 0.0, atol=1e-9)
        assert res.whp_kw[~off].min() >= 200.0 - 1e-7


def test_import_limit_binding_and_infeasible() -> None:
    load = np.array([100.0, 500.0, 100.0, 100.0])
    bat = BatterySpec(energy_kwh=400.0, power_kw=300.0, soc_min=0.0, initial_soc=0.5, throughput_cost=0.0)
    site = SiteData(dt_h=1.0, load_kw=load, import_price=0.1, import_limit_kw=250.0)
    res = solve_dispatch(site, bat)
    assert res.grid_import_kw.max() <= 250.0 + 1e-7
    assert res.discharge_kw[1] >= 250.0 - 1e-7
    with pytest.raises(InfeasibleDispatchError):
        solve_dispatch(site, None)  # no battery: 500 kW load cannot be met with 250 kW import
    with pytest.raises(InfeasibleDispatchError):
        rule_based_dispatch(site, None)


def test_must_run_whp_surplus_is_infeasible_without_sink() -> None:
    """Must-run WHP above the load with no export and no battery has nowhere to go."""
    site = SiteData(dt_h=1.0, load_kw=np.array([50.0, 50.0]), whp_avail_kw=np.array([200.0, 200.0]),
                    whp_min_kw=100.0, export_limit_kw=0.0)
    with pytest.raises(InfeasibleDispatchError):
        solve_dispatch(site, None)
    with pytest.raises(InfeasibleDispatchError):
        rule_based_dispatch(site, None)
