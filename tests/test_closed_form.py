"""Validation of the LP against cases that can be solved by hand."""

from __future__ import annotations

import numpy as np
import pytest

from whpdispatch import BatterySpec, SiteData, solve_dispatch


# --------------------------------------------------------------------------
# 1. No battery, no export, no demand charge
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_battery_import_equals_positive_residual_load(seed: int) -> None:
    """import_t = max(load_t - PV_t - wind_t - WHP_t, 0) when nothing can be shifted."""
    rng = np.random.default_rng(seed)
    T = 48
    load = rng.uniform(200.0, 1000.0, T)
    pv = rng.uniform(0.0, 600.0, T)
    wind = rng.uniform(0.0, 500.0, T)
    whp = rng.uniform(0.0, 300.0, T)
    site = SiteData(
        dt_h=0.5,
        load_kw=load,
        pv_avail_kw=pv,
        wind_avail_kw=wind,
        whp_avail_kw=whp,
        import_price=rng.uniform(0.05, 0.30, T),
        export_price=0.0,
        export_limit_kw=0.0,
        demand_charge=0.0,
    )
    res = solve_dispatch(site, None)

    expected = np.maximum(load - pv - wind - whp, 0.0)
    assert (expected > 0).any() and (expected == 0).any()  # both regimes present
    np.testing.assert_allclose(res.grid_import_kw, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(res.grid_export_kw, 0.0, atol=1e-9)
    # generation used equals min(load, available generation)
    used = res.pv_kw + res.wind_kw + res.whp_kw
    np.testing.assert_allclose(used, np.minimum(load, pv + wind + whp), atol=1e-7)
    expected_cost = float(np.sum(site.import_price * expected) * site.dt_h)
    assert res.total_cost == pytest.approx(expected_cost, abs=1e-6)
    assert res.objective == pytest.approx(expected_cost, abs=1e-6)


# --------------------------------------------------------------------------
# 2. Two-period battery arbitrage
# --------------------------------------------------------------------------
def _arbitrage_site(p_low: float, p_high: float, dt: float) -> SiteData:
    prices = np.array([p_low, p_high])
    return SiteData(dt_h=dt, load_kw=np.zeros(2), import_price=prices, export_price=prices)


def _energy_moved(bat: BatterySpec, dt: float) -> float:
    """Stored energy that can be cycled in one charge step and one discharge step [kWh]."""
    return min(
        bat.usable_energy_kwh,
        bat.max_charge_kw * dt * bat.eta_charge,
        bat.max_discharge_kw * dt / bat.eta_discharge,
    )


@pytest.mark.parametrize(
    "energy_kwh, power_kw, dt, limited_by",
    [
        (100.0, 60.0, 1.0, "charge power"),  # E = 60 * 1 * 0.9 = 54 kWh
        (40.0, 60.0, 1.0, "energy"),  # E = 40 kWh
        (100.0, 60.0, 0.5, "charge power"),  # E = 27 kWh
    ],
)
def test_two_period_arbitrage_profit(energy_kwh: float, power_kw: float, dt: float, limited_by: str) -> None:
    """profit = E_moved * (p_high * eta_dis - p_low / eta_ch)."""
    p_low, p_high = 0.05, 0.30
    bat = BatterySpec(
        energy_kwh=energy_kwh,
        power_kw=power_kw,
        eta_charge=0.90,
        eta_discharge=0.95,
        soc_min=0.0,
        soc_max=1.0,
        initial_soc=0.0,
        terminal="cyclic",
        throughput_cost=0.0,
    )
    res = solve_dispatch(_arbitrage_site(p_low, p_high, dt), bat)

    e_moved = _energy_moved(bat, dt)
    if limited_by == "energy":
        assert e_moved == pytest.approx(energy_kwh)
    else:
        assert e_moved == pytest.approx(power_kw * dt * 0.90)
    margin = p_high * bat.eta_discharge - p_low / bat.eta_charge
    assert margin > 0
    assert -res.total_cost == pytest.approx(e_moved * margin, abs=1e-7)
    assert res.soc_kwh[0] == pytest.approx(e_moved, abs=1e-7)
    assert res.soc_kwh[1] == pytest.approx(0.0, abs=1e-7)
    assert res.grid_import_kw[0] == pytest.approx(e_moved / bat.eta_charge / dt, abs=1e-7)
    assert res.grid_export_kw[1] == pytest.approx(e_moved * bat.eta_discharge / dt, abs=1e-7)


def test_two_period_arbitrage_with_throughput_cost() -> None:
    """Throughput cost k reduces the margin by k * (1/eta_ch + eta_dis) per stored kWh."""
    p_low, p_high, k, dt = 0.05, 0.30, 0.02, 1.0
    bat = BatterySpec(
        energy_kwh=100.0, power_kw=60.0, eta_charge=0.90, eta_discharge=0.95,
        soc_min=0.0, initial_soc=0.0, terminal="cyclic", throughput_cost=k,
    )
    res = solve_dispatch(_arbitrage_site(p_low, p_high, dt), bat)
    e_moved = _energy_moved(bat, dt)
    margin = p_high * 0.95 - p_low / 0.90 - k * (1.0 / 0.90 + 0.95)
    assert margin > 0
    assert -res.total_cost == pytest.approx(e_moved * margin, abs=1e-7)


@pytest.mark.parametrize("throughput_cost", [0.0, 0.01])
def test_battery_idle_when_arbitrage_margin_negative(throughput_cost: float) -> None:
    """p_high * eta_dis < p_low / eta_ch  =>  the battery does nothing, cost is zero."""
    p_low, p_high = 0.10, 0.11
    bat = BatterySpec(
        energy_kwh=100.0, power_kw=60.0, eta_charge=0.90, eta_discharge=0.90,
        soc_min=0.0, initial_soc=0.0, terminal="cyclic", throughput_cost=throughput_cost,
    )
    assert p_high * bat.eta_discharge - p_low / bat.eta_charge < 0
    res = solve_dispatch(_arbitrage_site(p_low, p_high, 1.0), bat)
    np.testing.assert_allclose(res.charge_kw, 0.0, atol=1e-9)
    np.testing.assert_allclose(res.discharge_kw, 0.0, atol=1e-9)
    np.testing.assert_allclose(res.grid_import_kw, 0.0, atol=1e-9)
    assert res.total_cost == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------
# 3. Demand-charge peak shaving, flat price, single load spike
# --------------------------------------------------------------------------
BASE_KW, SPIKE_KW = 100.0, 300.0


def _spike_site(width_steps: int, dt: float = 1.0, n: int = 24) -> SiteData:
    load = np.full(n, BASE_KW)
    load[12 : 12 + width_steps] = SPIKE_KW
    return SiteData(dt_h=dt, load_kw=load, import_price=0.10, demand_charge=10.0, export_limit_kw=0.0)


def test_peak_shaving_power_limited() -> None:
    """Large energy, small power: peak = spike - P_dis."""
    bat = BatterySpec(energy_kwh=400.0, power_kw=50.0, eta_charge=0.95, eta_discharge=0.95,
                      soc_min=0.0, initial_soc=0.5, throughput_cost=0.001)
    res = solve_dispatch(_spike_site(1), bat)
    assert res.peak_import_kw == pytest.approx(SPIKE_KW - 50.0, abs=1e-6)


@pytest.mark.parametrize("width_steps, dt", [(1, 1.0), (2, 1.0), (3, 0.5)])
def test_peak_shaving_energy_limited(width_steps: int, dt: float) -> None:
    """Small energy, large power: peak = spike - E_usable * eta_dis / (spike duration)."""
    bat = BatterySpec(energy_kwh=50.0, power_kw=100.0, eta_charge=0.90, eta_discharge=0.90,
                      soc_min=0.2, soc_max=1.0, initial_soc=0.5, throughput_cost=0.001)
    assert bat.usable_energy_kwh == pytest.approx(40.0)
    res = solve_dispatch(_spike_site(width_steps, dt), bat)
    expected = SPIKE_KW - 40.0 * 0.90 / (width_steps * dt)
    assert expected > BASE_KW + 50.0  # recharging at base load never sets the peak
    assert res.peak_import_kw == pytest.approx(expected, abs=1e-6)
    # the shaving is spread evenly over the spike
    np.testing.assert_allclose(res.grid_import_kw[12 : 12 + width_steps], expected, atol=1e-6)


def test_peak_shaving_unconstrained_lossless_battery_flattens_to_mean() -> None:
    """Lossless battery with ample power and energy: peak = mean load."""
    bat = BatterySpec(energy_kwh=5000.0, power_kw=1000.0, eta_charge=1.0, eta_discharge=1.0,
                      soc_min=0.0, initial_soc=0.5, throughput_cost=1e-4)
    site = _spike_site(1)
    res = solve_dispatch(site, bat)
    mean_load = float(np.mean(site.load_kw))  # (23 * 100 + 300) / 24 = 108.333 kW
    assert mean_load == pytest.approx(108.0 + 1.0 / 3.0)
    assert res.peak_import_kw == pytest.approx(mean_load, abs=1e-6)
    np.testing.assert_allclose(res.grid_import_kw, mean_load, atol=1e-6)


def test_no_peak_shaving_without_demand_charge() -> None:
    """Flat price, no demand charge, lossy battery: using the battery only adds cost."""
    site = _spike_site(1)
    site.demand_charge = 0.0
    bat = BatterySpec(energy_kwh=400.0, power_kw=50.0, soc_min=0.0, initial_soc=0.5)
    res = solve_dispatch(site, bat)
    np.testing.assert_allclose(res.charge_kw + res.discharge_kw, 0.0, atol=1e-9)
    assert res.peak_import_kw == pytest.approx(SPIKE_KW, abs=1e-7)


# --------------------------------------------------------------------------
# 4. Self-discharge
# --------------------------------------------------------------------------
def test_self_discharge_make_up_charge() -> None:
    """One step, E_T = E_0: the import must replace exactly the self-discharge loss.

    E_1 = rho * E_0 + eta_ch * c * dt = E_0  =>  c = (1 - rho) * E_0 / (eta_ch * dt).
    """
    sigma, dt, eta_c = 0.02, 2.0, 0.9
    bat = BatterySpec(energy_kwh=100.0, power_kw=50.0, eta_charge=eta_c, eta_discharge=0.9,
                      self_discharge_per_hour=sigma, soc_min=0.0, initial_soc=0.6,
                      terminal="cyclic", throughput_cost=0.0)
    site = SiteData(dt_h=dt, load_kw=np.zeros(1), import_price=0.1)
    res = solve_dispatch(site, bat)
    rho = (1.0 - sigma) ** dt
    expected = (1.0 - rho) * 60.0 / (eta_c * dt)
    assert res.grid_import_kw[0] == pytest.approx(expected, abs=1e-8)
    assert res.charge_kw[0] == pytest.approx(expected, abs=1e-8)
    assert res.soc_kwh[0] == pytest.approx(60.0, abs=1e-8)
