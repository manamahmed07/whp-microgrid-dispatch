"""Synthetic profiles, WHP helpers, input validation, result indicators and CLI."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest

from whpdispatch import (
    BatterySpec,
    SiteData,
    carnot_efficiency,
    compare_scenarios,
    format_scenario_table,
    fraction_of_carnot_efficiency,
    rule_based_dispatch,
    solve_dispatch,
    synthetic_site,
    tou_import_price,
    whp_available_power,
    wind_power_curve,
    wind_speed_series,
)
from whpdispatch.cli import main
from whpdispatch.lp import build_lp


# ---- synthetic profiles -----------------------------------------------------
def test_synthetic_site_is_reproducible_and_seed_dependent() -> None:
    a = synthetic_site(days=3, dt_h=0.5, seed=11)
    b = synthetic_site(days=3, dt_h=0.5, seed=11)
    c = synthetic_site(days=3, dt_h=0.5, seed=12)
    for name in ("load_kw", "pv_avail_kw", "wind_avail_kw", "whp_avail_kw"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert not np.array_equal(getattr(a, name), getattr(c, name))
    assert a.n_steps == 3 * 48


def test_profiles_are_independent_streams() -> None:
    """Changing the PV size must not change the load, wind or heat series."""
    a = synthetic_site(days=2, seed=3, pv_kwp=1000.0)
    b = synthetic_site(days=2, seed=3, pv_kwp=2000.0)
    np.testing.assert_array_equal(a.load_kw, b.load_kw)
    np.testing.assert_array_equal(a.wind_avail_kw, b.wind_avail_kw)
    np.testing.assert_array_equal(a.whp_avail_kw, b.whp_avail_kw)
    np.testing.assert_allclose(b.pv_avail_kw, 2.0 * a.pv_avail_kw)


def test_synthetic_profiles_respect_physical_bounds() -> None:
    s = synthetic_site(days=14, dt_h=0.5, seed=2, pv_kwp=1500.0, wind_rated_kw=1000.0,
                       whp_rated_kw=400.0, heat_peak_kw_th=5000.0, whp_efficiency=0.10)
    assert s.load_kw.min() > 0
    assert 0 <= s.pv_avail_kw.min() and s.pv_avail_kw.max() <= 1500.0
    assert 0 <= s.wind_avail_kw.min() and s.wind_avail_kw.max() <= 1000.0
    assert 0 <= s.whp_avail_kw.min() and s.whp_avail_kw.max() <= 400.0
    hod = (s.hours + 0.25) % 24
    assert np.all(s.pv_avail_kw[(hod < 6) | (hod > 18)] == 0.0)  # no PV at night
    # weekday day-shift load and heat exceed the weekend level (start day is a Monday)
    day = np.floor(s.hours / 24).astype(int) % 7
    shift = (hod >= 8) & (hod < 14)
    assert s.load_kw[(day < 5) & shift].mean() > 2.0 * s.load_kw[(day >= 5) & shift].mean()
    assert s.whp_avail_kw[(day < 5) & shift].mean() > 2.0 * s.whp_avail_kw[(day >= 5) & shift].mean()


def test_wind_power_curve_points() -> None:
    v = np.array([0.0, 2.99, 3.0, 12.0, 20.0, 24.99, 25.0, 30.0])
    p = wind_power_curve(v, rated_kw=1000.0, cut_in=3.0, rated_speed=12.0, cut_out=25.0)
    np.testing.assert_allclose(p, [0, 0, 0, 1000, 1000, 1000, 0, 0], atol=1e-9)
    # cubic ramp: (7.5^3 - 3^3) / (12^3 - 3^3)
    mid = wind_power_curve(7.5, 1000.0)
    assert float(mid) == pytest.approx(1000.0 * (7.5**3 - 27.0) / (1728.0 - 27.0))
    assert np.all(np.diff(wind_power_curve(np.linspace(3, 12, 50), 1000.0)) > 0)


def test_wind_speed_series_has_requested_mean() -> None:
    rng = np.random.default_rng(0)
    v = wind_speed_series(days=2000, dt_h=1.0, rng=rng, mean_speed=7.0)
    assert v.min() >= 0
    assert v.mean() == pytest.approx(7.0, rel=0.03)
    # Weibull k = 2 (Rayleigh): std / mean = sqrt(4 / pi - 1)
    assert v.std() / v.mean() == pytest.approx(math.sqrt(4.0 / math.pi - 1.0), rel=0.05)


def test_tou_price_bands() -> None:
    p = tou_import_price(days=7, dt_h=1.0, off_peak=0.07, shoulder=0.11, on_peak=0.19)
    assert p[3] == 0.07 and p[10] == 0.11 and p[17] == 0.19 and p[21] == 0.11 and p[23] == 0.07
    assert np.all(p[5 * 24 :] == 0.07)  # weekend


# ---- WHP helpers --------------------------------------------------------------
def test_carnot_and_fraction_of_carnot() -> None:
    assert carnot_efficiency(150.0, 30.0) == pytest.approx(1.0 - 303.15 / 423.15)
    assert fraction_of_carnot_efficiency(150.0, 30.0, 0.5) == pytest.approx(0.5 * (1.0 - 303.15 / 423.15))
    with pytest.raises(ValueError):
        carnot_efficiency(20.0, 30.0)


def test_whp_available_power() -> None:
    q = np.array([0.0, 1000.0, 3000.0, 6000.0])
    np.testing.assert_allclose(whp_available_power(q, 0.1, 400.0), [0.0, 100.0, 300.0, 400.0])
    with pytest.raises(ValueError):
        whp_available_power(np.array([-1.0]), 0.1, 400.0)


# ---- input validation -----------------------------------------------------------
def test_site_data_broadcasts_scalars_and_validates() -> None:
    s = SiteData(dt_h=1.0, load_kw=[1.0, 2.0, 3.0], import_price=0.1)
    assert s.n_steps == 3
    np.testing.assert_array_equal(s.import_price, [0.1, 0.1, 0.1])
    np.testing.assert_array_equal(s.pv_avail_kw, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        SiteData(dt_h=1.0, load_kw=[1.0, 2.0], pv_avail_kw=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        SiteData(dt_h=1.0, load_kw=[-1.0, 2.0])
    with pytest.raises(ValueError):
        SiteData(dt_h=0.0, load_kw=[1.0])
    with pytest.raises(ValueError):  # export above import price: money machine
        SiteData(dt_h=1.0, load_kw=[1.0], import_price=0.1, export_price=0.2)


def test_battery_spec_validation() -> None:
    with pytest.raises(ValueError):
        BatterySpec(energy_kwh=10.0, power_kw=5.0, eta_charge=1.2)
    with pytest.raises(ValueError):
        BatterySpec(energy_kwh=10.0, power_kw=5.0, soc_min=0.6, initial_soc=0.5)
    with pytest.raises(ValueError):
        BatterySpec(energy_kwh=10.0, power_kw=5.0, terminal="fixed")
    with pytest.raises(ValueError):
        BatterySpec(energy_kwh=10.0, power_kw=5.0, initial_soc=None, terminal="free")
    with pytest.raises(ValueError):
        rule_based_dispatch(SiteData(dt_h=1.0, load_kw=[1.0]),
                            BatterySpec(energy_kwh=10.0, power_kw=5.0, initial_soc=None))


def test_lp_dimensions_and_sparsity() -> None:
    site = synthetic_site(days=2, dt_h=1.0, seed=1)
    T = site.n_steps
    lp = build_lp(site, BatterySpec(energy_kwh=100.0, power_kw=50.0))
    assert lp.c.shape == (8 * T + 2,)
    assert lp.A_eq.shape == (2 * T + 1, 8 * T + 2)
    assert lp.A_ub.shape == (T, 8 * T + 2)
    # 7 entries per balance row, 4 per SoC row, 2 in the cyclic row
    assert lp.A_eq.nnz == 7 * T + 4 * T + 2
    assert lp.A_ub.nnz == 2 * T


# ---- result indicators -----------------------------------------------------------
def test_result_indicators_on_hand_case() -> None:
    """Two 1-h steps, no battery: every indicator can be written down directly."""
    site = SiteData(
        dt_h=1.0,
        load_kw=[100.0, 100.0],
        pv_avail_kw=[150.0, 20.0],
        import_price=[0.2, 0.3],
        export_price=0.05,
        export_limit_kw=30.0,
        demand_charge=4.0,
        emission_factor=[0.5, 0.4],
        carbon_price=0.1,
    )
    r = solve_dispatch(site, None)
    np.testing.assert_allclose(r.grid_import_kw, [0.0, 80.0], atol=1e-8)
    np.testing.assert_allclose(r.grid_export_kw, [30.0, 0.0], atol=1e-8)
    assert r.curtailment_kwh == pytest.approx(20.0)
    assert r.energy_cost == pytest.approx(24.0)
    assert r.export_revenue == pytest.approx(1.5)
    assert r.peak_import_kw == pytest.approx(80.0)
    assert r.demand_cost == pytest.approx(320.0)
    assert r.emissions_kg == pytest.approx(32.0)
    assert r.carbon_cost == pytest.approx(3.2)
    assert r.total_cost == pytest.approx(24.0 - 1.5 + 320.0 + 3.2)
    assert r.self_sufficiency == pytest.approx(1.0 - 80.0 / 200.0)
    assert r.battery_cycles == 0.0
    assert solve_dispatch(SiteData(dt_h=1.0, load_kw=[1.0]), None).emissions_kg is None


def test_battery_cycles_definition() -> None:
    """Arbitrage case: 54 kWh drawn from a 100 kWh battery = 0.54 equivalent full cycles."""
    prices = np.array([0.05, 0.30])
    site = SiteData(dt_h=1.0, load_kw=np.zeros(2), import_price=prices, export_price=prices)
    bat = BatterySpec(energy_kwh=100.0, power_kw=60.0, eta_charge=0.9, eta_discharge=0.95,
                      soc_min=0.0, initial_soc=0.0, throughput_cost=0.0)
    assert solve_dispatch(site, bat).battery_cycles == pytest.approx(0.54, abs=1e-8)


# ---- table and CLI ------------------------------------------------------------------
def test_scenario_table_contains_all_scenarios() -> None:
    site = synthetic_site(days=2, dt_h=1.0, seed=1)
    table = format_scenario_table(compare_scenarios(site, BatterySpec(energy_kwh=500.0, power_kw=250.0)))
    lines = table.splitlines()
    assert len(lines) == 6
    for name in ("no DER", "PV+wind", "PV+wind+battery", "PV+wind+battery+WHP"):
        assert any(line.startswith(name + " ") for line in lines)
    assert "-0.0" not in table


def test_cli_prints_scenario_table_and_writes_csv(tmp_path, capsys) -> None:
    out_csv = tmp_path / "dispatch.csv"
    code = main(["--days", "2", "--dt", "1", "--seed", "1", "--baseline", "--dispatch-csv", str(out_csv)])
    assert code == 0
    out = capsys.readouterr().out
    assert "PV+wind+battery+WHP" in out and "rule-based" in out and "LP saving" in out
    with open(out_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][:3] == ["hour", "load_kw", "grid_import_kw"]
    assert len(rows) == 1 + 48
