"""Tests on public measured data stored under data/ (offline; see data/SOURCES.md).

Load shape and prices: NYISO zone CAPITL. Weather: ERA5 via Open-Meteo for the
grid cell at Albany, NY. Site scaling, equipment sizes, WHP heat and tariff
adders are assumptions (see ``site_from_real_week``).

The expected numbers are regression values for the committed files. If the
data are re-downloaded and the publisher has revised them, these values may
need updating.
"""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from whpdispatch import BatterySpec, compare_scenarios, compare_with_baseline, rule_based_dispatch
from whpdispatch.realdata import (
    load_real_week,
    pv_power_from_irradiance,
    read_nyiso_load_hourly,
    read_open_meteo_hourly,
    site_from_real_week,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ZONE = "CAPITL"
WEEKS = {"summer": dt.date(2025, 7, 14), "winter": dt.date(2025, 1, 13)}
BATTERY = BatterySpec(energy_kwh=2000.0, power_kw=1000.0)
SITE_PEAK_KW = 2000.0

pytestmark = pytest.mark.skipif(
    not (DATA_DIR / "nyiso_pal").is_dir(),
    reason="data/ not present; run scripts/fetch_data.py",
)


@pytest.fixture(scope="module")
def weeks():
    return {name: load_real_week(DATA_DIR, start, ZONE) for name, start in WEEKS.items()}


@pytest.fixture(scope="module")
def scale(weeks) -> float:
    return SITE_PEAK_KW / max(float(w.zone_load_mw.max()) for w in weeks.values())


@pytest.fixture(scope="module")
def scenarios(weeks, scale):
    out = {}
    for name, w in weeks.items():
        site = site_from_real_week(w, load_scale_kw_per_mw=scale)
        out[name] = (site, compare_scenarios(site, BATTERY))
    return out


# ---- data integrity, units and time alignment --------------------------------
def test_weeks_are_complete_and_hourly(weeks) -> None:
    for name, w in weeks.items():
        assert len(w.hours_local) == 168
        assert w.hours_local[0] == dt.datetime.combine(WEEKS[name], dt.time())
        assert w.hours_local[0].weekday() == 0  # Monday
        steps = {b - a for a, b in zip(w.hours_local, w.hours_local[1:])}
        assert steps == {dt.timedelta(hours=1)}
        for arr in (w.zone_load_mw, w.lbmp_usd_per_mwh, w.ghi_w_m2, w.wind_speed_100m_ms, w.temp_air_c):
            assert arr.shape == (168,) and np.all(np.isfinite(arr))


def test_time_zone_offsets_from_nyiso_labels(weeks) -> None:
    assert weeks["summer"].utc_offset_h == -4  # EDT
    assert weeks["winter"].utc_offset_h == -5  # EST


def test_hourly_load_is_mean_of_five_minute_readings() -> None:
    """First hour of the summer week has 12 regular readings: hourly value = their mean."""
    path = DATA_DIR / "nyiso_pal" / "20250714pal_CAPITL.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["Time Stamp"].startswith("07/14/2025 00:")]
    assert [r["Time Stamp"][-5:] for r in rows] == [f"{m:02d}:00" for m in range(0, 60, 5)]
    assert {r["Time Zone"] for r in rows} == {"EDT"} and {r["Name"] for r in rows} == {ZONE}
    expected = sum(float(r["Load"]) for r in rows) / 12.0
    _, load, offset = read_nyiso_load_hourly(DATA_DIR / "nyiso_pal", ZONE, dt.date(2025, 7, 14), days=1)
    assert offset == -4
    assert load[0] == pytest.approx(expected, rel=1e-12)
    assert load[0] == pytest.approx(1621.2054083333335, rel=1e-10)


def test_measured_ranges_are_physically_plausible(weeks) -> None:
    s, w = weeks["summer"], weeks["winter"]
    # zonal load of the NYISO Capital zone is of the order of 1-2.5 GW
    for wk in (s, w):
        assert 800.0 < wk.zone_load_mw.min() and wk.zone_load_mw.max() < 3000.0
        assert 0.0 < wk.lbmp_usd_per_mwh.min() and wk.lbmp_usd_per_mwh.max() < 1000.0
        assert 0.0 <= wk.ghi_w_m2.min() and wk.ghi_w_m2.max() < 1100.0
        assert 0.0 <= wk.wind_speed_100m_ms.min() and wk.wind_speed_100m_ms.max() < 30.0
    assert s.temp_air_c.mean() > 20.0 > 5.0 > w.temp_air_c.mean()  # July vs January, deg C
    assert s.ghi_w_m2.sum() > 3.0 * w.ghi_w_m2.sum()
    # regression values for the committed files
    assert s.zone_load_mw.sum() == pytest.approx(275017.00846, rel=1e-9)
    assert w.zone_load_mw.sum() == pytest.approx(251084.75738, rel=1e-9)
    assert s.lbmp_usd_per_mwh.sum() == pytest.approx(14310.66, rel=1e-9)
    assert w.lbmp_usd_per_mwh.sum() == pytest.approx(22083.69, rel=1e-9)
    assert s.ghi_w_m2.sum() == pytest.approx(42482.0) and w.ghi_w_m2.sum() == pytest.approx(11998.0)


def test_solar_data_is_aligned_with_local_time(weeks) -> None:
    """UTC -> local conversion check against sunrise, sunset and solar noon at Albany, NY.

    Mid-July: sunrise about 05:30, sunset about 20:30 EDT, solar noon about 13:00 EDT.
    Mid-January: sunrise about 07:20, sunset about 16:50 EST, solar noon about 12:05 EST.
    An error of one hour in the time handling would shift these indices.
    """
    expected = {"summer": (5, 20, (12, 13, 14)), "winter": (7, 16, (9, 10, 11, 12))}
    for name, (first, last, noon_hours) in expected.items():
        g = weeks[name].ghi_w_m2.reshape(7, 24)
        for day in g:
            lit = np.nonzero(day > 0)[0]
            assert lit[0] == first and lit[-1] == last
            assert int(day.argmax()) in noon_hours
        assert g[:, [22, 23, 0, 1, 2, 3]].max() == 0.0


def test_weather_files_are_utc_with_expected_units() -> None:
    weather = read_open_meteo_hourly(DATA_DIR / "open_meteo")
    assert len(weather) == 2 * 8 * 24
    assert dt.datetime(2025, 7, 14, 0) in weather and dt.datetime(2025, 1, 20, 23) in weather


# ---- conversion model -------------------------------------------------------------
def test_pv_model_reference_points() -> None:
    # 1000 W/m2 and 25 deg C cell temperature -> kWp * PR
    t_air = 25.0 - (45.0 - 20.0) / 800.0 * 1000.0
    assert float(pv_power_from_irradiance(1000.0, 100.0, t_air)) == pytest.approx(85.0)
    # without temperature input the model is linear in irradiance
    np.testing.assert_allclose(pv_power_from_irradiance([0.0, 500.0], 100.0), [0.0, 42.5])
    # NOCT conditions: 800 W/m2, 20 deg C air -> cell at 45 deg C -> factor 1 - 0.004 * 20
    assert float(pv_power_from_irradiance(800.0, 100.0, 20.0)) == pytest.approx(100.0 * 0.85 * 0.8 * 0.92)
    with pytest.raises(ValueError):
        pv_power_from_irradiance([-1.0], 100.0)


def test_site_built_from_real_week(weeks, scale, scenarios) -> None:
    assert scale == pytest.approx(0.8820455677529963, rel=1e-12)  # kW of site load per MW of zone load
    s_site, _ = scenarios["summer"]
    w_site, _ = scenarios["winter"]
    assert s_site.load_kw.max() == pytest.approx(SITE_PEAK_KW)  # the two-week peak is in the summer week
    assert w_site.load_kw.max() < SITE_PEAK_KW
    np.testing.assert_allclose(s_site.load_kw, scale * weeks["summer"].zone_load_mw)
    # USD/MWh -> USD/kWh and the assumed 0.04 USD/kWh adder
    np.testing.assert_allclose(s_site.export_price, weeks["summer"].lbmp_usd_per_mwh / 1000.0)
    np.testing.assert_allclose(s_site.import_price - s_site.export_price, 0.04)
    assert s_site.dt_h == 1.0 and s_site.demand_charge == pytest.approx(3.5)
    assert s_site.pv_avail_kw.max() <= 2500.0 and s_site.wind_avail_kw.max() <= 1000.0
    np.testing.assert_allclose(s_site.whp_avail_kw, 400.0)
    assert s_site.pv_avail_kw.sum() > 2.5 * w_site.pv_avail_kw.sum()
    assert s_site.emission_factor is None


# ---- dispatch on the real-data cases ---------------------------------------------------
EXPECTED = {
    # scenario: (total cost USD, peak import kW)
    "summer": {
        "no DER": (39253.456, 2000.000),
        "PV+wind": (27453.253, 1877.433),
        "PV+wind+battery": (24954.132, 1432.154),
        "PV+wind+battery+WHP": (16297.695, 1032.154),
    },
    "winter": {
        "no DER": (43931.465, 1604.781),
        "PV+wind": (34891.405, 1547.814),
        "PV+wind+battery": (33042.685, 1241.821),
        "PV+wind+battery+WHP": (20700.939, 841.821),
    },
}


@pytest.mark.parametrize("name", ["summer", "winter"])
def test_real_case_scenarios(scenarios, name: str) -> None:
    site, res = scenarios[name]
    for scen, (cost, peak) in EXPECTED[name].items():
        r = res[scen]
        assert r.total_cost == pytest.approx(cost, rel=1e-6)
        assert r.peak_import_kw == pytest.approx(peak, rel=1e-6)
        assert np.max(np.abs(r.power_balance_residual())) < 1e-6
        assert np.max(np.abs(r.soc_residual())) < 1e-6
        assert np.max(np.minimum(r.charge_kw, r.discharge_kw)) < 1e-6
        assert r.total_cost == pytest.approx(r.objective, rel=1e-9)
        assert r.emissions_kg is None
    # no-DER case by hand: import = load, cost = sum(price * load) + demand charge * peak
    hand = float(np.sum(site.import_price * site.load_kw) + site.demand_charge * site.load_kw.max())
    assert res["no DER"].total_cost == pytest.approx(hand, rel=1e-9)
    costs = [res[k].total_cost for k in EXPECTED[name]]
    assert all(b <= a + 1e-6 for a, b in zip(costs, costs[1:]))
    # constant 400 kW of WHP lowers the battery-limited peak by exactly 400 kW
    assert res["PV+wind+battery"].peak_import_kw - res["PV+wind+battery+WHP"].peak_import_kw == pytest.approx(400.0, abs=1e-4)


@pytest.mark.parametrize("name", ["summer", "winter"])
def test_real_case_lp_not_above_rule_based(scenarios, name: str) -> None:
    site, _ = scenarios[name]
    base, lp = compare_with_baseline(site, BATTERY)
    assert np.max(np.abs(base.power_balance_residual())) < 1e-9
    assert lp.total_cost <= base.total_cost + 1e-6
    assert base.total_cost == pytest.approx(rule_based_dispatch(site, BATTERY).total_cost)
