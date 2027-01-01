"""Scenario comparison driven by public measured data (NYISO + ERA5).

Run from the repository root (works offline from the files in data/):

    python examples/real_case.py

Measured inputs (see data/SOURCES.md):
  * load shape  - NYISO real-time actual load, zone CAPITL, 5-minute readings
                  averaged to hourly means;
  * prices      - NYISO day-ahead zonal LBMP, zone CAPITL, hourly;
  * weather     - ERA5 reanalysis via the Open-Meteo archive API for the grid
                  cell at Albany, NY: global horizontal irradiance, 100 m wind
                  speed, 2 m temperature.

Assumed inputs (a hypothetical site, not a real plant):
  * the zonal load is scaled linearly so that its maximum over both weeks is
    2000 kW (a regional load shape stands in for the site load);
  * equipment sizes: PV 2500 kWp, wind 1000 kW, battery 2000 kWh / 1000 kW,
    WHP 400 kW;
  * WHP heat source: constant 4000 kW thermal, 10 % conversion efficiency;
  * tariff: import = LBMP + 0.04 USD/kWh, export = LBMP, demand charge
    15 USD/kW-month pro-rated to the week, export limit 250 kW.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from whpdispatch import (  # noqa: E402
    BatterySpec,
    compare_scenarios,
    compare_with_baseline,
    format_scenario_table,
)
from whpdispatch.realdata import load_real_week, site_from_real_week  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
ZONE = "CAPITL"
WEEKS = {"summer": dt.date(2025, 7, 14), "winter": dt.date(2025, 1, 13)}
SITE_PEAK_KW = 2000.0
BATTERY = BatterySpec(energy_kwh=2000.0, power_kw=1000.0)


def main() -> None:
    weeks = {name: load_real_week(DATA_DIR, start, ZONE) for name, start in WEEKS.items()}
    zone_peak_mw = max(float(w.zone_load_mw.max()) for w in weeks.values())
    scale = SITE_PEAK_KW / zone_peak_mw  # kW of site load per MW of zonal load

    print(f"Real-data case: NYISO zone {ZONE} load shape and day-ahead prices, ERA5 weather at Albany, NY")
    print(f"Load scaling: zonal peak over both weeks {zone_peak_mw:,.1f} MW -> site peak "
          f"{SITE_PEAK_KW:,.0f} kW ({scale:.4f} kW per MW)")
    print()
    print("Measured input data, hourly, local time (hour beginning):")
    print(f"  {'week':<8}{'dates':<25}{'UTC':>4}{'zone load MW':>22}{'DAM LBMP USD/MWh':>24}"
          f"{'GHI max':>9}{'wind 100m':>11}{'temp C':>14}")
    print(f"  {'':<8}{'':<25}{'':>4}{'min / mean / max':>22}{'min / mean / max':>24}"
          f"{'W/m2':>9}{'mean m/s':>11}{'min / max':>14}")
    for name, w in weeks.items():
        dates = f"{w.hours_local[0]:%Y-%m-%d} .. {w.hours_local[-1]:%Y-%m-%d}"
        load = f"{w.zone_load_mw.min():,.0f} / {w.zone_load_mw.mean():,.0f} / {w.zone_load_mw.max():,.0f}"
        lbmp = f"{w.lbmp_usd_per_mwh.min():.1f} / {w.lbmp_usd_per_mwh.mean():.1f} / {w.lbmp_usd_per_mwh.max():.1f}"
        temp = f"{w.temp_air_c.min():.1f} / {w.temp_air_c.max():.1f}"
        print(f"  {name:<8}{dates:<25}{w.utc_offset_h:>+4d}{load:>22}{lbmp:>24}"
              f"{w.ghi_w_m2.max():>9.0f}{w.wind_speed_100m_ms.mean():>11.2f}{temp:>14}")

    results = {}
    for name, w in weeks.items():
        site = site_from_real_week(w, load_scale_kw_per_mw=scale)
        hours = site.n_steps * site.dt_h
        print()
        print(f"=== {name} week, {w.hours_local[0]:%Y-%m-%d} to {w.hours_local[-1]:%Y-%m-%d} "
              f"({site.n_steps} hourly steps) ===")
        print(f"site load {site.load_kw.sum() / 1e3:.1f} MWh (peak {site.load_kw.max():,.0f} kW); "
              f"PV available {site.pv_avail_kw.sum() / 1e3:.1f} MWh "
              f"(capacity factor {100 * site.pv_avail_kw.sum() / (2500.0 * hours):.1f} %); "
              f"wind available {site.wind_avail_kw.sum() / 1e3:.1f} MWh "
              f"(capacity factor {100 * site.wind_avail_kw.sum() / (1000.0 * hours):.1f} %); "
              f"WHP available {site.whp_avail_kw.sum() / 1e3:.1f} MWh")
        print(f"import price {site.import_price.min():.3f} / {site.import_price.mean():.3f} / "
              f"{site.import_price.max():.3f} USD/kWh (min / mean / max); "
              f"demand charge {site.demand_charge:.2f} USD/kW for the week")
        print()
        res = compare_scenarios(site, BATTERY)
        results[name] = res
        print(format_scenario_table(res))

        ref, whp = res["PV+wind+battery"], res["PV+wind+battery+WHP"]
        print(f"WHP increment: grid import {ref.import_energy_kwh / 1e3:.1f} -> {whp.import_energy_kwh / 1e3:.1f} MWh, "
              f"peak import {ref.peak_import_kw:,.0f} -> {whp.peak_import_kw:,.0f} kW, "
              f"PV+wind curtailment {ref.curtailment_kwh / 1e3:.2f} -> {whp.curtailment_kwh / 1e3:.2f} MWh, "
              f"cost {ref.total_cost:,.0f} -> {whp.total_cost:,.0f} USD")
        base, lp = compare_with_baseline(site, BATTERY)
        print(f"Full system, rule-based {base.total_cost:,.0f} USD vs LP {lp.total_cost:,.0f} USD "
              f"(same initial and final SoC): LP saving {base.total_cost - lp.total_cost:,.0f} USD "
              f"({100 * (base.total_cost - lp.total_cost) / base.total_cost:.1f} %)")

    print()
    print("Costs are weekly operating costs in USD for a hypothetical site; CO2 is not evaluated")
    print("(no measured emission factor is used). Sizes, scaling, WHP heat and tariff adders are assumptions.")
    _plot(results)


def _plot(results: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5))
    colors = ["#8c564b", "#f2b134", "#4c9be8", "#59a14f", "#9e9e9e"]
    labels = ["WHP", "PV", "wind", "battery discharge", "grid import"]
    for ax, (name, res) in zip(axes, results.items()):
        r = res["PV+wind+battery+WHP"]
        t = r.site.hours / 24.0
        ax.stackplot(t, r.whp_kw, r.pv_kw, r.wind_kw, r.discharge_kw, r.grid_import_kw,
                     labels=labels, colors=colors, step="post", linewidth=0)
        ax.step(t, r.site.load_kw, where="post", color="black", linewidth=1.0, label="load")
        ax.set_ylim(0, 1.45 * float(np.max(r.site.load_kw)))
        ax.set_ylabel("power [kW]")
        ax.set_title(f"{name} week: optimal dispatch, real load shape, prices and weather; assumed site")
        ax2 = ax.twinx()
        ax2.step(t, r.site.import_price, where="post", color="#d62728", linewidth=0.8)
        ax2.set_ylabel("import price [USD/kWh]", color="#d62728")
        ax.legend(ncol=6, fontsize=7.5, loc="upper center")
    axes[-1].set_xlabel("time [days from Monday 00:00 local]")
    fig.tight_layout()
    path = OUTPUT_DIR / "real_case_dispatch.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"\nPlot saved to {path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
