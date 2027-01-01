"""Scenario comparison for a hypothetical two-shift plant (synthetic data).

Run from the repository root:

    python examples/scenario_comparison.py

All profiles, prices and equipment sizes are synthetic and illustrative. The
script prints the scenario table, the incremental effect of adding
waste-heat-to-power (WHP) to a PV + wind + battery site, and a comparison of
the LP optimum with the rule-based dispatcher. If matplotlib is installed it
also saves a dispatch plot to examples/output/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from whpdispatch import (  # noqa: E402
    BatterySpec,
    compare_scenarios,
    compare_with_baseline,
    format_scenario_table,
    synthetic_site,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def main() -> None:
    site = synthetic_site(days=7, dt_h=0.5, seed=1)
    battery = BatterySpec(energy_kwh=2000.0, power_kw=1000.0)

    print("Hypothetical plant, synthetic profiles (seed 1), 7 days at 30-min steps")
    print(
        f"load {site.load_kw.sum() * site.dt_h / 1e3:.1f} MWh, "
        f"PV available {site.pv_avail_kw.sum() * site.dt_h / 1e3:.1f} MWh, "
        f"wind available {site.wind_avail_kw.sum() * site.dt_h / 1e3:.1f} MWh, "
        f"WHP available {site.whp_avail_kw.sum() * site.dt_h / 1e3:.1f} MWh"
    )
    print()

    results = compare_scenarios(site, battery)
    print(format_scenario_table(results))

    ref = results["PV+wind+battery"]
    whp = results["PV+wind+battery+WHP"]
    print()
    print("Effect of adding WHP to the PV + wind + battery site (operating cost only):")
    rows = (
        ("grid import [MWh]", ref.import_energy_kwh / 1e3, whp.import_energy_kwh / 1e3),
        ("peak import [kW]", ref.peak_import_kw, whp.peak_import_kw),
        ("demand charge [currency]", ref.demand_cost, whp.demand_cost),
        ("PV+wind curtailment [MWh]", ref.curtailment_kwh / 1e3, whp.curtailment_kwh / 1e3),
        ("total cost [currency]", ref.total_cost, whp.total_cost),
        ("emissions [t CO2]", ref.emissions_kg / 1e3, whp.emissions_kg / 1e3),
    )
    print(f"  {'quantity':<28}{'without WHP':>13}{'with WHP':>13}{'change':>12}")
    for name, a, b in rows:
        change = f"{100.0 * (b - a) / a:+.1f} %" if abs(a) > 1e-9 else "n/a"
        print(f"  {name:<28}{a:>13,.2f}{b:>13,.2f}{change:>12}")

    base, lp = compare_with_baseline(site, battery)
    print()
    print("Full system, rule-based dispatch vs LP optimum (same initial and final SoC):")
    print(format_scenario_table({"rule-based": base, "LP optimum": lp}))
    print(
        f"LP saving over rule-based: {base.total_cost - lp.total_cost:,.0f} "
        f"({100.0 * (base.total_cost - lp.total_cost) / base.total_cost:.1f} %)"
    )

    _plot(whp)


def _plot(res) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    t = res.site.hours / 24.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    supply = [res.whp_kw, res.pv_kw, res.wind_kw, res.discharge_kw, res.grid_import_kw]
    labels = ["WHP", "PV", "wind", "battery discharge", "grid import"]
    colors = ["#8c564b", "#f2b134", "#4c9be8", "#59a14f", "#9e9e9e"]
    ax1.stackplot(t, *supply, labels=labels, colors=colors, step="post", linewidth=0)
    ax1.step(t, res.site.load_kw, where="post", color="black", linewidth=1.0, label="load")
    ax1.step(t, res.site.load_kw + res.charge_kw + res.grid_export_kw, where="post",
             color="black", linewidth=0.7, linestyle=":", label="load + charging + export")
    ax1.set_ylabel("power [kW]")
    ax1.set_title("Optimal dispatch, PV + wind + battery + WHP (synthetic data)")
    ax1.legend(ncol=7, fontsize=7.5, loc="upper center")
    ax1.set_ylim(0, 1.45 * float(np.max(res.site.load_kw)))
    ax2.step(t, res.soc_kwh, where="post", color="#59a14f")
    ax2.set_ylabel("stored energy [kWh]")
    ax2.set_xlabel("time [days from Monday 00:00]")
    ax2b = ax2.twinx()
    ax2b.step(t, res.site.import_price, where="post", color="#d62728", linewidth=0.8)
    ax2b.set_ylabel("import price [currency/kWh]", color="#d62728")
    fig.tight_layout()
    path = OUTPUT_DIR / "dispatch_full_system.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"\nPlot saved to {path.relative_to(Path(__file__).resolve().parents[1]).as_posix()}")


if __name__ == "__main__":
    main()
