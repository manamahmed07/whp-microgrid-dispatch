"""Operating-cost sensitivity to WHP rated capacity (synthetic data).

Run from the repository root:

    python examples/whp_sizing_sweep.py

A hypothetical plant with fixed PV, wind and battery is dispatched optimally
for a range of WHP unit sizes. The recoverable heat profile is the same in
every case (peak 5000 kW thermal, 10 % conversion efficiency, so at most
500 kW electric), which is why the benefit saturates. Investment cost is not
modelled: the "saving per kW" column is the weekly operating-cost saving per
kW of rated capacity, to be set against the cost of the unit by the user.

All data are synthetic and illustrative.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whpdispatch import BatterySpec, solve_dispatch, synthetic_site  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SIZES_KW = (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0)


def main() -> None:
    battery = BatterySpec(energy_kwh=2000.0, power_kw=1000.0)
    print("WHP size sweep, hypothetical plant, synthetic profiles (seed 1), 7 days at 30-min steps")
    print("PV 2500 kWp, wind 1000 kW, battery 2000 kWh / 1000 kW, export limit 250 kW")
    print()
    header = (
        f"{'WHP kW':>7}{'total cost':>12}{'saving':>9}{'saving/kW':>11}{'peak kW':>9}"
        f"{'import MWh':>12}{'RE curt MWh':>13}{'WHP MWh':>9}{'WHP CF %':>10}{'CO2 t':>8}"
    )
    print(header)
    print("-" * len(header))

    sizes, costs, peaks = [], [], []
    ref_cost = None
    for kw in SIZES_KW:
        site = synthetic_site(days=7, dt_h=0.5, seed=1, whp_rated_kw=kw)
        r = solve_dispatch(site, battery)
        if ref_cost is None:
            ref_cost = r.total_cost
        saving = ref_cost - r.total_cost
        hours = site.n_steps * site.dt_h
        cf = f"{100.0 * r.whp_energy_kwh / (kw * hours):.1f}" if kw > 0 else "-"
        per_kw = f"{saving / kw:.2f}" if kw > 0 else "-"
        print(
            f"{kw:>7.0f}{r.total_cost:>12,.0f}{saving:>9,.0f}{per_kw:>11}{r.peak_import_kw:>9,.0f}"
            f"{r.import_energy_kwh / 1e3:>12.1f}{r.curtailment_kwh / 1e3:>13.2f}"
            f"{r.whp_energy_kwh / 1e3:>9.1f}{cf:>10}{r.emissions_kg / 1e3:>8.1f}"
        )
        sizes.append(kw)
        costs.append(r.total_cost)
        peaks.append(r.peak_import_kw)

    _plot(sizes, costs, peaks)


def _plot(sizes: list[float], costs: list[float], peaks: list[float]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the plot")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(sizes, costs, marker="o", color="#1f77b4")
    ax.set_xlabel("WHP rated electric output [kW]")
    ax.set_ylabel("weekly operating cost [currency]", color="#1f77b4")
    ax2 = ax.twinx()
    ax2.plot(sizes, peaks, marker="s", color="#d62728")
    ax2.set_ylabel("peak grid import [kW]", color="#d62728")
    ax.set_title("WHP size sweep (synthetic data)")
    fig.tight_layout()
    path = OUTPUT_DIR / "whp_sizing_sweep.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"\nPlot saved to {path.relative_to(Path(__file__).resolve().parents[1]).as_posix()}")


if __name__ == "__main__":
    main()
