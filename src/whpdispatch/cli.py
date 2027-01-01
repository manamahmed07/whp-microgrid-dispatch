"""Command-line interface: ``whp-dispatch`` (or ``python -m whpdispatch``)."""

from __future__ import annotations

import argparse
from typing import Sequence

from .model import BatterySpec
from .profiles import synthetic_site
from .scenarios import compare_scenarios, compare_with_baseline, format_scenario_table


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for the ``whp-dispatch`` command."""
    p = argparse.ArgumentParser(
        prog="whp-dispatch",
        description=(
            "Least-cost dispatch of a hypothetical industrial site with waste-heat-to-power, "
            "PV, wind, a battery and a grid connection. Profiles are synthetic and seeded. "
            "Prints a scenario table: no DER / PV+wind / PV+wind+battery / +WHP."
        ),
    )
    p.add_argument("--days", type=int, default=7, help="horizon length in days (default 7)")
    p.add_argument("--dt", type=float, default=0.5, help="time step in hours (default 0.5)")
    p.add_argument("--seed", type=int, default=1, help="random seed for the synthetic profiles")
    p.add_argument("--load-kw", type=float, default=2000.0, help="peak site load [kW]")
    p.add_argument("--pv-kwp", type=float, default=2500.0, help="PV capacity [kWp]")
    p.add_argument("--wind-kw", type=float, default=1000.0, help="wind rated power [kW]")
    p.add_argument("--whp-kw", type=float, default=400.0, help="WHP rated electric output [kW]")
    p.add_argument("--heat-kw", type=float, default=5000.0, help="peak recoverable process heat [kW thermal]")
    p.add_argument("--whp-efficiency", type=float, default=0.10, help="heat-to-power efficiency (0..1)")
    p.add_argument("--whp-min-fraction", type=float, default=0.0, help="WHP minimum stable output as a fraction of rated")
    p.add_argument("--whp-om-cost", type=float, default=0.008, help="WHP variable O&M cost [currency/kWh]")
    p.add_argument("--battery-kwh", type=float, default=2000.0, help="battery energy capacity [kWh]")
    p.add_argument("--battery-kw", type=float, default=1000.0, help="battery power [kW]")
    p.add_argument("--throughput-cost", type=float, default=0.01, help="battery degradation cost [currency/kWh throughput]")
    p.add_argument("--demand-charge", type=float, default=15.0, help="demand charge [currency/kW-month], pro-rated to the horizon")
    p.add_argument("--export-price", type=float, default=0.04, help="export price [currency/kWh]")
    p.add_argument("--import-limit", type=float, default=None, help="grid import limit [kW]")
    p.add_argument("--export-limit", type=float, default=250.0, help="grid export limit [kW]; 0 forbids export (default 250)")
    p.add_argument("--no-export-limit", action="store_true", help="remove the grid export limit")
    p.add_argument("--baseline", action="store_true", help="also compare the full system against the rule-based dispatcher")
    p.add_argument("--dispatch-csv", default=None, metavar="PATH", help="write the optimal dispatch time series of the full system to a CSV file")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    args = build_parser().parse_args(argv)

    site = synthetic_site(
        days=args.days,
        dt_h=args.dt,
        seed=args.seed,
        load_peak_kw=args.load_kw,
        pv_kwp=args.pv_kwp,
        wind_rated_kw=args.wind_kw,
        whp_rated_kw=args.whp_kw,
        heat_peak_kw_th=args.heat_kw,
        whp_efficiency=args.whp_efficiency,
        whp_min_fraction=args.whp_min_fraction,
        whp_om_cost=args.whp_om_cost,
        export_price=args.export_price,
        demand_charge_per_kw_month=args.demand_charge,
        import_limit_kw=args.import_limit,
        export_limit_kw=None if args.no_export_limit else args.export_limit,
    )
    battery = BatterySpec(
        energy_kwh=args.battery_kwh,
        power_kw=args.battery_kw,
        throughput_cost=args.throughput_cost,
    )

    print(
        f"Synthetic site (seed {args.seed}): {args.days} d at {args.dt:g} h steps, "
        f"{site.n_steps} steps; load energy {sum(site.load_kw) * site.dt_h / 1e3:,.1f} MWh"
    )
    print(
        f"PV {args.pv_kwp:g} kWp, wind {args.wind_kw:g} kW, WHP {args.whp_kw:g} kW, "
        f"battery {args.battery_kwh:g} kWh / {args.battery_kw:g} kW; "
        f"demand charge {site.demand_charge:.2f} per kW for this horizon; "
        f"export limit {'none' if site.export_limit_kw is None else format(site.export_limit_kw, 'g') + ' kW'}"
    )
    print()
    results = compare_scenarios(site, battery)
    print(format_scenario_table(results))

    if args.baseline:
        base, lp = compare_with_baseline(site, battery)
        print()
        print("Full system, rule-based vs LP (same initial and final battery SoC):")
        print(format_scenario_table({"rule-based": base, "LP optimum": lp}))
        saving = base.total_cost - lp.total_cost
        pct = 100.0 * saving / base.total_cost if base.total_cost else float("nan")
        print(f"LP saving over rule-based: {saving:,.0f} ({pct:.1f} %)")

    if args.dispatch_csv:
        results["PV+wind+battery+WHP"].write_csv(args.dispatch_csv)
        print(f"\nDispatch time series written to {args.dispatch_csv}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
