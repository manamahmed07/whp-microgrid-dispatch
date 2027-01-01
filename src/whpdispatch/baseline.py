"""Rule-based baseline dispatcher (no optimisation, no foresight).

The rules, applied independently in each time step, are:

1. Serve the load from on-site generation first: WHP at its minimum stable
   output (if any), then PV, then wind, then WHP above its minimum
   (load-following).
2. If load remains, discharge the battery as far as power and stored energy
   allow; import the rest from the grid.
3. If PV or wind is left over, charge the battery as far as power and
   head-room allow; export what remains if the export price is positive and
   the export limit allows; curtail the rest.

The battery is never charged from the grid (except to hold the lower SoC
limit against self-discharge) and WHP output above the minimum is never used
for charging or export. The rules ignore prices and the demand charge, which
is what makes this a useful reference for the value of optimised dispatch.
"""

from __future__ import annotations

import math

import numpy as np

from .model import BatterySpec, DispatchResult, InfeasibleDispatchError, SiteData

_TOL = 1e-9


def rule_based_dispatch(site: SiteData, battery: BatterySpec | None = None) -> DispatchResult:
    """Run the greedy self-consumption dispatcher.

    Parameters
    ----------
    site:
        Profiles, tariff and grid limits.
    battery:
        Battery parameters or ``None``. ``initial_soc`` must be a number; the
        ``terminal`` setting is ignored (the final SoC is whatever the rules
        produce).

    Returns
    -------
    DispatchResult
        With ``method="rule-based"``. The power balance and SoC recursion
        hold exactly by construction.

    Raises
    ------
    InfeasibleDispatchError
        If the rules would exceed the grid import limit, or cannot absorb a
        must-run WHP surplus.
    """
    bat = BatterySpec.none() if battery is None else battery
    if bat.initial_soc_kwh is None:
        raise ValueError("rule_based_dispatch needs a numeric initial_soc")

    T = site.n_steps
    dt = float(site.dt_h)
    rho = bat.retention(dt)
    eta_c, eta_d = bat.eta_charge, bat.eta_discharge
    e_min, e_max = bat.soc_min_kwh, bat.soc_max_kwh
    has_battery = bat.energy_kwh > 0 and (bat.max_charge_kw > 0 or bat.max_discharge_kw > 0)

    load = np.asarray(site.load_kw, dtype=float)
    pv_av = np.asarray(site.pv_avail_kw, dtype=float)
    wind_av = np.asarray(site.wind_avail_kw, dtype=float)
    whp_lo, whp_hi = site.whp_lower_kw, site.whp_upper_kw
    p_exp = np.asarray(site.export_price, dtype=float)
    imp_lim = math.inf if site.import_limit_kw is None else float(site.import_limit_kw)
    exp_lim = math.inf if site.export_limit_kw is None else float(site.export_limit_kw)

    g_imp, g_exp = np.zeros(T), np.zeros(T)
    pv, wind, whp = np.zeros(T), np.zeros(T), np.zeros(T)
    ch, dis, soc = np.zeros(T), np.zeros(T), np.zeros(T)

    e_prev = float(bat.initial_soc_kwh)
    for t in range(T):
        e_ret = rho * e_prev  # stored energy after self-discharge

        if has_battery:
            # charge needed to stay at the lower SoC limit despite self-discharge
            c_req = max(0.0, (e_min - e_ret) / (eta_c * dt))
            if c_req > bat.max_charge_kw + _TOL:
                raise InfeasibleDispatchError(
                    f"step {t}: charge power cannot hold the lower SoC limit against self-discharge"
                )
            ch_room = max(0.0, min(bat.max_charge_kw, (e_max - e_ret) / (eta_c * dt)) - c_req)
            dis_room = max(0.0, min(bat.max_discharge_kw, (e_ret - e_min) * eta_d / dt))
        else:
            c_req = ch_room = dis_room = 0.0

        need = load[t] + c_req
        h = whp_lo[t]
        forced = max(0.0, h - need)  # must-run WHP output above the demand
        residual = max(0.0, need - h)

        p = min(pv_av[t], residual)
        residual -= p
        w = min(wind_av[t], residual)
        residual -= w
        extra = min(whp_hi[t] - h, residual)
        h += extra
        residual -= extra

        c, d, imp, exp = c_req, 0.0, 0.0, 0.0
        if residual > 0.0:
            d = min(residual, dis_room)
            imp = residual - d
        else:
            exp_room = exp_lim
            # must-run surplus: battery first, then export (no alternative)
            x = min(forced, ch_room)
            c += x
            ch_room -= x
            left = forced - x
            if left > exp_room + 1e-7:
                raise InfeasibleDispatchError(
                    f"step {t}: must-run WHP surplus of {left:.3f} kW cannot be absorbed"
                )
            left = min(left, exp_room)
            exp += left
            exp_room -= left
            # renewable surplus: battery first
            x = min(pv_av[t] - p, ch_room)
            p += x
            c += x
            ch_room -= x
            x = min(wind_av[t] - w, ch_room)
            w += x
            c += x
            ch_room -= x
            # then export if it earns anything
            if p_exp[t] > 0.0:
                x = min(pv_av[t] - p, exp_room)
                p += x
                exp += x
                exp_room -= x
                x = min(wind_av[t] - w, exp_room)
                w += x
                exp += x
                exp_room -= x

        if imp > imp_lim + 1e-7:
            raise InfeasibleDispatchError(
                f"step {t}: rule-based import {imp:.3f} kW exceeds the import limit {imp_lim:.3f} kW"
            )

        e_prev = e_ret + eta_c * c * dt - d * dt / eta_d
        g_imp[t], g_exp[t] = imp, exp
        pv[t], wind[t], whp[t] = p, w, h
        ch[t], dis[t], soc[t] = c, d, e_prev

    return DispatchResult(
        site=site,
        battery=bat,
        method="rule-based",
        grid_import_kw=g_imp,
        grid_export_kw=g_exp,
        pv_kw=pv,
        wind_kw=wind,
        whp_kw=whp,
        charge_kw=ch,
        discharge_kw=dis,
        soc_kwh=soc,
        soc_initial_kwh=float(bat.initial_soc_kwh),
    )
