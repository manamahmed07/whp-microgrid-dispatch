"""Least-cost dispatch as a linear programme (LP) solved with HiGHS.

Decision variables (all >= 0, one per time step ``t = 1..T`` unless noted)
--------------------------------------------------------------------------
``g_imp_t``  grid import [kW]          ``g_exp_t``  grid export [kW]
``pv_t``     PV used [kW]              ``w_t``      wind used [kW]
``h_t``      WHP output used [kW]      ``c_t``      battery charge [kW]
``d_t``      battery discharge [kW]    ``E_t``      stored energy, end of step [kWh]
``P``        peak grid import [kW] (scalar)
``E_0``      stored energy before step 1 [kWh] (scalar; fixed unless
             ``initial_soc=None``)

Objective [currency]
--------------------
::

    min  sum_t dt * [ (p_imp_t + k_c * ef_t) * g_imp_t - p_exp_t * g_exp_t
                      + k_om * h_t + k_deg * (c_t + d_t) ]
         + k_dem * P

Constraints
-----------
::

    g_imp_t - g_exp_t + pv_t + w_t + h_t + d_t - c_t = L_t          (power balance)
    E_t = rho * E_{t-1} + eta_ch * dt * c_t - (dt / eta_dis) * d_t  (SoC dynamics)
    g_imp_t <= P                                                    (peak definition)
    E_T = E_0   (cyclic)   or   E_T = E_term   (fixed)   or none    (terminal)
    0 <= pv_t <= PV_t,  0 <= w_t <= W_t,  h_min_t <= h_t <= H_t
    0 <= c_t <= P_ch,   0 <= d_t <= P_dis,  E_min <= E_t <= E_max
    0 <= g_imp_t <= G_imp_max,  0 <= g_exp_t <= G_exp_max

with ``rho = (1 - sigma) ** dt``. Curtailment is implied: ``PV_t - pv_t`` and
``W_t - w_t``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .model import BatterySpec, DispatchResult, FloatArray, InfeasibleDispatchError, SiteData

#: Order of the per-step variable blocks in the LP vector.
VARIABLE_BLOCKS = ("g_imp", "g_exp", "pv", "wind", "whp", "charge", "discharge", "soc")


@dataclass
class LinearProgram:
    """Matrices of ``min c @ x  s.t.  A_eq x = b_eq,  A_ub x <= b_ub,  lb <= x <= ub``.

    The variable vector is ``[g_imp (T), g_exp (T), pv (T), wind (T), whp (T),
    charge (T), discharge (T), soc (T), peak (1), soc_initial (1)]``.
    """

    c: FloatArray
    A_eq: sparse.csr_matrix
    b_eq: FloatArray
    A_ub: sparse.csr_matrix
    b_ub: FloatArray
    lb: FloatArray
    ub: FloatArray
    n_steps: int

    def block(self, name: str) -> slice:
        """Slice of the variable vector holding the per-step block ``name``."""
        k = VARIABLE_BLOCKS.index(name)
        return slice(k * self.n_steps, (k + 1) * self.n_steps)

    @property
    def i_peak(self) -> int:
        """Index of the peak-import variable."""
        return len(VARIABLE_BLOCKS) * self.n_steps

    @property
    def i_soc0(self) -> int:
        """Index of the initial stored-energy variable."""
        return len(VARIABLE_BLOCKS) * self.n_steps + 1


def build_lp(site: SiteData, battery: BatterySpec | None = None) -> LinearProgram:
    """Assemble the dispatch LP with sparse constraint matrices.

    See the module docstring for the formulation. The problem has
    ``8 T + 2`` variables, ``2 T`` (+1 if cyclic) equality rows and ``T``
    inequality rows.
    """
    bat = BatterySpec.none() if battery is None else battery
    T = site.n_steps
    dt = float(site.dt_h)
    nb = len(VARIABLE_BLOCKS)
    n = nb * T + 2
    off = {name: k * T for k, name in enumerate(VARIABLE_BLOCKS)}
    i_peak, i_soc0 = nb * T, nb * T + 1
    t = np.arange(T)

    # ---- objective ---------------------------------------------------------
    c = np.zeros(n)
    c[off["g_imp"] + t] = dt * site.effective_import_price
    c[off["g_exp"] + t] = -dt * np.asarray(site.export_price)
    c[off["whp"] + t] = dt * site.whp_om_cost
    c[off["charge"] + t] = dt * bat.throughput_cost
    c[off["discharge"] + t] = dt * bat.throughput_cost
    c[i_peak] = site.demand_charge

    # ---- equality constraints ---------------------------------------------
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    def add(r: np.ndarray, col: np.ndarray, v: float | np.ndarray) -> None:
        rows.append(np.asarray(r))
        cols.append(np.asarray(col))
        vals.append(np.broadcast_to(np.asarray(v, dtype=float), np.shape(r)).copy())

    # power balance, rows 0..T-1
    for name, sign in (
        ("g_imp", 1.0),
        ("g_exp", -1.0),
        ("pv", 1.0),
        ("wind", 1.0),
        ("whp", 1.0),
        ("discharge", 1.0),
        ("charge", -1.0),
    ):
        add(t, off[name] + t, sign)

    # SoC dynamics, rows T..2T-1:
    #   E_t - rho E_{t-1} - eta_ch dt c_t + (dt/eta_dis) d_t = 0
    rho = bat.retention(dt)
    add(T + t, off["soc"] + t, 1.0)
    add(T + t[1:], off["soc"] + t[:-1], -rho)
    add(np.array([T]), np.array([i_soc0]), -rho)
    add(T + t, off["charge"] + t, -bat.eta_charge * dt)
    add(T + t, off["discharge"] + t, dt / bat.eta_discharge)

    n_eq = 2 * T
    b_eq = np.concatenate([np.asarray(site.load_kw, dtype=float), np.zeros(T)])
    if bat.terminal == "cyclic":
        add(np.array([n_eq, n_eq]), np.array([off["soc"] + T - 1, i_soc0]), np.array([1.0, -1.0]))
        b_eq = np.append(b_eq, 0.0)
        n_eq += 1

    A_eq = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_eq, n)
    ).tocsr()

    # ---- inequality: g_imp_t - P <= 0 ---------------------------------------
    A_ub = sparse.coo_matrix(
        (
            np.concatenate([np.ones(T), -np.ones(T)]),
            (np.concatenate([t, t]), np.concatenate([off["g_imp"] + t, np.full(T, i_peak)])),
        ),
        shape=(T, n),
    ).tocsr()
    b_ub = np.zeros(T)

    # ---- bounds -------------------------------------------------------------
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    if site.import_limit_kw is not None:
        ub[off["g_imp"] + t] = site.import_limit_kw
    if site.export_limit_kw is not None:
        ub[off["g_exp"] + t] = site.export_limit_kw
    ub[off["pv"] + t] = site.pv_avail_kw
    ub[off["wind"] + t] = site.wind_avail_kw
    lb[off["whp"] + t] = site.whp_lower_kw
    ub[off["whp"] + t] = site.whp_upper_kw
    ub[off["charge"] + t] = bat.max_charge_kw
    ub[off["discharge"] + t] = bat.max_discharge_kw
    lb[off["soc"] + t] = bat.soc_min_kwh
    ub[off["soc"] + t] = bat.soc_max_kwh
    if bat.terminal == "fixed":
        lb[off["soc"] + T - 1] = ub[off["soc"] + T - 1] = bat.terminal_soc_kwh
    if bat.initial_soc_kwh is None:
        lb[i_soc0], ub[i_soc0] = bat.soc_min_kwh, bat.soc_max_kwh
    else:
        lb[i_soc0] = ub[i_soc0] = bat.initial_soc_kwh

    return LinearProgram(c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, lb=lb, ub=ub, n_steps=T)


def solve_dispatch(
    site: SiteData,
    battery: BatterySpec | None = None,
    *,
    feasibility_tol: float = 1e-9,
) -> DispatchResult:
    """Solve the least-cost dispatch LP.

    Parameters
    ----------
    site:
        Profiles, tariff and grid limits.
    battery:
        Battery parameters, or ``None`` for a site without storage.
    feasibility_tol:
        Primal and dual feasibility tolerance passed to HiGHS.

    Returns
    -------
    DispatchResult
        Optimal dispatch. ``result.objective`` holds the raw solver objective;
        all reported costs are recomputed from the dispatch arrays.

    Raises
    ------
    InfeasibleDispatchError
        If the LP is infeasible or unbounded. Typical causes: the import
        limit is below the residual load, or a must-run WHP minimum output
        exceeds what load, battery and export limit can absorb.

    Notes
    -----
    Two post-processing steps are applied, neither of which changes the
    optimal cost: values are clipped to their bounds (removes solver noise of
    the order of the feasibility tolerance), and grid import and export are
    netted within each step. Simultaneous import and export can only appear
    in an optimal solution when it is cost-neutral (equal import and export
    price), so netting leaves the objective unchanged and never raises the
    peak import.
    """
    bat = BatterySpec.none() if battery is None else battery
    lp = build_lp(site, bat)
    res = linprog(
        lp.c,
        A_ub=lp.A_ub,
        b_ub=lp.b_ub,
        A_eq=lp.A_eq,
        b_eq=lp.b_eq,
        bounds=np.column_stack([lp.lb, lp.ub]),
        method="highs",
        options={
            "primal_feasibility_tolerance": feasibility_tol,
            "dual_feasibility_tolerance": feasibility_tol,
        },
    )
    if res.status != 0 or res.x is None:
        raise InfeasibleDispatchError(
            f"dispatch LP not solved (status {res.status}): {res.message.strip()} "
            "Check the grid import limit against the residual load, and the WHP "
            "minimum output against load, battery and export limit."
        )

    x = np.clip(res.x, lp.lb, lp.ub)
    g_imp = x[lp.block("g_imp")]
    g_exp = x[lp.block("g_exp")]
    net = g_imp - g_exp
    g_imp, g_exp = np.maximum(net, 0.0), np.maximum(-net, 0.0)

    return DispatchResult(
        site=site,
        battery=bat,
        method="lp",
        grid_import_kw=g_imp,
        grid_export_kw=g_exp,
        pv_kw=x[lp.block("pv")].copy(),
        wind_kw=x[lp.block("wind")].copy(),
        whp_kw=x[lp.block("whp")].copy(),
        charge_kw=x[lp.block("charge")].copy(),
        discharge_kw=x[lp.block("discharge")].copy(),
        soc_kwh=x[lp.block("soc")].copy(),
        soc_initial_kwh=float(x[lp.i_soc0]),
        objective=float(res.fun),
        solver_message=str(res.message).strip(),
    )
