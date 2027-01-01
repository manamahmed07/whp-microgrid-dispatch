"""Input and result data structures.

Units used throughout the package
---------------------------------
* power: kW (average over a time step, AC side)
* energy: kWh
* time step length ``dt_h``: hours
* prices: currency per kWh; demand charge: currency per kW
* emission factor: kg CO2 per kWh of grid import

The package is currency-agnostic; "currency" means whatever unit the prices
are given in.
"""

from __future__ import annotations

import csv
import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

TERMINAL_MODES = ("cyclic", "fixed", "free")


class InfeasibleDispatchError(RuntimeError):
    """Raised when no dispatch satisfies the constraints of the problem."""


# --------------------------------------------------------------------------
# Battery
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BatterySpec:
    """Battery energy storage parameters.

    State-of-charge (SoC) dynamics, with ``E_t`` the stored energy at the end
    of step ``t`` [kWh], ``c_t`` the charge power and ``d_t`` the discharge
    power at the AC terminals [kW]::

        E_t = rho * E_{t-1} + eta_ch * c_t * dt - d_t * dt / eta_dis
        rho = (1 - self_discharge_per_hour) ** dt

    Parameters
    ----------
    energy_kwh:
        Nameplate energy capacity [kWh].
    power_kw:
        Maximum charge power at the AC terminals [kW].
    discharge_power_kw:
        Maximum discharge power at the AC terminals [kW]; defaults to
        ``power_kw``.
    eta_charge, eta_discharge:
        One-way efficiencies, each in (0, 1].
    self_discharge_per_hour:
        Fraction of the stored energy lost per hour, in [0, 1).
    soc_min, soc_max:
        Allowed SoC window as fractions of ``energy_kwh``.
    initial_soc:
        SoC before the first step as a fraction of ``energy_kwh``. ``None``
        lets the optimiser choose it; this is only allowed together with
        ``terminal="cyclic"`` (otherwise free initial energy would be a gift).
    terminal:
        ``"cyclic"``: ``E_T = E_0``; ``"fixed"``: ``E_T = terminal_soc *
        energy_kwh``; ``"free"``: no terminal condition.
    terminal_soc:
        Terminal SoC fraction, required for ``terminal="fixed"``.
    throughput_cost:
        Degradation cost per kWh charged or discharged at the AC terminals
        [currency/kWh]. Cost = ``throughput_cost * sum_t (c_t + d_t) * dt``.
        A strictly positive value also makes simultaneous charging and
        discharging strictly sub-optimal for non-negative prices.
    """

    energy_kwh: float
    power_kw: float
    discharge_power_kw: float | None = None
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    self_discharge_per_hour: float = 0.0
    soc_min: float = 0.10
    soc_max: float = 1.00
    initial_soc: float | None = 0.50
    terminal: str = "cyclic"
    terminal_soc: float | None = None
    throughput_cost: float = 0.01

    def __post_init__(self) -> None:
        if self.energy_kwh < 0 or self.power_kw < 0:
            raise ValueError("energy_kwh and power_kw must be non-negative")
        if self.discharge_power_kw is not None and self.discharge_power_kw < 0:
            raise ValueError("discharge_power_kw must be non-negative")
        for name in ("eta_charge", "eta_discharge"):
            v = getattr(self, name)
            if not 0.0 < v <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {v}")
        if not 0.0 <= self.self_discharge_per_hour < 1.0:
            raise ValueError("self_discharge_per_hour must be in [0, 1)")
        if not 0.0 <= self.soc_min <= self.soc_max <= 1.0:
            raise ValueError("need 0 <= soc_min <= soc_max <= 1")
        if self.throughput_cost < 0:
            raise ValueError("throughput_cost must be non-negative")
        if self.terminal not in TERMINAL_MODES:
            raise ValueError(f"terminal must be one of {TERMINAL_MODES}")
        if self.initial_soc is None:
            if self.terminal != "cyclic":
                raise ValueError("initial_soc=None requires terminal='cyclic'")
        elif not self.soc_min - 1e-12 <= self.initial_soc <= self.soc_max + 1e-12:
            raise ValueError("initial_soc must lie within [soc_min, soc_max]")
        if self.terminal == "fixed":
            if self.terminal_soc is None:
                raise ValueError("terminal='fixed' requires terminal_soc")
            if not self.soc_min - 1e-9 <= self.terminal_soc <= self.soc_max + 1e-9:
                raise ValueError("terminal_soc must lie within [soc_min, soc_max]")

    @classmethod
    def none(cls) -> "BatterySpec":
        """A zero-size battery (used internally when no battery is present)."""
        return cls(
            energy_kwh=0.0,
            power_kw=0.0,
            eta_charge=1.0,
            eta_discharge=1.0,
            soc_min=0.0,
            soc_max=1.0,
            initial_soc=0.0,
            terminal="free",
            throughput_cost=0.0,
        )

    @property
    def max_charge_kw(self) -> float:
        """Charge power limit [kW]."""
        return float(self.power_kw)

    @property
    def max_discharge_kw(self) -> float:
        """Discharge power limit [kW]."""
        p = self.power_kw if self.discharge_power_kw is None else self.discharge_power_kw
        return float(p)

    @property
    def soc_min_kwh(self) -> float:
        """Lower stored-energy limit [kWh]."""
        return float(self.soc_min * self.energy_kwh)

    @property
    def soc_max_kwh(self) -> float:
        """Upper stored-energy limit [kWh]."""
        return float(self.soc_max * self.energy_kwh)

    @property
    def usable_energy_kwh(self) -> float:
        """Energy between the SoC limits [kWh]."""
        return self.soc_max_kwh - self.soc_min_kwh

    @property
    def initial_soc_kwh(self) -> float | None:
        """Initial stored energy [kWh], or ``None`` if it is a decision variable."""
        return None if self.initial_soc is None else float(self.initial_soc * self.energy_kwh)

    @property
    def terminal_soc_kwh(self) -> float | None:
        """Required terminal stored energy [kWh] for ``terminal='fixed'``."""
        return None if self.terminal_soc is None else float(self.terminal_soc * self.energy_kwh)

    def retention(self, dt_h: float) -> float:
        """Fraction of stored energy retained over one step: ``(1 - sigma) ** dt``."""
        return float((1.0 - self.self_discharge_per_hour) ** dt_h)


# --------------------------------------------------------------------------
# Site
# --------------------------------------------------------------------------
def _as_profile(value: ArrayLike | None, n: int, name: str, default: float = 0.0) -> FloatArray:
    """Broadcast a scalar or validate an array to a float vector of length ``n``."""
    if value is None:
        return np.full(n, float(default))
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(f"{name} must be a scalar or have shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr.astype(float, copy=True)


@dataclass
class SiteData:
    """Time series and tariff data for one dispatch horizon.

    All profiles have one value per time step of length ``dt_h`` hours and
    are interpreted as step-average power [kW]. Scalars are broadcast.

    Parameters
    ----------
    dt_h:
        Time step length [h].
    load_kw:
        Site electrical load [kW], non-negative.
    pv_avail_kw, wind_avail_kw:
        Available (curtailable) PV and wind power [kW].
    whp_avail_kw:
        Available electric output of the waste-heat-to-power unit [kW], e.g.
        from :func:`whpdispatch.whp.whp_available_power`.
    import_price, export_price:
        Energy prices [currency/kWh]. ``export_price`` must not exceed the
        effective import price ``import_price + carbon_price *
        emission_factor`` in any step, otherwise buying and re-selling in the
        same step would be profitable.
    demand_charge:
        Charge per kW of the highest step-average grid import in the horizon
        [currency/kW]. If the horizon is shorter than the billing period,
        pro-rate the tariff value yourself (see README, Limitations).
    import_limit_kw, export_limit_kw:
        Grid connection limits [kW]; ``None`` means unlimited. Use
        ``export_limit_kw=0`` to forbid export.
    emission_factor:
        Grid emission factor per step [kg CO2/kWh]; ``None`` means emissions
        are not evaluated.
    carbon_price:
        Price on grid-import emissions [currency/kg CO2] added to the
        objective. Default 0 (emissions are reported but not optimised).
    whp_min_kw:
        Minimum stable electric output of the WHP unit [kW]. Steps whose
        available output is below this value are treated as "unit off"
        (upper bound 0); in all other steps the unit must run at or above
        ``whp_min_kw``. This is a continuous bound, not a unit-commitment
        decision.
    whp_om_cost:
        Variable operating cost of WHP generation [currency/kWh].
    """

    dt_h: float
    load_kw: ArrayLike
    pv_avail_kw: ArrayLike | None = None
    wind_avail_kw: ArrayLike | None = None
    whp_avail_kw: ArrayLike | None = None
    import_price: ArrayLike = 0.10
    export_price: ArrayLike = 0.0
    demand_charge: float = 0.0
    import_limit_kw: float | None = None
    export_limit_kw: float | None = None
    emission_factor: ArrayLike | None = None
    carbon_price: float = 0.0
    whp_min_kw: float = 0.0
    whp_om_cost: float = 0.0

    def __post_init__(self) -> None:
        if not self.dt_h > 0:
            raise ValueError("dt_h must be positive")
        load = np.asarray(self.load_kw, dtype=float)
        if load.ndim != 1 or load.size == 0:
            raise ValueError("load_kw must be a non-empty 1-D array")
        n = load.size
        self.load_kw = _as_profile(load, n, "load_kw")
        self.pv_avail_kw = _as_profile(self.pv_avail_kw, n, "pv_avail_kw")
        self.wind_avail_kw = _as_profile(self.wind_avail_kw, n, "wind_avail_kw")
        self.whp_avail_kw = _as_profile(self.whp_avail_kw, n, "whp_avail_kw")
        self.import_price = _as_profile(self.import_price, n, "import_price")
        self.export_price = _as_profile(self.export_price, n, "export_price")
        if self.emission_factor is not None:
            self.emission_factor = _as_profile(self.emission_factor, n, "emission_factor")
            if np.any(self.emission_factor < 0):
                raise ValueError("emission_factor must be non-negative")
        for name in ("load_kw", "pv_avail_kw", "wind_avail_kw", "whp_avail_kw"):
            if np.any(getattr(self, name) < 0):
                raise ValueError(f"{name} must be non-negative")
        for name in ("demand_charge", "carbon_price", "whp_min_kw", "whp_om_cost"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("import_limit_kw", "export_limit_kw"):
            v = getattr(self, name)
            if v is not None and v < 0:
                raise ValueError(f"{name} must be non-negative or None")
        if np.any(self.export_price > self.effective_import_price + 1e-12):
            raise ValueError(
                "export_price exceeds the effective import price in at least one "
                "step; simultaneous import and export would be profitable"
            )

    # -- derived quantities -------------------------------------------------
    @property
    def n_steps(self) -> int:
        """Number of time steps T."""
        return int(np.asarray(self.load_kw).size)

    @property
    def hours(self) -> FloatArray:
        """Start time of each step [h] from the start of the horizon."""
        return np.arange(self.n_steps) * self.dt_h

    @property
    def effective_import_price(self) -> FloatArray:
        """``import_price + carbon_price * emission_factor`` [currency/kWh]."""
        price = np.asarray(self.import_price, dtype=float)
        if self.emission_factor is None or self.carbon_price == 0.0:
            return price
        return price + self.carbon_price * np.asarray(self.emission_factor, dtype=float)

    @property
    def whp_upper_kw(self) -> FloatArray:
        """Upper bound on WHP output per step [kW] (0 where below minimum stable output)."""
        avail = np.asarray(self.whp_avail_kw, dtype=float)
        if self.whp_min_kw <= 0:
            return avail
        return np.where(avail >= self.whp_min_kw, avail, 0.0)

    @property
    def whp_lower_kw(self) -> FloatArray:
        """Lower bound on WHP output per step [kW]."""
        if self.whp_min_kw <= 0:
            return np.zeros(self.n_steps)
        return np.where(self.whp_upper_kw > 0, float(self.whp_min_kw), 0.0)

    def without(self, *, pv: bool = False, wind: bool = False, whp: bool = False) -> "SiteData":
        """Return a copy with the selected resources removed (availability set to zero)."""
        changes: dict[str, Any] = {}
        if pv:
            changes["pv_avail_kw"] = np.zeros(self.n_steps)
        if wind:
            changes["wind_avail_kw"] = np.zeros(self.n_steps)
        if whp:
            changes["whp_avail_kw"] = np.zeros(self.n_steps)
        return dataclasses.replace(self, **changes)


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------
@dataclass
class DispatchResult:
    """Dispatch time series and derived performance indicators.

    All power arrays are step averages in kW and non-negative. ``soc_kwh[t]``
    is the stored energy at the end of step ``t``; ``soc_initial_kwh`` is the
    stored energy before the first step.

    Costs are always recomputed from the dispatch arrays (not taken from the
    solver objective), so results of different dispatch methods are directly
    comparable.
    """

    site: SiteData
    battery: BatterySpec
    method: str
    grid_import_kw: FloatArray
    grid_export_kw: FloatArray
    pv_kw: FloatArray
    wind_kw: FloatArray
    whp_kw: FloatArray
    charge_kw: FloatArray
    discharge_kw: FloatArray
    soc_kwh: FloatArray
    soc_initial_kwh: float
    objective: float | None = None
    solver_message: str = ""

    # -- energies -----------------------------------------------------------
    def _energy(self, power: ArrayLike) -> float:
        return float(np.sum(np.asarray(power, dtype=float)) * self.site.dt_h)

    @property
    def load_energy_kwh(self) -> float:
        """Site load energy [kWh]."""
        return self._energy(self.site.load_kw)

    @property
    def import_energy_kwh(self) -> float:
        """Grid import energy [kWh]."""
        return self._energy(self.grid_import_kw)

    @property
    def export_energy_kwh(self) -> float:
        """Grid export energy [kWh]."""
        return self._energy(self.grid_export_kw)

    @property
    def whp_energy_kwh(self) -> float:
        """WHP energy used [kWh]."""
        return self._energy(self.whp_kw)

    @property
    def pv_curtailment_kwh(self) -> float:
        """Unused available PV energy [kWh]."""
        return self._energy(np.asarray(self.site.pv_avail_kw) - self.pv_kw)

    @property
    def wind_curtailment_kwh(self) -> float:
        """Unused available wind energy [kWh]."""
        return self._energy(np.asarray(self.site.wind_avail_kw) - self.wind_kw)

    @property
    def curtailment_kwh(self) -> float:
        """Unused available PV + wind energy [kWh].

        The split between PV and wind is not unique in the LP (both have zero
        marginal cost); only the sum is meaningful.
        """
        return self.pv_curtailment_kwh + self.wind_curtailment_kwh

    @property
    def whp_unused_kwh(self) -> float:
        """Available WHP energy that was not generated [kWh]."""
        return self._energy(self.site.whp_upper_kw - self.whp_kw)

    # -- grid and battery indicators -----------------------------------------
    @property
    def peak_import_kw(self) -> float:
        """Highest step-average grid import [kW]."""
        return float(np.max(self.grid_import_kw))

    @property
    def self_sufficiency(self) -> float:
        """``1 - import energy / load energy`` (dimensionless).

        Can be slightly negative when a battery charged from the grid adds
        losses and there is little on-site generation.
        """
        load = self.load_energy_kwh
        return float("nan") if load <= 0 else 1.0 - self.import_energy_kwh / load

    @property
    def battery_cycles(self) -> float:
        """Equivalent full cycles: energy drawn from storage / nameplate energy.

        ``sum_t d_t * dt / eta_dis / energy_kwh``.
        """
        if self.battery.energy_kwh <= 0:
            return 0.0
        drawn = self._energy(self.discharge_kw) / self.battery.eta_discharge
        return drawn / self.battery.energy_kwh

    @property
    def emissions_kg(self) -> float | None:
        """Grid-import emissions ``sum_t ef_t * import_t * dt`` [kg CO2], or ``None``.

        Exports receive no emission credit.
        """
        if self.site.emission_factor is None:
            return None
        ef = np.asarray(self.site.emission_factor, dtype=float)
        return float(np.sum(ef * self.grid_import_kw) * self.site.dt_h)

    # -- costs ---------------------------------------------------------------
    @property
    def energy_cost(self) -> float:
        """``sum_t import_price_t * import_t * dt`` [currency]."""
        return float(np.sum(np.asarray(self.site.import_price) * self.grid_import_kw) * self.site.dt_h)

    @property
    def export_revenue(self) -> float:
        """``sum_t export_price_t * export_t * dt`` [currency]."""
        return float(np.sum(np.asarray(self.site.export_price) * self.grid_export_kw) * self.site.dt_h)

    @property
    def demand_cost(self) -> float:
        """``demand_charge * peak_import_kw`` [currency]."""
        return float(self.site.demand_charge * self.peak_import_kw)

    @property
    def degradation_cost(self) -> float:
        """``throughput_cost * sum_t (charge_t + discharge_t) * dt`` [currency]."""
        return float(self.battery.throughput_cost * self._energy(self.charge_kw + self.discharge_kw))

    @property
    def whp_om_cost(self) -> float:
        """``whp_om_cost * sum_t whp_t * dt`` [currency]."""
        return float(self.site.whp_om_cost * self.whp_energy_kwh)

    @property
    def carbon_cost(self) -> float:
        """``carbon_price * emissions`` [currency]; 0 without emission data."""
        em = self.emissions_kg
        return 0.0 if em is None else float(self.site.carbon_price * em)

    @property
    def total_cost(self) -> float:
        """Energy - export revenue + demand + degradation + WHP O&M + carbon [currency]."""
        return (
            self.energy_cost
            - self.export_revenue
            + self.demand_cost
            + self.degradation_cost
            + self.whp_om_cost
            + self.carbon_cost
        )

    # -- diagnostics -----------------------------------------------------------
    def power_balance_residual(self) -> FloatArray:
        """Per-step residual of the power balance [kW].

        ``import - export + pv + wind + whp + discharge - charge - load``.
        """
        return (
            self.grid_import_kw
            - self.grid_export_kw
            + self.pv_kw
            + self.wind_kw
            + self.whp_kw
            + self.discharge_kw
            - self.charge_kw
            - np.asarray(self.site.load_kw)
        )

    def soc_residual(self) -> FloatArray:
        """Per-step residual of the SoC recursion [kWh]."""
        dt = self.site.dt_h
        rho = self.battery.retention(dt)
        prev = np.concatenate(([self.soc_initial_kwh], self.soc_kwh[:-1]))
        expected = (
            rho * prev
            + self.battery.eta_charge * self.charge_kw * dt
            - self.discharge_kw * dt / self.battery.eta_discharge
        )
        return self.soc_kwh - expected

    # -- export ----------------------------------------------------------------
    def summary(self) -> dict[str, float | None]:
        """Key indicators as a flat dictionary."""
        return {
            "total_cost": self.total_cost,
            "energy_cost": self.energy_cost,
            "export_revenue": self.export_revenue,
            "demand_cost": self.demand_cost,
            "degradation_cost": self.degradation_cost,
            "whp_om_cost": self.whp_om_cost,
            "carbon_cost": self.carbon_cost,
            "peak_import_kw": self.peak_import_kw,
            "load_energy_kwh": self.load_energy_kwh,
            "import_energy_kwh": self.import_energy_kwh,
            "export_energy_kwh": self.export_energy_kwh,
            "whp_energy_kwh": self.whp_energy_kwh,
            "curtailment_kwh": self.curtailment_kwh,
            "whp_unused_kwh": self.whp_unused_kwh,
            "self_sufficiency": self.self_sufficiency,
            "battery_cycles": self.battery_cycles,
            "emissions_kg": self.emissions_kg,
        }

    def timeseries(self) -> dict[str, FloatArray]:
        """Dispatch time series as a dictionary of equal-length arrays."""
        return {
            "hour": self.site.hours,
            "load_kw": np.asarray(self.site.load_kw),
            "grid_import_kw": self.grid_import_kw,
            "grid_export_kw": self.grid_export_kw,
            "pv_kw": self.pv_kw,
            "wind_kw": self.wind_kw,
            "whp_kw": self.whp_kw,
            "charge_kw": self.charge_kw,
            "discharge_kw": self.discharge_kw,
            "soc_kwh": self.soc_kwh,
            "pv_avail_kw": np.asarray(self.site.pv_avail_kw),
            "wind_avail_kw": np.asarray(self.site.wind_avail_kw),
            "whp_avail_kw": self.site.whp_upper_kw,
            "import_price": np.asarray(self.site.import_price),
        }

    def write_csv(self, path: str) -> None:
        """Write :meth:`timeseries` to a CSV file."""
        series = self.timeseries()
        names = list(series)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(names)
            for row in zip(*(series[k] for k in names)):
                writer.writerow([f"{float(v):.6g}" for v in row])
