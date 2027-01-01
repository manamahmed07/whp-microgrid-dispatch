"""Seeded synthetic profiles for testing and demonstration.

Everything produced here is synthetic. The shapes are plausible for a
two-shift industrial site but are not derived from measurements of any real
plant, weather station or tariff. Use measured data for actual studies.

The horizon starts on a Monday at 00:00. Profiles are evaluated at the
mid-point of each step.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from .model import FloatArray, SiteData
from .whp import whp_available_power


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def time_axes(days: int, dt_h: float) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """Return ``(hours, hour_of_day, day_of_week)`` for a horizon.

    ``hours`` is the step start time [h]; ``hour_of_day`` is evaluated at the
    step mid-point (0..24); ``day_of_week`` is 0 for Monday .. 6 for Sunday.
    """
    if days < 1:
        raise ValueError("days must be >= 1")
    steps_per_day = 24.0 / dt_h
    if dt_h <= 0 or abs(steps_per_day - round(steps_per_day)) > 1e-9:
        raise ValueError("dt_h must divide 24 h into a whole number of steps")
    n = int(round(steps_per_day)) * int(days)
    hours = np.arange(n) * dt_h
    mid = hours + 0.5 * dt_h
    return hours, np.mod(mid, 24.0), (np.floor(mid / 24.0).astype(int) % 7)


def ar1_noise(rng: np.random.Generator, n: int, phi: float) -> FloatArray:
    """Stationary AR(1) series with unit variance.

    ``x_t = phi * x_{t-1} + sqrt(1 - phi^2) * eps_t``, ``eps_t ~ N(0, 1)``.
    """
    if not 0.0 <= phi < 1.0:
        raise ValueError("phi must be in [0, 1)")
    eps = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = eps[0]
    scale = math.sqrt(1.0 - phi * phi)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + scale * eps[i]
    return x


def _shift_factor(
    hour_of_day: FloatArray,
    day_of_week: np.ndarray,
    day_shift: float,
    late_shift: float,
    night: float,
    weekend: float,
) -> FloatArray:
    """Piecewise-constant activity level: 06-14 day shift, 14-22 late shift, else night."""
    f = np.full(hour_of_day.shape, night)
    f[(hour_of_day >= 6.0) & (hour_of_day < 14.0)] = day_shift
    f[(hour_of_day >= 14.0) & (hour_of_day < 22.0)] = late_shift
    f[day_of_week >= 5] = weekend
    return f


def _first_order_lag(u: FloatArray, dt_h: float, tau_h: float) -> FloatArray:
    """Exact discretisation of ``tau * dy/dt = u - y`` for piecewise-constant ``u``."""
    if tau_h <= 0:
        return u.copy()
    alpha = 1.0 - math.exp(-dt_h / tau_h)
    y = np.empty_like(u)
    y[0] = u[0]
    for i in range(1, u.size):
        y[i] = y[i - 1] + alpha * (u[i] - y[i - 1])
    return y


# --------------------------------------------------------------------------
# individual profiles
# --------------------------------------------------------------------------
def industrial_load_profile(
    days: int,
    dt_h: float,
    peak_kw: float,
    rng: np.random.Generator,
    noise_std: float = 0.03,
) -> FloatArray:
    """Synthetic electrical load of a two-shift plant [kW].

    Activity level: 1.0 (day shift 06-14), 0.9 (late shift 14-22), 0.45
    (night), 0.35 (Saturday/Sunday), smoothed with a 0.5 h first-order lag and
    multiplied by ``1 + noise_std * AR(1)``.
    """
    _, hod, dow = time_axes(days, dt_h)
    level = _first_order_lag(_shift_factor(hod, dow, 1.0, 0.9, 0.45, 0.35), dt_h, 0.5)
    noise = ar1_noise(rng, hod.size, phi=math.exp(-dt_h / 2.0))
    return np.clip(peak_kw * level * (1.0 + noise_std * noise), 0.0, None)


def pv_profile(
    days: int,
    dt_h: float,
    kwp: float,
    rng: np.random.Generator,
    sunrise_h: float = 6.0,
    sunset_h: float = 18.0,
    performance_ratio: float = 0.85,
) -> FloatArray:
    """Synthetic PV output [kW]: half-sine clear-sky shape times a cloud factor.

    ``P = kWp * PR * max(0, sin(pi * (h - sunrise) / (sunset - sunrise))) * k_day * k_t``

    ``k_day ~ Beta(5, 2)`` is a daily clearness factor and
    ``k_t = clip(1 - 0.15 * |AR(1)|, 0, 1)`` is intra-day cloud noise. This is
    a shape model, not a solar-position or irradiance model.
    """
    _, hod, _ = time_axes(days, dt_h)
    n = hod.size
    clear = np.clip(np.sin(np.pi * (hod - sunrise_h) / (sunset_h - sunrise_h)), 0.0, None)
    clear[(hod < sunrise_h) | (hod > sunset_h)] = 0.0
    k_day = np.repeat(rng.beta(5.0, 2.0, size=days), n // days)
    k_t = np.clip(1.0 - 0.15 * np.abs(ar1_noise(rng, n, phi=math.exp(-dt_h / 1.0))), 0.0, 1.0)
    return kwp * performance_ratio * clear * k_day * k_t


def wind_speed_series(
    days: int,
    dt_h: float,
    rng: np.random.Generator,
    mean_speed: float = 7.0,
    weibull_k: float = 2.0,
    correlation_time_h: float = 12.0,
) -> FloatArray:
    """Synthetic hub-height wind speed [m/s] with Weibull marginal distribution.

    A Gaussian AR(1) series ``z_t`` (lag-one correlation
    ``exp(-dt / correlation_time)``) is mapped through the normal CDF and the
    inverse Weibull CDF::

        v_t = c * (-ln(1 - Phi(z_t))) ** (1 / k),   c = mean_speed / Gamma(1 + 1/k)
    """
    hours, _, _ = time_axes(days, dt_h)
    z = ar1_noise(rng, hours.size, phi=math.exp(-dt_h / correlation_time_h))
    u = np.clip(ndtr(z), 1e-12, 1.0 - 1e-12)
    c = mean_speed / math.gamma(1.0 + 1.0 / weibull_k)
    return c * (-np.log1p(-u)) ** (1.0 / weibull_k)


def wind_power_curve(
    speed: FloatArray | float,
    rated_kw: float,
    cut_in: float = 3.0,
    rated_speed: float = 12.0,
    cut_out: float = 25.0,
) -> FloatArray:
    """Simple cubic wind-turbine power curve [kW].

    ::

        P = 0                                             v < v_ci or v >= v_co
        P = P_r * (v^3 - v_ci^3) / (v_r^3 - v_ci^3)       v_ci <= v < v_r
        P = P_r                                           v_r <= v < v_co
    """
    if not 0.0 <= cut_in < rated_speed < cut_out:
        raise ValueError("need 0 <= cut_in < rated_speed < cut_out")
    v = np.asarray(speed, dtype=float)
    ramp = (v**3 - cut_in**3) / (rated_speed**3 - cut_in**3)
    p = rated_kw * np.clip(ramp, 0.0, 1.0)
    return np.where((v < cut_in) | (v >= cut_out), 0.0, p)


def process_heat_profile(
    days: int,
    dt_h: float,
    peak_kw_th: float,
    rng: np.random.Generator,
    thermal_lag_h: float = 2.0,
    noise_std: float = 0.02,
) -> FloatArray:
    """Synthetic recoverable process heat flow [kW thermal].

    Follows the production shifts (1.0 day shift, 0.9 late shift, 0.3 night
    hot-standby, 0.15 weekend) through a first-order lag with time constant
    ``thermal_lag_h`` that stands in for the thermal inertia of the process,
    with multiplicative AR(1) noise.
    """
    _, hod, dow = time_axes(days, dt_h)
    level = _first_order_lag(_shift_factor(hod, dow, 1.0, 0.9, 0.30, 0.15), dt_h, thermal_lag_h)
    noise = ar1_noise(rng, hod.size, phi=math.exp(-dt_h / 3.0))
    return np.clip(peak_kw_th * level * (1.0 + noise_std * noise), 0.0, None)


def tou_import_price(
    days: int,
    dt_h: float,
    off_peak: float = 0.07,
    shoulder: float = 0.11,
    on_peak: float = 0.19,
) -> FloatArray:
    """Hypothetical three-band time-of-use import price [currency/kWh].

    Weekdays: on-peak 16-21, shoulder 07-16 and 21-22, off-peak otherwise.
    Weekends: off-peak all day.
    """
    _, hod, dow = time_axes(days, dt_h)
    price = np.full(hod.shape, off_peak)
    weekday = dow < 5
    price[weekday & (hod >= 7.0) & (hod < 22.0)] = shoulder
    price[weekday & (hod >= 16.0) & (hod < 21.0)] = on_peak
    return price


def emission_factor_profile(
    days: int, dt_h: float, mean: float = 0.40, amplitude: float = 0.10
) -> FloatArray:
    """Hypothetical diurnal grid emission factor [kg CO2/kWh].

    ``ef = mean + amplitude * cos(2 pi (h - 19) / 24)`` (highest at 19:00).
    """
    _, hod, _ = time_axes(days, dt_h)
    return mean + amplitude * np.cos(2.0 * np.pi * (hod - 19.0) / 24.0)


# --------------------------------------------------------------------------
# complete site
# --------------------------------------------------------------------------
def synthetic_site(
    days: int = 7,
    dt_h: float = 0.5,
    seed: int = 1,
    *,
    load_peak_kw: float = 2000.0,
    pv_kwp: float = 2500.0,
    wind_rated_kw: float = 1000.0,
    whp_rated_kw: float = 400.0,
    heat_peak_kw_th: float = 5000.0,
    whp_efficiency: float = 0.10,
    whp_min_fraction: float = 0.0,
    whp_om_cost: float = 0.008,
    export_price: float = 0.04,
    demand_charge_per_kw_month: float = 15.0,
    import_limit_kw: float | None = None,
    export_limit_kw: float | None = 250.0,
    mean_wind_speed: float = 7.0,
    carbon_price: float = 0.0,
) -> SiteData:
    """Build a complete synthetic :class:`SiteData` for a hypothetical plant.

    The same ``seed`` always gives the same profiles. Each profile uses its
    own random stream, so changing e.g. ``pv_kwp`` does not alter the load or
    wind series.

    The demand charge is pro-rated to the horizon:
    ``demand_charge = demand_charge_per_kw_month * days / 30``.

    The default export limit of 250 kW represents an export-constrained grid
    connection, which is what makes PV/wind curtailment possible; pass
    ``export_limit_kw=None`` for an unconstrained connection.

    ``whp_efficiency`` (default 0.10) is an assumed net conversion efficiency
    for a low-temperature heat source; all default values are illustrative.
    """
    ss = np.random.SeedSequence(int(seed))
    rng_load, rng_pv, rng_wind, rng_heat = (np.random.default_rng(s) for s in ss.spawn(4))

    load = industrial_load_profile(days, dt_h, load_peak_kw, rng_load)
    pv = pv_profile(days, dt_h, pv_kwp, rng_pv)
    wind = wind_power_curve(
        wind_speed_series(days, dt_h, rng_wind, mean_speed=mean_wind_speed), wind_rated_kw
    )
    heat = process_heat_profile(days, dt_h, heat_peak_kw_th, rng_heat)
    whp = whp_available_power(heat, whp_efficiency, whp_rated_kw)

    return SiteData(
        dt_h=dt_h,
        load_kw=load,
        pv_avail_kw=pv,
        wind_avail_kw=wind,
        whp_avail_kw=whp,
        import_price=tou_import_price(days, dt_h),
        export_price=export_price,
        demand_charge=demand_charge_per_kw_month * days / 30.0,
        import_limit_kw=import_limit_kw,
        export_limit_kw=export_limit_kw,
        emission_factor=emission_factor_profile(days, dt_h),
        carbon_price=carbon_price,
        whp_min_kw=whp_min_fraction * whp_rated_kw,
        whp_om_cost=whp_om_cost,
    )
