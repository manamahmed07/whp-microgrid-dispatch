"""Build a dispatch case from public measured data.

Readers for the file formats stored under ``data/`` (see ``data/SOURCES.md``
and ``scripts/fetch_data.py``):

* NYISO real-time actual load, 5-minute readings per zone [MW]
  (``data/nyiso_pal/``);
* NYISO day-ahead zonal locational based marginal price (LBMP), hourly
  [USD/MWh] (``data/nyiso_damlbmp/``);
* Open-Meteo historical weather API responses (ERA5 reanalysis), hourly, in
  UTC (``data/open_meteo/``).

Time conventions
----------------
NYISO time stamps are local prevailing time; the load files label each row
``EST`` (UTC-5) or ``EDT`` (UTC-4). Hourly values are indexed by the local
*hour beginning* ``h`` and describe the interval ``[h, h + 1 h)``.

Open-Meteo time stamps are requested in UTC. Shortwave radiation at time
stamp ``T`` is the mean over the preceding hour ``(T - 1 h, T]``, so the
value for interval ``[h, h + 1 h)`` is the one stamped ``h + 1 h``. Wind
speed and temperature are instantaneous; the interval value is the mean of
the readings at ``h`` and ``h + 1 h``.

Only the standard library and NumPy are used for parsing; the files are
treated as plain data.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .model import FloatArray, SiteData
from .profiles import wind_power_curve
from .whp import whp_available_power

UTC_OFFSET_H = {"EST": -5, "EDT": -4}
_HOUR = dt.timedelta(hours=1)


# --------------------------------------------------------------------------
# conversion model
# --------------------------------------------------------------------------
def pv_power_from_irradiance(
    irradiance_w_m2: ArrayLike,
    kwp: float,
    temp_air_c: ArrayLike | None = None,
    performance_ratio: float = 0.85,
    temp_coeff_per_k: float = -0.004,
    noct_c: float = 45.0,
) -> FloatArray:
    """PV AC output from irradiance with a NOCT cell-temperature correction [kW].

    ::

        T_cell = T_air + (NOCT - 20) / 800 * G
        P = kWp * PR * (G / 1000) * (1 + gamma * (T_cell - 25)),  clipped to [0, kWp]

    ``G`` [W/m2] is used directly as the in-plane irradiance. When global
    horizontal irradiance is passed (as in the real-data case) this describes
    a horizontal array; no transposition to a tilted plane is done, which
    understates the winter yield of a tilted array. Without ``temp_air_c``
    the temperature factor is 1.

    Parameters
    ----------
    irradiance_w_m2:
        In-plane irradiance [W/m2].
    kwp:
        Array rating at 1000 W/m2 and 25 deg C cell temperature [kW].
    temp_air_c:
        Ambient air temperature [deg C], optional.
    performance_ratio:
        Lumped system losses other than temperature (inverter, wiring, soiling).
    temp_coeff_per_k:
        Power temperature coefficient ``gamma`` [1/K].
    noct_c:
        Nominal operating cell temperature [deg C] (800 W/m2, 20 deg C air).
    """
    g = np.asarray(irradiance_w_m2, dtype=float)
    if np.any(g < 0):
        raise ValueError("irradiance must be non-negative")
    factor = 1.0
    if temp_air_c is not None:
        t_cell = np.asarray(temp_air_c, dtype=float) + (noct_c - 20.0) / 800.0 * g
        factor = 1.0 + temp_coeff_per_k * (t_cell - 25.0)
    return np.clip(kwp * performance_ratio * (g / 1000.0) * factor, 0.0, kwp)


# --------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------
def read_nyiso_load_hourly(
    directory: str | Path, zone: str, start: dt.date, days: int = 7
) -> tuple[list[dt.datetime], FloatArray, int]:
    """Hourly mean zonal load from NYISO 5-minute actual-load files.

    The files contain mostly 5-minute readings plus occasional extra readings
    at irregular times and, rarely, a missing one. Each reading is held until
    the next one (zero-order hold) and the hourly value is the time-weighted
    mean over ``[h, h + 1 h)``. For an hour with twelve regular readings this
    equals their arithmetic mean.

    Returns
    -------
    (hours, load_mw, utc_offset_h)
        ``hours`` are local hour-beginning time stamps, ``load_mw`` the hourly
        means [MW], ``utc_offset_h`` the UTC offset (-5 for EST, -4 for EDT).

    Raises
    ------
    ValueError
        If the period mixes EST and EDT (daylight-saving change), if the
        first reading is not at the start of the period, or if any gap
        between readings exceeds 15 minutes.
    """
    directory = Path(directory)
    times: list[dt.datetime] = []
    values: list[float] = []
    labels: set[str] = set()
    for i in range(days):
        day = start + dt.timedelta(days=i)
        path = directory / f"{day:%Y%m%d}pal_{zone}.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["Name"] != zone or row["Load"].strip() == "":
                    continue
                times.append(dt.datetime.strptime(row["Time Stamp"], "%m/%d/%Y %H:%M:%S"))
                values.append(float(row["Load"]))
                labels.add(row["Time Zone"])
    if len(labels) != 1 or not labels <= set(UTC_OFFSET_H):
        raise ValueError(f"expected a single time-zone label EST or EDT, got {sorted(labels)}")
    order = np.argsort(np.array(times, dtype="datetime64[s]"), kind="stable")
    t0 = dt.datetime.combine(start, dt.time())
    sec = np.array([(times[k] - t0).total_seconds() for k in order])
    val = np.array([values[k] for k in order])
    if sec[0] != 0.0:
        raise ValueError("first load reading is not at the start of the period")
    end = days * 86400.0
    edges = np.append(sec, end)
    if np.max(np.diff(edges)) > 900.0:
        raise ValueError("gap of more than 15 minutes between load readings")

    n_hours = days * 24
    load = np.empty(n_hours)
    for h in range(n_hours):
        lo, hi = 3600.0 * h, 3600.0 * (h + 1)
        a = np.clip(edges[:-1], lo, hi)
        b = np.clip(edges[1:], lo, hi)
        load[h] = float(np.sum(val * (b - a)) / 3600.0)
    hours = [t0 + i * _HOUR for i in range(n_hours)]
    return hours, load, UTC_OFFSET_H[labels.pop()]


def read_nyiso_dam_lbmp(
    directory: str | Path, zone: str, start: dt.date, days: int = 7
) -> tuple[list[dt.datetime], FloatArray]:
    """Hourly day-ahead zonal LBMP [USD/MWh], indexed by local hour beginning."""
    directory = Path(directory)
    hours: list[dt.datetime] = []
    prices: list[float] = []
    for i in range(days):
        day = start + dt.timedelta(days=i)
        path = directory / f"{day:%Y%m%d}damlbmp_zone_{zone}.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["Name"] != zone:
                    continue
                hours.append(dt.datetime.strptime(row["Time Stamp"], "%m/%d/%Y %H:%M"))
                prices.append(float(row["LBMP ($/MWHr)"]))
    t0 = dt.datetime.combine(start, dt.time())
    if hours != [t0 + i * _HOUR for i in range(days * 24)]:
        raise ValueError("day-ahead price file does not contain exactly one row per hour")
    return hours, np.array(prices)


def read_open_meteo_hourly(directory: str | Path) -> dict[dt.datetime, tuple[float, float, float]]:
    """Read all Open-Meteo JSON responses in a directory.

    Returns a mapping ``UTC time stamp -> (shortwave_radiation [W/m2],
    wind_speed_100m [m/s], temperature_2m [deg C])``. The units and the UTC
    time base are checked against the metadata in each file.
    """
    out: dict[dt.datetime, tuple[float, float, float]] = {}
    for path in sorted(Path(directory).glob("*.json")):
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        units = doc["hourly_units"]
        if doc["utc_offset_seconds"] != 0:
            raise ValueError(f"{path.name}: weather data must be requested in UTC")
        if units["shortwave_radiation"] != "W/m\u00b2" or units["wind_speed_100m"] != "m/s":
            raise ValueError(f"{path.name}: unexpected units {units}")
        if units["temperature_2m"] != "\u00b0C":
            raise ValueError(f"{path.name}: unexpected temperature unit {units['temperature_2m']}")
        h = doc["hourly"]
        for stamp, g, v, temp in zip(
            h["time"], h["shortwave_radiation"], h["wind_speed_100m"], h["temperature_2m"]
        ):
            if g is None or v is None or temp is None:
                raise ValueError(f"{path.name}: missing value at {stamp}")
            out[dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M")] = (float(g), float(v), float(temp))
    if not out:
        raise FileNotFoundError(f"no Open-Meteo JSON files in {directory}")
    return out


# --------------------------------------------------------------------------
# one week of aligned data
# --------------------------------------------------------------------------
@dataclass
class RealWeek:
    """One week of aligned hourly data (all arrays have ``24 * days`` values).

    ``hours_local`` are local hour-beginning time stamps; every array element
    describes the interval ``[h, h + 1 h)``.
    """

    start: dt.date
    zone: str
    utc_offset_h: int
    hours_local: list[dt.datetime]
    zone_load_mw: FloatArray
    lbmp_usd_per_mwh: FloatArray
    ghi_w_m2: FloatArray
    wind_speed_100m_ms: FloatArray
    temp_air_c: FloatArray


def load_real_week(data_dir: str | Path, start: dt.date, zone: str = "CAPITL", days: int = 7) -> RealWeek:
    """Read and align load, price and weather for ``days`` days from ``start``.

    ``data_dir`` must contain ``nyiso_pal/``, ``nyiso_damlbmp/`` and
    ``open_meteo/`` as written by ``scripts/fetch_data.py``.
    """
    data_dir = Path(data_dir)
    hours, load_mw, offset = read_nyiso_load_hourly(data_dir / "nyiso_pal", zone, start, days)
    price_hours, lbmp = read_nyiso_dam_lbmp(data_dir / "nyiso_damlbmp", zone, start, days)
    if price_hours != hours:
        raise ValueError("load and price time stamps differ")
    weather = read_open_meteo_hourly(data_dir / "open_meteo")

    ghi, wind, temp = np.empty(len(hours)), np.empty(len(hours)), np.empty(len(hours))
    for i, h in enumerate(hours):
        utc = h - dt.timedelta(hours=offset)  # local = UTC + offset
        try:
            now, nxt = weather[utc], weather[utc + _HOUR]
        except KeyError as exc:
            raise ValueError(f"weather data missing for UTC {exc.args[0]}") from None
        ghi[i] = nxt[0]  # mean over (utc, utc + 1 h]
        wind[i] = 0.5 * (now[1] + nxt[1])
        temp[i] = 0.5 * (now[2] + nxt[2])
    return RealWeek(start, zone, offset, hours, load_mw, lbmp, ghi, wind, temp)


def site_from_real_week(
    week: RealWeek,
    *,
    load_scale_kw_per_mw: float,
    pv_kwp: float = 2500.0,
    wind_rated_kw: float = 1000.0,
    whp_rated_kw: float = 400.0,
    whp_heat_kw_th: float = 4000.0,
    whp_efficiency: float = 0.10,
    whp_om_cost: float = 0.008,
    price_adder_per_kwh: float = 0.04,
    demand_charge_per_kw_month: float = 15.0,
    export_limit_kw: float | None = 250.0,
) -> SiteData:
    """Turn a :class:`RealWeek` into a :class:`SiteData` for a hypothetical site.

    Measured inputs
        * load shape: ``load_kw = load_scale_kw_per_mw * zone_load_mw``;
        * energy price: ``import = LBMP / 1000 + price_adder_per_kwh``,
          ``export = LBMP / 1000`` [USD/kWh];
        * PV: :func:`pv_power_from_irradiance` on ERA5 global horizontal
          irradiance and air temperature;
        * wind: :func:`whpdispatch.wind_power_curve` on ERA5 100 m wind speed.

    Assumed inputs
        The load scale, all equipment sizes, the price adder, the demand
        charge (pro-rated by ``days / 30``), the export limit, and the WHP
        heat source, which is a constant ``whp_heat_kw_th`` (continuous
        process) converted with a constant efficiency. No emission factor is
        set, so emissions are not evaluated.
    """
    n = len(week.hours_local)
    price = week.lbmp_usd_per_mwh / 1000.0
    return SiteData(
        dt_h=1.0,
        load_kw=load_scale_kw_per_mw * week.zone_load_mw,
        pv_avail_kw=pv_power_from_irradiance(week.ghi_w_m2, pv_kwp, week.temp_air_c),
        wind_avail_kw=wind_power_curve(week.wind_speed_100m_ms, wind_rated_kw),
        whp_avail_kw=whp_available_power(np.full(n, whp_heat_kw_th), whp_efficiency, whp_rated_kw),
        import_price=price + price_adder_per_kwh,
        export_price=price,
        demand_charge=demand_charge_per_kw_month * (n / 24.0) / 30.0,
        export_limit_kw=export_limit_kw,
        whp_om_cost=whp_om_cost,
    )
