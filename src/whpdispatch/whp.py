"""Waste-heat-to-power (WHP) availability from a process-heat profile.

These helpers turn a recoverable heat-flow profile into the available
electric output that the dispatch model takes as input. They are screening
relations, not a cycle model: part-load efficiency, ambient dependence and
start-up behaviour of a real organic Rankine cycle (ORC) unit are not
represented.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .model import FloatArray


def carnot_efficiency(t_hot_c: float, t_cold_c: float) -> float:
    """Carnot efficiency between two reservoir temperatures.

    ``eta_C = 1 - T_cold / T_hot`` with temperatures in kelvin.

    Parameters
    ----------
    t_hot_c, t_cold_c:
        Heat-source and heat-sink temperatures [deg C].
    """
    t_hot = t_hot_c + 273.15
    t_cold = t_cold_c + 273.15
    if t_cold <= 0 or t_hot <= t_cold:
        raise ValueError("need T_hot > T_cold > 0 K")
    return 1.0 - t_cold / t_hot


def fraction_of_carnot_efficiency(
    t_hot_c: float, t_cold_c: float, second_law_fraction: float = 0.45
) -> float:
    """Screening estimate of heat-to-electricity efficiency.

    ``eta = f * (1 - T_cold / T_hot)`` where ``f`` is the assumed ratio of
    real to Carnot efficiency. ``f`` is an input assumption, not a property
    computed here; obtain it from vendor data or a cycle model for the
    working fluid and temperatures of interest.
    """
    if not 0.0 < second_law_fraction <= 1.0:
        raise ValueError("second_law_fraction must be in (0, 1]")
    return second_law_fraction * carnot_efficiency(t_hot_c, t_cold_c)


def whp_available_power(
    heat_kw: ArrayLike, efficiency: float, rated_kw: float
) -> FloatArray:
    """Available WHP electric output from recoverable heat.

    ``P_avail_t = min(eta * Q_t, P_rated)``

    Parameters
    ----------
    heat_kw:
        Recoverable process heat flow per step [kW thermal].
    efficiency:
        Net heat-to-electricity conversion efficiency (0..1), constant.
    rated_kw:
        Rated net electric output of the unit [kW].

    Returns
    -------
    numpy.ndarray
        Available electric power per step [kW]. Minimum stable output is not
        applied here; pass it to :class:`whpdispatch.SiteData` as
        ``whp_min_kw``.
    """
    if not 0.0 <= efficiency <= 1.0:
        raise ValueError("efficiency must be in [0, 1]")
    if rated_kw < 0:
        raise ValueError("rated_kw must be non-negative")
    q = np.asarray(heat_kw, dtype=float)
    if np.any(q < 0):
        raise ValueError("heat_kw must be non-negative")
    return np.minimum(efficiency * q, rated_kw)
