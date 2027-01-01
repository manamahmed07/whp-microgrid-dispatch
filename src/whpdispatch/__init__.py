"""Least-cost dispatch of an industrial microgrid with waste-heat-to-power.

Public API
----------
* :class:`SiteData`, :class:`BatterySpec`, :class:`DispatchResult`
* :func:`solve_dispatch` - linear-programming optimum (HiGHS via SciPy)
* :func:`rule_based_dispatch` - greedy self-consumption baseline
* :func:`compare_scenarios`, :func:`compare_with_baseline`,
  :func:`format_scenario_table`
* :func:`synthetic_site` and the individual synthetic profile generators
* :func:`whp_available_power`, :func:`carnot_efficiency`,
  :func:`fraction_of_carnot_efficiency`
* :func:`load_real_week`, :func:`site_from_real_week`,
  :func:`pv_power_from_irradiance` - cases built from public measured data
"""

from .baseline import rule_based_dispatch
from .lp import LinearProgram, build_lp, solve_dispatch
from .model import BatterySpec, DispatchResult, InfeasibleDispatchError, SiteData
from .profiles import (
    emission_factor_profile,
    industrial_load_profile,
    process_heat_profile,
    pv_profile,
    synthetic_site,
    tou_import_price,
    wind_power_curve,
    wind_speed_series,
)
from .realdata import RealWeek, load_real_week, pv_power_from_irradiance, site_from_real_week
from .scenarios import (
    SCENARIO_NAMES,
    compare_scenarios,
    compare_with_baseline,
    format_scenario_table,
    scenario_rows,
)
from .whp import carnot_efficiency, fraction_of_carnot_efficiency, whp_available_power

__version__ = "0.1.0"

__all__ = [
    "BatterySpec",
    "DispatchResult",
    "InfeasibleDispatchError",
    "LinearProgram",
    "RealWeek",
    "SCENARIO_NAMES",
    "SiteData",
    "build_lp",
    "carnot_efficiency",
    "compare_scenarios",
    "compare_with_baseline",
    "emission_factor_profile",
    "format_scenario_table",
    "fraction_of_carnot_efficiency",
    "industrial_load_profile",
    "load_real_week",
    "process_heat_profile",
    "pv_power_from_irradiance",
    "pv_profile",
    "rule_based_dispatch",
    "scenario_rows",
    "site_from_real_week",
    "solve_dispatch",
    "synthetic_site",
    "tou_import_price",
    "whp_available_power",
    "wind_power_curve",
    "wind_speed_series",
]
