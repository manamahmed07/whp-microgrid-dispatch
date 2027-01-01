# whp-microgrid-dispatch

Least-cost operation of an industrial site that combines a waste-heat-to-power
(WHP) generator with solar PV, wind, a battery and a grid connection, written
as a linear programme and solved with HiGHS through SciPy.

## What it is for

Industrial sites with recoverable low-grade process heat can convert part of
it to electricity, for example with an organic Rankine cycle (ORC) unit.
Unlike PV and wind, that output follows the production schedule, so it is
available when the plant load is high. This package quantifies what that is
worth in operation:

- how much grid energy, peak demand charge and emissions a WHP unit removes
  from a site that already has PV, wind and a battery;
- what happens to PV/wind curtailment when a further generator is added
  behind an export-limited grid connection;
- how far an optimised dispatch improves on a simple self-consumption rule.

It is intended for energy engineers doing pre-feasibility and operating
studies who have (or can estimate) time series of load, renewable
availability and recoverable heat. It computes operating cost only; it is not
an investment or sizing optimiser, although the examples show how to sweep a
size parameter.

The package contains:

| Module | Content |
| --- | --- |
| `whpdispatch.lp` | LP formulation with sparse matrices, `solve_dispatch` |
| `whpdispatch.baseline` | rule-based dispatcher (`rule_based_dispatch`) for comparison |
| `whpdispatch.model` | `SiteData`, `BatterySpec`, `DispatchResult` (cost breakdown, peak, curtailment, self-sufficiency, battery cycles, emissions) |
| `whpdispatch.whp` | available WHP power from a heat profile; Carnot-based screening efficiency |
| `whpdispatch.profiles` | seeded synthetic load, PV, wind, process-heat, tariff and emission-factor profiles |
| `whpdispatch.realdata` | readers for NYISO load/price files and Open-Meteo (ERA5) weather, irradiance-to-PV model, site builder for the real-data case |
| `whpdispatch.scenarios` | no-DER / PV+wind / PV+wind+battery / +WHP comparison and table |
| `whpdispatch.cli` | `whp-dispatch` command |

## Install

Python 3.10 or newer, NumPy and SciPy.

```
git clone https://github.com/manamahmed07/whp-microgrid-dispatch.git
cd whp-microgrid-dispatch
pip install -e .            # library and the whp-dispatch command
pip install -e .[dev]       # plus pytest
pip install -e .[plot]      # plus matplotlib for the example plots
```

The tests and examples also run from a clone without installing
(`python -m pytest`, `python examples/scenario_comparison.py`).

Repository layout: `src/whpdispatch/` (package), `tests/`, `examples/`,
`data/` (small extract of public measured data, see `data/SOURCES.md`),
`scripts/fetch_data.py` (re-downloads that data).

## Quick start

### Python API

All numbers below are illustrative, not data from a real plant.

```python
import numpy as np
from whpdispatch import BatterySpec, SiteData, solve_dispatch, whp_available_power

# Six 2-hour steps of a hypothetical site (all numbers are illustrative).
heat_kw = np.array([800, 800, 3000, 3000, 3000, 800])   # recoverable heat [kW thermal]
site = SiteData(
    dt_h=2.0,
    load_kw=[300, 300, 900, 1000, 900, 400],
    pv_avail_kw=[0, 100, 600, 700, 200, 0],
    whp_avail_kw=whp_available_power(heat_kw, efficiency=0.10, rated_kw=250),
    import_price=[0.07, 0.07, 0.11, 0.11, 0.19, 0.11],   # currency/kWh
    export_price=0.03,
    demand_charge=3.0,                                    # currency per kW of peak import
)
battery = BatterySpec(energy_kwh=600, power_kw=200)       # 95 % one-way efficiencies, SoC 10-100 %

res = solve_dispatch(site, battery)

print(" step  load    pv   whp  charge  disch   soc  import")
for t in range(site.n_steps):
    print(f"{t + 1:5d}{site.load_kw[t]:6.0f}{res.pv_kw[t]:6.0f}{res.whp_kw[t]:6.0f}"
          f"{res.charge_kw[t]:8.1f}{res.discharge_kw[t]:7.1f}{res.soc_kwh[t]:6.0f}{res.grid_import_kw[t]:8.1f}")
print(f"total cost {res.total_cost:.2f} = energy {res.energy_cost:.2f} + demand {res.demand_cost:.2f}"
      f" + battery wear {res.degradation_cost:.2f} - export {res.export_revenue:.2f}")
print(f"peak import {res.peak_import_kw:.1f} kW, self-sufficiency {100 * res.self_sufficiency:.1f} %")
```

Output:

```
 step  load    pv   whp  charge  disch   soc  import
    1   300     0    80    93.8    0.0   478   313.8
    2   300   100    80    64.1    0.0   600   184.1
    3   900   600   250     0.0    0.0   600    50.0
    4  1000   700   250     0.0    0.0   600    50.0
    5   900   200   250     0.0  136.2   313   313.8
    6   400     0    80     0.0    6.2   300   313.8
total cost 1227.21 = energy 279.96 + demand 941.25 + battery wear 6.01 - export 0.00
peak import 313.8 kW, self-sufficiency 67.8 %
```

The battery charges in the two cheap steps, stays full through the midday PV
hours and discharges in the expensive step 5; the demand charge makes the
optimiser level the import at 313.8 kW in steps 1, 5 and 6.

### Command line

`whp-dispatch` builds a synthetic site from a seed and prints the scenario
table (`python -m whpdispatch` is equivalent and works without installing
when `src` is on `PYTHONPATH`).

```
whp-dispatch --days 7 --seed 1 --baseline
```

```
Synthetic site (seed 1): 7 d at 0.5 h steps, 336 steps; load energy 221.5 MWh
PV 2500 kWp, wind 1000 kW, WHP 400 kW, battery 2000 kWh / 1000 kW; demand charge 3.50 per kW for this horizon; export limit 250 kW

scenario             total cost    energy   demand export rev  peak kW import MWh RE curt MWh  WHP MWh self-suff %  cycles   CO2 t
----------------------------------------------------------------------------------------------------------------------------------
no DER                   32,253    24,834    7,419          0    2,120      221.5        0.00      0.0         0.0    0.00    89.2
PV+wind                  20,300    13,902    6,662        264    1,903      115.2        5.14      0.0        48.0    0.00    48.3
PV+wind+battery          17,878    12,615    5,136        137    1,467      110.8        2.50      0.0        50.0    6.58    45.1
PV+wind+battery+WHP      12,265     8,208    3,736        325    1,067       73.3        2.50     42.4        66.9    7.67    29.9

Full system, rule-based vs LP (same initial and final battery SoC):
scenario    total cost    energy   demand export rev  peak kW import MWh RE curt MWh  WHP MWh self-suff %  cycles   CO2 t
-------------------------------------------------------------------------------------------------------------------------
rule-based      14,570     8,991    5,262         85    1,503       73.7        3.83     35.5        66.7    3.15    30.7
LP optimum      12,219     8,154    3,736        325    1,067       72.6        2.50     42.4        67.2    8.07    29.5
LP saving over rule-based: 2,350 (16.1 %)
```

These figures describe one synthetic week of a hypothetical plant and say
nothing about any real site. Reading the table for this case: adding a 400 kW
WHP unit to the PV + wind + battery site lowers grid import from 110.8 to
73.3 MWh and the peak import by 400 kW, the rated output of the unit, which
is available during the weekday production shifts. PV/wind curtailment is
unchanged at 2.50 MWh: WHP adds supply, so it cannot reduce curtailment, and
in this case it does not increase it either because the optimiser turns the
WHP unit down (it has a small variable cost) before it curtails PV or wind.
Costs are in the currency of the price inputs and exclude investment.

Run `whp-dispatch --help` for the site, battery and tariff options and
`--dispatch-csv PATH` to write the optimal time series.

### Examples

```
python examples/scenario_comparison.py   # scenario table, WHP increment, LP vs rule-based, dispatch plot
python examples/whp_sizing_sweep.py      # operating cost and peak import versus WHP rated capacity
python examples/real_case.py             # measured load shape, prices and weather (see "Test with real data")
```

Output of the sizing sweep (synthetic data, seed 1):

```
 WHP kW  total cost   saving  saving/kW  peak kW  import MWh  RE curt MWh  WHP MWh  WHP CF %   CO2 t
----------------------------------------------------------------------------------------------------
      0      17,878        0          -    1,467       110.8         2.50      0.0         -    45.1
    100      16,203    1,675      16.75    1,367        97.3         2.50     14.8      87.9    39.7
    200      14,732    3,146      15.73    1,267        87.2         2.50     26.1      77.6    35.6
    300      13,426    4,452      14.84    1,167        79.4         2.50     34.9      69.1    32.4
    400      12,265    5,613      14.03    1,067        73.3         2.50     42.4      63.1    29.9
    500      11,646    6,232      12.46    1,013        70.1         2.50     46.2      55.0    28.6
    600      11,646    6,232      10.39    1,013        70.1         2.50     46.2      45.9    28.6
```

The saving stops growing at 500 kW because the synthetic heat profile
(5000 kW thermal at 10 % efficiency) cannot drive more than 500 kW electric.
Plots are written to `examples/output/` when matplotlib is available.

## Optimisation model

Time steps `t = 1..T` of length `dt` hours. Power values are step averages in
kW at the AC side; energy in kWh.

### Inputs

| Symbol | Meaning | Unit |
| --- | --- | --- |
| `L_t` | site load | kW |
| `PV_t`, `W_t` | available PV and wind power | kW |
| `H_t` | available WHP electric output, `min(eta_whp * Q_t, P_rated)` for recoverable heat `Q_t` | kW |
| `h_min` | WHP minimum stable output (optional) | kW |
| `p_imp_t`, `p_exp_t` | import and export energy price | currency/kWh |
| `k_dem` | demand charge on the peak import of the horizon | currency/kW |
| `G_imp_max`, `G_exp_max` | grid import / export limits (optional) | kW |
| `ef_t`, `k_c` | grid emission factor (optional), carbon price (default 0) | kg/kWh, currency/kg |
| `k_om` | WHP variable operating cost | currency/kWh |
| `E_cap`, `P_ch`, `P_dis` | battery energy capacity, charge and discharge power limits | kWh, kW |
| `eta_ch`, `eta_dis`, `sigma` | charge / discharge efficiency, self-discharge per hour | - , 1/h |
| `E_min`, `E_max` | stored-energy limits (`soc_min * E_cap`, `soc_max * E_cap`) | kWh |
| `k_deg` | battery throughput (degradation) cost | currency/kWh |

### Variables (all non-negative)

`g_imp_t` grid import, `g_exp_t` grid export, `pv_t` PV used, `w_t` wind
used, `h_t` WHP output, `c_t` battery charge, `d_t` battery discharge (kW);
`E_t` stored energy at the end of step `t` (kWh); `P` peak import (kW); `E_0`
initial stored energy (kWh, fixed unless `initial_soc=None`). The LP has
`8T + 2` variables.

### Objective

```
minimise   sum_t dt * [ (p_imp_t + k_c * ef_t) * g_imp_t  -  p_exp_t * g_exp_t
                        + k_om * h_t  +  k_deg * (c_t + d_t) ]
           + k_dem * P
```

### Constraints

```
g_imp_t - g_exp_t + pv_t + w_t + h_t + d_t - c_t = L_t                   power balance, every t
E_t = rho * E_{t-1} + eta_ch * dt * c_t - (dt / eta_dis) * d_t           SoC dynamics, rho = (1 - sigma)^dt
g_imp_t <= P                                                             peak definition, every t
E_T = E_0   (cyclic)   |   E_T = E_term   (fixed)   |   none   (free)    terminal condition

0 <= pv_t <= PV_t          0 <= w_t <= W_t
h_lo_t <= h_t <= h_hi_t    with (h_lo_t, h_hi_t) = (h_min, H_t) if H_t >= h_min, else (0, 0)
0 <= c_t <= P_ch           0 <= d_t <= P_dis           E_min <= E_t <= E_max
0 <= g_imp_t <= G_imp_max  0 <= g_exp_t <= G_exp_max
```

Curtailment is implied: `PV_t - pv_t` and `W_t - w_t`. The throughput cost
`k_deg > 0` makes simultaneous charging and discharging strictly more
expensive than doing neither, so it does not occur in an optimal solution as
long as prices are non-negative and there is no must-run surplus that has to
be dissipated.

`solve_dispatch` builds the constraint matrices as `scipy.sparse` matrices
and calls `scipy.optimize.linprog(method="highs")`. After the solve, import
and export are netted within each step (they can only be simultaneously
non-zero when import and export price are equal, where netting is
cost-neutral), and all reported costs are recomputed from the dispatch
arrays rather than read from the solver.

### Rule-based baseline

`rule_based_dispatch` applies fixed rules step by step without foresight:
serve the load from WHP minimum output, PV, wind, then load-following WHP;
discharge the battery for any remaining load and import the rest; charge the
battery from surplus PV/wind, export what the limit allows, curtail the
remainder. It ignores prices and the demand charge. `compare_with_baseline`
solves the LP with the same initial SoC and the terminal SoC fixed to the
value the rules end at, so the two costs are comparable.

### Reported indicators

`DispatchResult` provides `total_cost` and its components (`energy_cost`,
`export_revenue`, `demand_cost`, `degradation_cost`, `whp_om_cost`,
`carbon_cost`), `peak_import_kw`, `curtailment_kwh` (PV + wind),
`whp_unused_kwh`, `self_sufficiency` (`1 - import energy / load energy`),
`battery_cycles` (energy drawn from storage divided by nameplate energy),
`emissions_kg` (`sum ef_t * g_imp_t * dt`, no credit for exports), the
residual checks `power_balance_residual()` and `soc_residual()`, and
`write_csv()`.

## Validation

`python -m pytest` runs 82 tests in a few seconds (70 on hand-solvable and
synthetic cases, 12 on the measured data described in the next section). The tests that compare the
LP with independently derived results are:

| Case | Closed form / reference | Test |
| --- | --- | --- |
| No battery, no export, no demand charge | `g_imp_t = max(L_t - PV_t - W_t - H_t, 0)`, cost `= sum p_t * g_imp_t * dt` (absolute tolerance 1e-7 kW) | `test_closed_form.py::test_no_battery_import_equals_positive_residual_load` |
| Two-period arbitrage, zero load, export at the import price | profit `= E * (p_high * eta_dis - p_low / eta_ch)` with `E = min(E_max - E_min, P_ch * dt * eta_ch, P_dis * dt / eta_dis)`; power-limited, energy-limited and `dt = 0.5 h` variants | `test_two_period_arbitrage_profit` |
| Same with throughput cost `k` | margin reduced by `k * (1/eta_ch + eta_dis)` per stored kWh | `test_two_period_arbitrage_with_throughput_cost` |
| Arbitrage with negative margin | battery idle, cost 0 | `test_battery_idle_when_arbitrage_margin_negative` |
| Peak shaving, flat price, load spike, power-limited battery | peak `= spike - P_dis` | `test_peak_shaving_power_limited` |
| Peak shaving, energy-limited battery, spike of 1, 2 or 3 steps | peak `= spike - (E_max - E_min) * eta_dis / (spike duration)` | `test_peak_shaving_energy_limited` |
| Peak shaving, lossless battery with ample power and energy | import flat at the mean load (108.33 kW for the test case) | `test_peak_shaving_unconstrained_lossless_battery_flattens_to_mean` |
| Flat price, no demand charge | battery not used | `test_no_peak_shaving_without_demand_charge` |
| Self-discharge, one step, cyclic | charge `= (1 - rho) * E_0 / (eta_ch * dt)` | `test_self_discharge_make_up_charge` |
| Two-step site with export limit, demand charge and carbon price | every cost component and indicator written out by hand | `test_profiles_and_inputs.py::test_result_indicators_on_hand_case` |
| Brute force, `T = 3`, battery actions on a 0.1 kW grid (801 x 801 points), four tariff/limit variants | exhaustive minimum is never below the LP and is within the grid-resolution bound above it (observed gaps 0.006 to 0.091 currency units on costs of 36 to 182) | `test_optimality.py::test_brute_force_agrees_with_lp` |

Consistency and optimality properties checked on synthetic weeks
(`test_feasibility.py`, `test_optimality.py`):

- power-balance residual and SoC-recursion residual below 1e-6 at every step;
  SoC, power, availability and grid limits respected; cyclic and fixed
  terminal conditions met;
- no simultaneous charge and discharge, and no simultaneous import and
  export, in the optimal solution (tolerance 1e-6 kW);
- recomputed total cost equals the solver objective;
- LP cost is not above the rule-based cost for six seeds with a battery and
  three without (the rule-based dispatch is a feasible point of the LP it is
  compared with), and the two coincide when there is nothing to optimise
  (flat price, no demand charge, no battery);
- adding PV+wind, then a battery, then WHP never increases the optimal cost
  (five seeds), and cost is non-increasing in WHP rated capacity;
- infeasible inputs (import limit below the residual load; must-run WHP
  surplus with no sink) raise `InfeasibleDispatchError`.

The synthetic generators are tested for reproducibility, physical bounds,
the wind power-curve break points, and the mean and coefficient of variation
of the Weibull wind-speed series.

## Test with real data

`examples/real_case.py` and `tests/test_real_data.py` run the model on public
measured data for one summer week (2025-07-14 to 2025-07-20) and one winter
week (2025-01-13 to 2025-01-19). The files are stored in `data/` (about
0.26 MB), were downloaded on 2026-12-31 and can be re-created with
`python scripts/fetch_data.py`. Publishers, exact URLs and terms of use are
listed in `data/SOURCES.md`.

### What is measured and what is assumed

| Input | Status | Source / value |
| --- | --- | --- |
| Load shape | measured | NYISO real-time actual load, zone CAPITL (Capital region, NY), 5-minute readings, time-weighted hourly means |
| Energy price shape | measured | NYISO day-ahead zonal LBMP, zone CAPITL, hourly, USD/MWh |
| Irradiance, wind speed, air temperature | reanalysis of observations | ERA5 via the Open-Meteo archive API, grid cell at Albany, NY: global horizontal irradiance, 100 m wind speed, 2 m temperature, hourly |
| Site load level | assumed | zonal load multiplied by 0.8820 kW per MW so that its maximum over both weeks (2,267.5 MW) becomes a 2,000 kW site peak |
| Equipment sizes | assumed | PV 2,500 kWp, wind 1,000 kW, battery 2,000 kWh / 1,000 kW (95 % one-way efficiencies, SoC 10-100 %), WHP 400 kW |
| PV and wind conversion | model | `pv_power_from_irradiance` (performance ratio 0.85, NOCT cell-temperature correction, irradiance taken as in-plane) and `wind_power_curve` (cut-in 3, rated 12, cut-out 25 m/s) |
| WHP heat source | assumed | constant 4,000 kW thermal (continuous process), 10 % conversion efficiency, variable O&M 0.008 USD/kWh |
| Tariff | partly assumed | import price = LBMP + 0.04 USD/kWh adder, export price = LBMP, demand charge 15 USD/kW-month pro-rated to 3.50 USD/kW for the week, export limit 250 kW |
| Emission factor | not used | no measured emission factor was obtained, so CO2 is not reported for this case |

The result is a hypothetical site exposed to real price and weather
variability. It is not a model of an existing plant: a zonal load is a
regional aggregate and is smoother than the load of a single factory, and a
wholesale day-ahead price plus a flat adder is not a retail tariff.

### Units and time alignment

- NYISO time stamps are local prevailing time. The load files label every
  row EST or EDT; the summer week is EDT (UTC-4) and the winter week EST
  (UTC-5), with no daylight-saving change inside either week.
- The load files contain 4,160 readings for 336 hours: mostly 5-minute
  values, 131 extra readings at irregular times, and 3 hours with 11 regular
  readings. Each reading is held until the next one and averaged over the
  hour; for an hour with twelve regular readings this equals their mean
  (checked in `test_hourly_load_is_mean_of_five_minute_readings`).
- Prices are converted from USD/MWh to USD/kWh.
- Weather is requested in UTC, because the Open-Meteo API applies a single
  fixed offset to a response and ignores daylight-saving time. Radiation is
  the mean of the hour preceding its time stamp and is assigned to that
  interval; wind speed and temperature are instantaneous and are averaged
  over the two ends of each hour.
- `test_solar_data_is_aligned_with_local_time` checks the result against the
  sun: on all 14 days the first and last hours with non-zero irradiance are
  05:00 and 20:00 local in July and 07:00 and 16:00 in January, which matches
  sunrise and sunset at Albany, and the daily maximum falls in the hours
  around solar noon. A one-hour error in the conversion would fail this test.

### Results

Output of `python examples/real_case.py` (costs in USD per week):

```
Real-data case: NYISO zone CAPITL load shape and day-ahead prices, ERA5 weather at Albany, NY
Load scaling: zonal peak over both weeks 2,267.5 MW -> site peak 2,000 kW (0.8820 kW per MW)

Measured input data, hourly, local time (hour beginning):
  week    dates                     UTC          zone load MW        DAM LBMP USD/MWh  GHI max  wind 100m        temp C
                                             min / mean / max        min / mean / max     W/m2   mean m/s     min / max
  summer  2025-07-14 .. 2025-07-20   -4 1,009 / 1,637 / 2,267     36.0 / 85.2 / 366.0      938       3.95   14.4 / 34.0
  winter  2025-01-13 .. 2025-01-19   -5 1,180 / 1,495 / 1,819    66.0 / 131.5 / 345.7      441       5.87    -7.8 / 4.7

=== summer week, 2025-07-14 to 2025-07-20 (168 hourly steps) ===
site load 242.6 MWh (peak 2,000 kW); PV available 82.2 MWh (capacity factor 19.6 %); wind available 9.3 MWh (capacity factor 5.5 %); WHP available 67.2 MWh
import price 0.076 / 0.125 / 0.406 USD/kWh (min / mean / max); demand charge 3.50 USD/kW for the week

scenario             total cost    energy   demand export rev  peak kW import MWh RE curt MWh  WHP MWh self-suff %  cycles   CO2 t
----------------------------------------------------------------------------------------------------------------------------------
no DER                   39,253    32,253    7,000          0    2,000      242.6        0.00      0.0         0.0    0.00       -
PV+wind                  27,453    21,113    6,571        230    1,877      158.6        3.69      0.0        34.6    0.00       -
PV+wind+battery          24,954    19,845    5,013        144    1,432      155.3        0.36      0.0        36.0    6.02       -
PV+wind+battery+WHP      16,298    12,284    3,613        337    1,032       95.6        0.36     62.1        60.6    6.02       -
WHP increment: grid import 155.3 -> 95.6 MWh, peak import 1,432 -> 1,032 kW, PV+wind curtailment 0.36 -> 0.36 MWh, cost 24,954 -> 16,298 USD
Full system, rule-based 18,929 USD vs LP 16,210 USD (same initial and final SoC): LP saving 2,719 USD (14.4 %)

=== winter week, 2025-01-13 to 2025-01-19 (168 hourly steps) ===
site load 221.5 MWh (peak 1,605 kW); PV available 27.3 MWh (capacity factor 6.5 %); wind available 25.8 MWh (capacity factor 15.4 %); WHP available 67.2 MWh
import price 0.106 / 0.171 / 0.386 USD/kWh (min / mean / max); demand charge 3.50 USD/kW for the week

scenario             total cost    energy   demand export rev  peak kW import MWh RE curt MWh  WHP MWh self-suff %  cycles   CO2 t
----------------------------------------------------------------------------------------------------------------------------------
no DER                   43,931    38,315    5,617          0    1,605      221.5        0.00      0.0         0.0    0.00       -
PV+wind                  34,891    29,479    5,417          5    1,548      168.4        0.00      0.0        23.9    0.00       -
PV+wind+battery          33,043    28,390    4,346          0    1,242      169.9        0.00      0.0        23.3    7.64       -
PV+wind+battery+WHP      20,701    16,999    2,946         80      842      103.0        0.00     67.2        53.5    7.43       -
WHP increment: grid import 169.9 -> 103.0 MWh, peak import 1,242 -> 842 kW, PV+wind curtailment 0.00 -> 0.00 MWh, cost 33,043 -> 20,701 USD
Full system, rule-based 22,731 USD vs LP 20,484 USD (same initial and final SoC): LP saving 2,246 USD (9.9 %)
```

What these runs show, for this assumed site only:

- In the winter week PV and wind together supply 24 % of the load, and the
  battery adds little energy (self-sufficiency 23.9 % to 23.3 %; it is used
  for price arbitrage and peak shaving, and its losses slightly raise the
  import). The constant 400 kW of WHP supplies 67.2 MWh, more than PV and
  wind combined (53.1 MWh available), and lowers the weekly operating cost
  from 33,043 to 20,701 USD.
- In both weeks the peak import falls by exactly 400 kW when WHP is added
  (1,432 to 1,032 kW and 1,242 to 842 kW). This follows from the assumption
  of constant heat availability; a heat source that follows production would
  give a smaller and less certain reduction.
- In the summer week the WHP unit is turned down for 5.1 MWh (62.1 of 67.2
  MWh used) in hours when PV already covers the load and the 250 kW export
  limit binds. PV/wind curtailment is not changed by adding WHP (0.36 MWh in
  both cases).
- The rule-based dispatcher costs 14.4 % (summer) and 9.9 % (winter) more
  than the LP for the full system.

The tests pin the total cost and peak import of all eight scenario results,
check the no-DER cost against `sum(price * load) * dt + demand charge * peak`
computed directly from the data, and repeat the balance, SoC and
LP-versus-rule-based checks on these cases.

## Limitations

- **Linear model, perfect foresight.** The LP sees the whole horizon. Real
  operation works with forecasts, so the LP cost is a lower bound on what a
  forecast-driven controller can reach with the same assets. The gap between
  the LP and the rule-based dispatcher brackets that range; it is not a
  prediction of achievable savings.
- **No unit commitment.** The WHP minimum stable output is a continuous
  bound: the unit is treated as off when the available output is below the
  minimum and as must-run otherwise. Start-up cost, minimum up/down time,
  ramp limits and the choice to stay off would need integer variables.
- **WHP is an availability profile.** Conversion efficiency is constant;
  part-load efficiency, heat-source and ambient temperature dependence,
  parasitic loads and the thermal dynamics of the heat-recovery loop are not
  modelled. `fraction_of_carnot_efficiency` is a screening estimate whose
  second-law fraction is a user assumption. The effect of heat extraction on
  the host process is outside the model.
- **Battery.** Constant efficiencies and power limits, no SoC- or
  temperature-dependent behaviour, linear throughput cost instead of a cycle-
  or calendar-ageing model.
- **Simultaneous charge/discharge.** Excluded by cost, not by a constraint.
  The LP charges and discharges in the same step to dissipate energy when
  that pays or is unavoidable: with an import price `p < 0` such that
  `|p| * (1 - eta_ch * eta_dis) > k_deg * (1 + eta_ch * eta_dis)`, or with a
  must-run WHP surplus that can be neither exported nor stored. Check
  `min(charge_kw, discharge_kw)` in such studies.
- **Demand charge.** One peak for the whole horizon, measured on the model
  time step. For horizons that are not one billing period, pro-rate the
  tariff value yourself (`synthetic_site` uses `days / 30`), and note that a
  step longer than the utility's metering interval underestimates the peak.
  Ratchets, time-of-use demand windows and several billing periods in one
  horizon are not implemented.
- **Non-unique splits.** PV and wind both have zero marginal cost, so only
  their combined curtailment is meaningful. With `whp_om_cost = 0` the split
  between WHP and PV/wind use is also not unique.
- **Electrical network.** Single-bus power balance: no voltage, reactive
  power, losses or protection constraints, and no reserve or islanding
  requirements.
- **Operating cost only.** No investment, fixed O&M, taxes or incentives.
  Export revenue is a simple energy price.
- **Emissions.** Grid-import emissions only, with no credit for exports and
  no life-cycle emissions of the equipment.
- **Real-data case.** Measured load shape, prices and weather are combined
  with an assumed site (see the table in "Test with real data"). Global
  horizontal irradiance is used as in-plane irradiance (horizontal array),
  the ERA5 wind speed is a 0.25 degree grid-cell value with no air-density or
  wake correction, and two weeks are not a year: the results illustrate the
  method and are not a yield or savings assessment.
- **Synthetic data.** The profile generators produce plausible shapes for
  testing and demonstration. They are not calibrated to any plant, climate
  or tariff. The PV model is a half-sine with random attenuation, not a
  solar-position or irradiance model.

## References

1. Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex
   method," *Mathematical Programming Computation*, vol. 10, pp. 119-142,
   2018. (HiGHS solver.)
2. P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific
   computing in Python," *Nature Methods*, vol. 17, pp. 261-272, 2020.
3. C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585,
   pp. 357-362, 2020.
4. A. Parisio, E. Rikos and L. Glielmo, "A model predictive control approach
   to microgrid operation optimization," *IEEE Transactions on Control
   Systems Technology*, vol. 22, no. 5, pp. 1813-1827, 2014. (Microgrid
   dispatch formulated as a mathematical programme.)
5. S. Quoilin, M. Van Den Broek, S. Declaye, P. Dewallef and V. Lemort,
   "Techno-economic survey of Organic Rankine Cycle (ORC) systems,"
   *Renewable and Sustainable Energy Reviews*, vol. 22, pp. 168-186, 2013.
6. J. F. Manwell, J. G. McGowan and A. L. Rogers, *Wind Energy Explained:
   Theory, Design and Application*, 2nd ed., Wiley, 2009. (Weibull wind-speed
   statistics and turbine power curves.)

7. H. Hersbach et al., "The ERA5 global reanalysis," *Quarterly Journal of
   the Royal Meteorological Society*, vol. 146, pp. 1999-2049, 2020.
8. P. Zippenfenig, "Open-Meteo.com Weather API" [computer software], Zenodo,
   2023. https://doi.org/10.5281/ZENODO.7970649

Data: New York Independent System Operator (NYISO) public market data, and
weather data by Open-Meteo.com (ERA5, Copernicus Climate Change Service);
see `data/SOURCES.md`.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
