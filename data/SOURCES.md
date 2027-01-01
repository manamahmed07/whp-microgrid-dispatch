# Data sources

All files in this directory were downloaded from public sources on
**2026-12-31** with `scripts/fetch_data.py`. Nothing here was generated,
interpolated or edited by hand. Total size is about 0.26 MB.

Study periods (Monday to Sunday, local dates):

| Week | Dates | Local time |
| --- | --- | --- |
| summer | 2025-07-14 to 2025-07-20 | EDT (UTC-4) |
| winter | 2025-01-13 to 2025-01-19 | EST (UTC-5) |

Location: NYISO load zone CAPITL (Capital, zone F, PTID 61757); weather at
Albany, NY (requested 42.65 N, 73.75 W; ERA5 grid cell returned by the API:
42.75 N, 73.75 W).

## 1. NYISO real-time actual load - `nyiso_pal/`

- Publisher: New York Independent System Operator (NYISO), public market and
  operational data (`mis.nyiso.com/public`).
- Dataset: real-time actual load by zone ("pal"), nominally 5-minute
  readings, MW. Columns: `Time Stamp` (local prevailing time), `Time Zone`
  (EST/EDT), `Name` (zone), `PTID`, `Load`.
- URLs downloaded (monthly archives of daily CSV files):
  - http://mis.nyiso.com/public/csv/pal/20250101pal_csv.zip
  - http://mis.nyiso.com/public/csv/pal/20250701pal_csv.zip
- Files kept: `YYYYMMDDpal_CAPITL.csv` for the 14 study days.
- Changes made: each daily CSV was reduced to its header line and the rows of
  zone CAPITL. The kept lines are byte-identical to the source. The zip
  archives and the other zones are not stored.
- Note: the per-day URLs of the form
  `http://mis.nyiso.com/public/csv/pal/YYYYMMDDpal.csv` returned HTTP 404 for
  these dates on the retrieval date; the monthly archives were used instead.
- Data characteristics observed: 4160 readings for 336 hours; 131 readings
  are at irregular times between the 5-minute marks, and 3 hours have 11
  instead of 12 regular readings. `whpdispatch.realdata` therefore uses a
  time-weighted hourly mean.

## 2. NYISO day-ahead zonal LBMP - `nyiso_damlbmp/`

- Publisher: NYISO, as above.
- Dataset: day-ahead market locational based marginal price by zone
  ("damlbmp_zone"), hourly, USD/MWh. Columns: `Time Stamp` (local prevailing
  time, hour beginning), `Name`, `PTID`, `LBMP ($/MWHr)`,
  `Marginal Cost Losses ($/MWHr)`, `Marginal Cost Congestion ($/MWHr)`.
- URLs downloaded:
  - http://mis.nyiso.com/public/csv/damlbmp/20250101damlbmp_zone_csv.zip
  - http://mis.nyiso.com/public/csv/damlbmp/20250701damlbmp_zone_csv.zip
- Files kept: `YYYYMMDDdamlbmp_zone_CAPITL.csv` for the 14 study days.
- Changes made: header line plus the 24 rows of zone CAPITL per day, lines
  byte-identical to the source.

### Terms of use for the NYISO files

NYISO does not publish these files under an open-data licence. The NYISO
Legal Notice (https://www.nyiso.com/legal-notice, read on 2026-12-31) states
that the materials are provided "as is" without warranty and that access to
the web site does not confer any licence or ownership interest in its form or
content. The extract stored here is a small factual subset (one zone, two
weeks) kept so that the tests run offline. Anyone publishing or reusing it
should check the current NYISO terms; if redistribution is not wanted, delete
`data/nyiso_pal/` and `data/nyiso_damlbmp/` and let users recreate them with
`scripts/fetch_data.py` (the real-data tests are skipped when `data/nyiso_pal`
is absent).

## 3. ERA5 reanalysis weather via Open-Meteo - `open_meteo/`

- Publisher: Open-Meteo (https://open-meteo.com/), Historical Weather API.
  Underlying data: ERA5 reanalysis, produced by ECMWF for the Copernicus
  Climate Change Service (C3S).
- Variables (hourly, requested in UTC with `models=era5`):
  `shortwave_radiation` (W/m2, mean of the preceding hour; global horizontal
  irradiance), `wind_speed_100m` (m/s, instantaneous), `temperature_2m`
  (deg C, instantaneous).
- URLs downloaded:
  - https://archive-api.open-meteo.com/v1/archive?latitude=42.65&longitude=-73.75&start_date=2025-07-14&end_date=2025-07-21&hourly=shortwave_radiation,wind_speed_100m,temperature_2m&wind_speed_unit=ms&timezone=GMT&models=era5
  - https://archive-api.open-meteo.com/v1/archive?latitude=42.65&longitude=-73.75&start_date=2025-01-13&end_date=2025-01-20&hourly=shortwave_radiation,wind_speed_100m,temperature_2m&wind_speed_unit=ms&timezone=GMT&models=era5
- Files kept: `era5_albany_<start>_<end>.json`, the API responses unchanged.
  One extra day is included because the local week extends into the next UTC
  day.
- Why UTC: the API applies one fixed UTC offset, resolved at request time, to
  the whole response and ignores daylight-saving changes inside the requested
  range. Requesting `timezone=America/New_York` in December for a July week
  would therefore label the data with UTC-5 instead of UTC-4. The files are
  in UTC and the conversion to local time uses the EST/EDT label of the NYISO
  load files.
- Licence: Open-Meteo API data are offered under Creative Commons Attribution
  4.0 International (CC BY 4.0), https://open-meteo.com/en/licence . The free
  API is for non-commercial use (https://open-meteo.com/en/terms). ERA5 is
  provided by C3S under the Copernicus licence linked from the Open-Meteo
  licence page.
- Attribution: Weather data by Open-Meteo.com (https://open-meteo.com/).
  Contains modified Copernicus Climate Change Service information (ERA5).
- Citations:
  - Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software].
    Zenodo. https://doi.org/10.5281/ZENODO.7970649
  - Hersbach, H., et al. (2020). The ERA5 global reanalysis. Quarterly
    Journal of the Royal Meteorological Society, 146, 1999-2049.

## Reproducing the download

```
python scripts/fetch_data.py
```

The script needs network access and only the Python standard library. NYISO
may revise posted data, so a later download can differ from the committed
files; the regression values in `tests/test_real_data.py` refer to the
committed files.
