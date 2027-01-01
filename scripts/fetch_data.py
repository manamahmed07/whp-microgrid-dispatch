"""Download the public data used by the real-data test case.

Run from the repository root (needs network access, standard library only):

    python scripts/fetch_data.py

What it does
------------
* NYISO real-time actual load (5-minute, by zone) and day-ahead zonal LBMP
  (hourly) are published as monthly zip archives of daily CSV files. The
  script downloads the archives for the months that contain the two study
  weeks, reads the daily members it needs, keeps the header line and the
  rows of one zone (lines are copied unchanged), and writes one small CSV
  per day to ``data/nyiso_pal/`` and ``data/nyiso_damlbmp/``.
* Open-Meteo historical weather API (ERA5 reanalysis): hourly shortwave
  radiation, 100 m wind speed and 2 m temperature for one location, requested
  in UTC. The JSON responses are stored unchanged in ``data/open_meteo/``.

The zip archives themselves are not kept. See ``data/SOURCES.md`` for
publishers, URLs and terms of use. The committed files were retrieved on
2026-12-31; NYISO occasionally revises posted data, so a later download may
differ slightly.
"""

from __future__ import annotations

import datetime as dt
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

ZONE = "CAPITL"  # NYISO load zone F (Capital), contains Albany, NY
LATITUDE, LONGITUDE = 42.65, -73.75  # Albany, NY

#: Study weeks, Monday to Sunday (local dates, inclusive).
WEEKS = {
    "summer": (dt.date(2025, 7, 14), dt.date(2025, 7, 20)),
    "winter": (dt.date(2025, 1, 13), dt.date(2025, 1, 19)),
}

NYISO_PAL_ZIP = "http://mis.nyiso.com/public/csv/pal/{month}01pal_csv.zip"
NYISO_DAM_ZIP = "http://mis.nyiso.com/public/csv/damlbmp/{month}01damlbmp_zone_csv.zip"
OPEN_METEO = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
    "&hourly=shortwave_radiation,wind_speed_100m,temperature_2m"
    "&wind_speed_unit=ms&timezone=GMT&models=era5"
)
USER_AGENT = "Mozilla/5.0 (compatible; python-urllib)"


def _get(url: str) -> bytes:
    print(f"GET {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        return resp.read()


def _days(start: dt.date, end: dt.date) -> list[dt.date]:
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


def _filter_zone(raw: bytes, zone: str) -> bytes:
    """Keep the header line and the lines of one zone, byte-for-byte."""
    lines = raw.splitlines(keepends=True)
    needles = (b',"' + zone.encode() + b'",', b"," + zone.encode() + b",")
    kept = [lines[0]] + [ln for ln in lines[1:] if any(n in ln for n in needles)]
    if len(kept) < 2:
        raise RuntimeError(f"zone {zone} not found")
    return b"".join(kept)


def fetch_nyiso(url_template: str, member: str, out_dir: Path) -> None:
    """Download monthly archives and store zone-filtered daily files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    days = sorted({d for start, end in WEEKS.values() for d in _days(start, end)})
    archives: dict[str, zipfile.ZipFile] = {}
    for day in days:
        month = day.strftime("%Y%m")
        if month not in archives:
            archives[month] = zipfile.ZipFile(io.BytesIO(_get(url_template.format(month=month))))
        name = member.format(day=day.strftime("%Y%m%d"))
        raw = archives[month].read(name)  # read by exact member name; nothing is extracted to disk
        out = out_dir / name.replace(".csv", f"_{ZONE}.csv")
        out.write_bytes(_filter_zone(raw, ZONE))
        print(f"  wrote {out.relative_to(REPO_ROOT).as_posix()}")


def fetch_open_meteo(out_dir: Path) -> None:
    """Download hourly ERA5 weather in UTC; one extra day covers the UTC offset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for start, end in WEEKS.values():
        end_utc = end + dt.timedelta(days=1)
        url = OPEN_METEO.format(lat=LATITUDE, lon=LONGITUDE, start=start.isoformat(), end=end_utc.isoformat())
        out = out_dir / f"era5_albany_{start.isoformat()}_{end_utc.isoformat()}.json"
        out.write_bytes(_get(url))
        print(f"  wrote {out.relative_to(REPO_ROOT).as_posix()}")


def main() -> int:
    fetch_nyiso(NYISO_PAL_ZIP, "{day}pal.csv", DATA_DIR / "nyiso_pal")
    fetch_nyiso(NYISO_DAM_ZIP, "{day}damlbmp_zone.csv", DATA_DIR / "nyiso_damlbmp")
    fetch_open_meteo(DATA_DIR / "open_meteo")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
