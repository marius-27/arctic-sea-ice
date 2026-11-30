"""Published reference values: the NSIDC benchmark (research plan, sections 2 and 6).

Two kinds of reference are read from ``configs/benchmarks.yaml``:

* the **published values** of the research plan (e.g. the record minimum of 2012), each
  with its definition (indicator, statistic, smoothing, month, period), source, URL and
  verification date;
* the **NSIDC Sea Ice Index, Version 4** (G02135, https://doi.org/10.7265/a98x-0f50):
  the published monthly and daily Northern Hemisphere extent series, downloaded as CSV
  into ``data/external/nsidc`` (ignored by Git). Each file gets a JSON sidecar with its
  URL, access time, size and SHA-256 checksum, so every comparison names the version
  and access date of the reference it used (acceptance criterion A).

NSIDC files mark missing months (December 1987) as -9999; they are read as missing,
never as a value. Usage::

    uv run python -m arctic_sea_ice.benchmark --download
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import yaml

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARKS_PATH = Path("configs") / "benchmarks.yaml"
USER_AGENT = "arctic-sea-ice-research-client"
MISSING_VALUE = -9999.0

STATISTICS = {"annual_minimum", "monthly_mean", "trend", "definition"}
_REQUIRED = {
    "annual_minimum": {"window_days", "year", "value"},
    "monthly_mean": {"month", "year", "value"},
    "trend": {"month", "method", "start", "end", "value"},
    "definition": {"extent_threshold"},
}
_COMMON = {"id", "description", "indicator", "statistic", "source", "url", "verified"}
_OPTIONAL = {"date", "percent_per_decade", "reference_period"}
_INDEX_FIELDS = {
    "title",
    "doi",
    "citation",
    "monthly_url",
    "daily_url",
    "data_directory",
    "extent_threshold",
    "area_minimum_concentration",
    "minimum_window_days",
}

Fetch = Callable[[str], bytes]


class BenchmarkError(ValueError):
    """The benchmark configuration or a reference file is invalid."""


@dataclass(frozen=True)
class PublishedValue:
    """One published reference value with its definition."""

    id: str
    description: str
    indicator: str
    statistic: str
    source: str
    url: str
    verified: date
    value: float | None = None
    window_days: int | None = None
    month: int | None = None
    year: int | None = None
    date: date | None = None
    method: str | None = None
    start: int | None = None
    end: int | None = None
    percent_per_decade: float | None = None
    reference_period: tuple[int, int] | None = None
    extent_threshold: float | None = None


@dataclass(frozen=True)
class SeaIceIndex:
    title: str
    doi: str
    citation: str
    monthly_url: str
    daily_url: str
    data_directory: Path
    extent_threshold: float
    area_minimum_concentration: float
    minimum_window_days: int

    def monthly_files(self) -> dict[int, str]:
        return {month: self.monthly_url.format(month=month) for month in range(1, 13)}


@dataclass(frozen=True)
class SeriesComparison:
    """Year-by-year comparison with the Sea Ice Index, fixed in advance."""

    months: tuple[int, ...]
    trend_period: tuple[int, int]


@dataclass(frozen=True)
class Benchmarks:
    sea_ice_index: SeaIceIndex
    comparison: SeriesComparison
    published: tuple[PublishedValue, ...] = field(default_factory=tuple)

    def get(self, identifier: str) -> PublishedValue:
        for value in self.published:
            if value.id == identifier:
                return value
        raise BenchmarkError(f"No published value {identifier!r}")


def _as_date(value: Any, name: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise BenchmarkError(f"{name}: expected a date YYYY-MM-DD, got {value!r}") from None


def _published(raw: Any) -> PublishedValue:
    if not isinstance(raw, dict):
        raise BenchmarkError("Each published value must be a mapping")
    identifier = raw.get("id", "?")
    statistic = raw.get("statistic")
    if statistic not in STATISTICS:
        raise BenchmarkError(f"{identifier}: statistic must be one of {sorted(STATISTICS)}")
    required = _COMMON | _REQUIRED[statistic]
    missing = sorted(required - raw.keys())
    unknown = sorted(raw.keys() - required - _OPTIONAL)
    if missing or unknown:
        raise BenchmarkError(f"{identifier}: missing fields {missing}, unknown fields {unknown}")
    period = raw.get("reference_period")
    return PublishedValue(
        id=str(raw["id"]),
        description=str(raw["description"]),
        indicator=str(raw["indicator"]),
        statistic=statistic,
        source=str(raw["source"]),
        url=str(raw["url"]),
        verified=_as_date(raw["verified"], f"{identifier}.verified"),
        value=None if "value" not in raw else float(raw["value"]),
        window_days=None if "window_days" not in raw else int(raw["window_days"]),
        month=None if "month" not in raw else int(raw["month"]),
        year=None if "year" not in raw else int(raw["year"]),
        date=None if "date" not in raw else _as_date(raw["date"], f"{identifier}.date"),
        method=raw.get("method"),
        start=None if "start" not in raw else int(raw["start"]),
        end=None if "end" not in raw else int(raw["end"]),
        percent_per_decade=(
            None if "percent_per_decade" not in raw else float(raw["percent_per_decade"])
        ),
        reference_period=None if period is None else (int(period[0]), int(period[1])),
        extent_threshold=(
            None if "extent_threshold" not in raw else float(raw["extent_threshold"])
        ),
    )


def load_benchmarks(path: Path = DEFAULT_BENCHMARKS_PATH) -> Benchmarks:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not {"sea_ice_index", "comparison", "published"} <= raw.keys():
        raise BenchmarkError(f"{path}: expected 'sea_ice_index', 'comparison' and 'published'")
    months = tuple(int(month) for month in raw["comparison"]["months"])
    period = tuple(int(year) for year in raw["comparison"]["trend_period"])
    if not months or any(not 1 <= month <= 12 for month in months):
        raise BenchmarkError(f"{path}: comparison months must be 1-12")
    if len(period) != 2 or period[1] <= period[0]:
        raise BenchmarkError(f"{path}: trend_period must be [first year, last year]")
    index = raw["sea_ice_index"]
    missing = sorted(_INDEX_FIELDS - index.keys())
    if missing:
        raise BenchmarkError(f"{path}: sea_ice_index is missing {missing}")
    published = tuple(_published(item) for item in raw["published"])
    identifiers = [value.id for value in published]
    if len(set(identifiers)) != len(identifiers):
        raise BenchmarkError(f"{path}: published value ids must be unique")
    return Benchmarks(
        sea_ice_index=SeaIceIndex(
            title=str(index["title"]),
            doi=str(index["doi"]),
            citation=" ".join(str(index["citation"]).split()),
            monthly_url=str(index["monthly_url"]),
            daily_url=str(index["daily_url"]),
            data_directory=Path(index["data_directory"]),
            extent_threshold=float(index["extent_threshold"]),
            area_minimum_concentration=float(index["area_minimum_concentration"]),
            minimum_window_days=int(index["minimum_window_days"]),
        ),
        comparison=SeriesComparison(months=months, trend_period=(period[0], period[1])),
        published=published,
    )


# --- Download -----------------------------------------------------------------------


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        body: bytes = response.read()
    return body


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def sidecar_path(path: Path) -> Path:
    return path.with_suffix(".json")


def download(
    index: SeaIceIndex,
    *,
    fetch: Fetch = _fetch,
    clock: Callable[[], str] = _now,
) -> list[Path]:
    """Download the monthly and daily files of the Sea Ice Index, replacing older copies.

    The published series are revised as new data arrive, so a download is a snapshot:
    its sidecar records when it was taken.
    """
    index.data_directory.mkdir(parents=True, exist_ok=True)
    urls = [*index.monthly_files().values(), index.daily_url]
    written = []
    for url in urls:
        body = fetch(url)
        path = index.data_directory / url.rsplit("/", 1)[-1]
        temporary = path.with_name(f"{path.name}.partial")
        temporary.write_bytes(body)
        temporary.replace(path)
        record = {
            "url": url,
            "accessed_at": clock(),
            "size_bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "dataset": index.title,
            "doi": index.doi,
        }
        sidecar_path(path).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        written.append(path)
        logger.info("%s: %d bytes", path.name, len(body))
    return written


def _local(index: SeaIceIndex, url: str) -> Path:
    path = index.data_directory / url.rsplit("/", 1)[-1]
    if not path.is_file():
        raise BenchmarkError(
            f"{path} not downloaded; run: uv run python -m arctic_sea_ice.benchmark --download"
        )
    record = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    if record.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        raise BenchmarkError(f"{path.name} does not match the checksum of its download")
    return path


def access_record(index: SeaIceIndex) -> dict[str, Any]:
    """Access dates of the local copies, for provenance."""
    paths = [_local(index, url) for url in [*index.monthly_files().values(), index.daily_url]]
    times = sorted(
        json.loads(sidecar_path(path).read_text(encoding="utf-8"))["accessed_at"] for path in paths
    )
    return {
        "dataset": index.title,
        "doi": index.doi,
        "citation": index.citation,
        "files": len(paths),
        "accessed_from": times[0],
        "accessed_to": times[-1],
    }


# --- Reading ------------------------------------------------------------------------


def _number(text: str) -> float:
    value = float(text)
    return np.nan if value == MISSING_VALUE else value


def _rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [
            [cell.strip() for cell in row] for row in csv.reader(f, skipinitialspace=True) if row
        ]


def read_monthly(index: SeaIceIndex) -> xr.Dataset:
    """Monthly extent and area of all months, along ``time`` (first day of the month)."""
    records = []
    for month, url in index.monthly_files().items():
        rows = _rows(_local(index, url))
        header = [name.lower() for name in rows[0]]
        if header[:6] != ["year", "mo", "source_dataset", "region", "extent", "area"]:
            raise BenchmarkError(f"Unexpected columns in the month {month} file: {rows[0]}")
        for row in rows[1:]:
            if int(row[1]) != month:
                raise BenchmarkError(f"Month {row[1]} found in the file of month {month}")
            records.append((int(row[0]), month, row[2], _number(row[4]), _number(row[5])))
    records.sort()
    time = np.array([f"{y:04d}-{m:02d}-01" for y, m, *_ in records], dtype="datetime64[ns]")
    source = np.array([s if s != str(int(MISSING_VALUE)) else "" for _, _, s, _, _ in records])
    return xr.Dataset(
        {
            "extent": ("time", np.array([r[3] for r in records]), {"units": "1e6 km2"}),
            "area": ("time", np.array([r[4] for r in records]), {"units": "1e6 km2"}),
        },
        coords={"time": time, "source_dataset": ("time", source)},
        attrs={"source": index.title, "doi": index.doi},
    )


def read_daily(index: SeaIceIndex) -> xr.Dataset:
    """Daily extent, along ``time`` (days with data only)."""
    rows = _rows(_local(index, index.daily_url))
    header = [name.lower() for name in rows[0][:5]]
    if header != ["year", "month", "day", "extent", "missing"]:
        raise BenchmarkError(f"Unexpected columns in the daily file: {rows[0]}")
    days, extent, missing = [], [], []
    for row in rows[2:]:  # the second row holds units
        days.append(f"{int(row[0]):04d}-{int(row[1]):02d}-{int(row[2]):02d}")
        extent.append(_number(row[3]))
        missing.append(_number(row[4]))
    time = np.array(days, dtype="datetime64[ns]")
    if np.any(np.diff(time) <= np.timedelta64(0, "ns")):
        raise BenchmarkError("Daily file: days must be increasing and unique")
    return xr.Dataset(
        {
            "extent": ("time", np.array(extent), {"units": "1e6 km2"}),
            "missing": ("time", np.array(missing), {"units": "1e6 km2"}),
        },
        coords={"time": time},
        attrs={"source": index.title, "doi": index.doi},
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m arctic_sea_ice.benchmark",
        description="Download the NSIDC Sea Ice Index used as the external benchmark.",
    )
    parser.add_argument("--benchmarks", type=Path, default=DEFAULT_BENCHMARKS_PATH)
    parser.add_argument(
        "--download", action="store_true", help="download (or refresh) the Sea Ice Index files"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        benchmarks = load_benchmarks(args.benchmarks)
        if args.download:
            for path in download(benchmarks.sea_ice_index):
                print(f"wrote {path.as_posix()}")
        record = access_record(benchmarks.sea_ice_index)
    except (BenchmarkError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{record['dataset']}: {record['files']} files, accessed {record['accessed_to']}")


if __name__ == "__main__":
    main()
