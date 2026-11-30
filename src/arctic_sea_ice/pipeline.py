"""Rebuild the exported tables from the downloaded months and the configuration.

Acceptance criterion D of the research plan: results are reproduced automatically from
configuration, with no hidden manual steps. One command reads ``configs/ingest.yaml``
(which months), ``configs/analysis.yaml`` (parameters) and ``configs/regions.geojson``
(regions), and writes to ``data/processed/``::

    uv run python -m arctic_sea_ice.pipeline

``daily_indicators.csv``
    Daily extent, area, ocean and missing areas per region and in total, with the
    dataset each day comes from. Only observed days are listed.
``monthly_indicators.csv``
    Monthly means with their number of days, and the extent and area anomalies.
``monthly_climatology.csv``
    Baseline mean, standard deviation and number of years per calendar month and region.
``annual_minima.csv``
    Annual minimum of the total extent and area, with its date and reliability flags,
    for each smoothing window.
``daily_indicators.nc``
    The daily table as NetCDF, which ``--daily`` reads back to skip the slow part.
``provenance.json``
    Sources (dataset, version, access dates, checksums of the configuration), the
    parameters, the software version and the required credits (criterion A).

Indicators are in millions of km^2. Months not covered by the data (e.g. October to
December 2025) are absent, and partial months or years are marked by their day counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import yaml
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from arctic_sea_ice.climatology import monthly_anomalies, monthly_climatology
from arctic_sea_ice.ingest import (
    DEFAULT_CONFIG_PATH,
    ChunkCache,
    Series,
    SubsetRequest,
    load_ingest_config,
    month_chunks,
    open_chunk,
)
from arctic_sea_ice.metrics import (
    annual_minima,
    daily_indicators_from_files,
    monthly_means,
)
from arctic_sea_ice.regions import load_regions

logger = logging.getLogger(__name__)

DEFAULT_ANALYSIS_PATH = Path("configs") / "analysis.yaml"
TOTAL = "total"
INDICATORS = ("extent", "area")
CREDITS = (
    "Generated using E.U. Copernicus Marine Service Information; "
    "https://doi.org/10.48670/moi-00136",
    "Copyright EUMETSAT",
)

_ANALYSIS_FIELDS = {
    "series",
    "regions",
    "output_directory",
    "extent_threshold",
    "area_minimum_concentration",
    "minimum_month_coverage",
    "baseline",
    "annual_minimum_windows",
}


class PipelineError(RuntimeError):
    """The tables cannot be rebuilt from the configuration and the local data."""


@dataclass(frozen=True)
class AnalysisConfig:
    series: tuple[str, ...]
    regions: Path
    output_directory: Path
    extent_threshold: float
    area_minimum_concentration: float
    minimum_month_coverage: float
    baseline: tuple[int, int]
    annual_minimum_windows: tuple[int, ...]


def load_analysis_config(path: Path) -> AnalysisConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PipelineError(f"{path}: expected a mapping")
    unknown = sorted(raw.keys() - _ANALYSIS_FIELDS)
    missing = sorted(_ANALYSIS_FIELDS - raw.keys())
    if unknown or missing:
        raise PipelineError(f"{path}: unknown fields {unknown}, missing fields {missing}")
    baseline = tuple(int(year) for year in raw["baseline"])
    if len(baseline) != 2:
        raise PipelineError(f"{path}: baseline must be [first year, last year]")
    return AnalysisConfig(
        series=tuple(str(name) for name in raw["series"]),
        regions=Path(raw["regions"]),
        output_directory=Path(raw["output_directory"]),
        extent_threshold=float(raw["extent_threshold"]),
        area_minimum_concentration=float(raw["area_minimum_concentration"]),
        minimum_month_coverage=float(raw["minimum_month_coverage"]),
        baseline=(baseline[0], baseline[1]),
        annual_minimum_windows=tuple(int(days) for days in raw["annual_minimum_windows"]),
    )


# --- Inputs -------------------------------------------------------------------------


class _NoDownloads:
    def download(self, request: SubsetRequest, output: Path) -> Path:
        raise PipelineError("The pipeline never downloads; run the ingest step first")


def series_paths(series: Series, data_directory: Path) -> list[Path]:
    """The cached monthly files of ``series``; every month must be downloaded."""
    cache = ChunkCache(data_directory, _NoDownloads())
    paths, absent = [], []
    for chunk in month_chunks(series.request.start, series.request.end):
        request = replace(series.request, start=chunk.start, end=chunk.end)
        if cache.is_cached(request):
            paths.append(cache.path_for(request))
        else:
            absent.append(chunk.label)
    if absent:
        raise PipelineError(
            f"{series.name}: {len(absent)} month(s) not downloaded ({absent[0]}..{absent[-1]}); "
            "run: uv run python -m arctic_sea_ice.ingest --download"
        )
    return paths


def _with_total(daily: xr.Dataset) -> xr.Dataset:
    """Prepend the sum of all regions as region ``total``."""
    total = daily.sum("region", keep_attrs=True, min_count=1).expand_dims(region=[TOTAL])
    return xr.concat([total, daily], dim="region", data_vars="all")


def compute_daily(
    config: AnalysisConfig,
    ingest_config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    progress: bool = False,
) -> xr.Dataset:
    """Daily indicators of all configured series, per region and in total.

    With ``progress`` a bar per series shows the months done, the speed and the time left.
    """
    ingest = load_ingest_config(ingest_config_path)
    regions = load_regions(config.regions)
    parts = []
    for series in ingest.select(list(config.series)):
        paths = series_paths(series, ingest.data_directory)
        logger.info("%s: %d months from %s", series.name, len(paths), series.request.dataset_id)
        months = tqdm(
            paths,
            desc=series.name,
            unit="month",
            disable=not progress,
            dynamic_ncols=True,
        )
        daily = daily_indicators_from_files(
            months,
            threshold=config.extent_threshold,
            area_minimum_concentration=config.area_minimum_concentration,
            open_dataset=open_chunk,
            regions=regions,
        )
        parts.append(
            daily.assign_coords(
                dataset_id=("time", np.full(daily.sizes["time"], series.request.dataset_id))
            )
        )
    combined = xr.concat(parts, dim="time")
    days = combined["time"].dt.floor("D").values
    if not bool(np.all(days[1:] > days[:-1])):
        raise PipelineError("The configured series overlap or are not in time order")
    return _with_total(combined)


# --- Products -----------------------------------------------------------------------


def _year_coverage(daily: xr.Dataset) -> xr.DataArray:
    """True for years with data from the first to the last days of the year.

    Two days of slack allow for every-other-day sampling.
    """
    days = daily["time"].dt.floor("D")
    first = days.groupby("time.year").min()
    last = days.groupby("time.year").max()
    years = first["year"].values
    starts = np.array([np.datetime64(f"{y}-01-03") for y in years], dtype="datetime64[ns]")
    ends = np.array([np.datetime64(f"{y}-12-29") for y in years], dtype="datetime64[ns]")
    return xr.DataArray(
        (first.values <= starts) & (last.values >= ends),
        coords={"year": years},
        dims="year",
        name="covers_whole_year",
    )


def build_products(daily: xr.Dataset, config: AnalysisConfig) -> dict[str, xr.Dataset]:
    """Monthly means, climatology, anomalies and annual minima from the daily table."""
    indicators = daily.drop_vars("dataset_id", errors="ignore")
    monthly = monthly_means(indicators, minimum_coverage=config.minimum_month_coverage)
    start, end = config.baseline
    climatology = monthly_climatology(monthly[[*INDICATORS]], start=start, end=end)
    anomalies = monthly_anomalies(monthly[[*INDICATORS]], climatology)

    total = indicators.sel(region=TOTAL)
    windows = list(config.annual_minimum_windows)
    minima = xr.concat(
        [
            xr.concat(
                [annual_minima(total[name], window_days=window) for window in windows],
                dim=xr.DataArray(windows, dims="window_days", name="window_days"),
                combine_attrs="drop_conflicts",
            )
            for name in INDICATORS
        ],
        dim=xr.DataArray(list(INDICATORS), dims="indicator", name="indicator"),
        combine_attrs="drop_conflicts",
    )
    minima["covers_whole_year"] = _year_coverage(indicators)
    return {
        "monthly_indicators": xr.merge(
            [monthly, anomalies], join="exact", combine_attrs="drop_conflicts"
        ),
        "monthly_climatology": climatology,
        "annual_minima": minima,
    }


# --- Output -------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _downloads(paths: list[Path]) -> dict[str, Any]:
    """Access dates and toolbox versions recorded next to the downloaded months."""
    records = [
        json.loads(ChunkCache.metadata_path(path).read_text(encoding="utf-8")) for path in paths
    ]
    dates = sorted(record["downloaded_at"] for record in records)
    return {
        "months": len(records),
        "first_month": records[0]["request"]["start"][:7] if records else None,
        "last_month": records[-1]["request"]["end"][:7] if records else None,
        "downloaded_from": dates[0] if dates else None,
        "downloaded_to": dates[-1] if dates else None,
        "copernicusmarine_versions": sorted({r["copernicusmarine_version"] for r in records}),
    }


def provenance(
    config: AnalysisConfig,
    analysis_path: Path,
    ingest_config_path: Path,
) -> dict[str, Any]:
    ingest = load_ingest_config(ingest_config_path)
    sources = []
    for series in ingest.select(list(config.series)):
        request = series.request
        sources.append(
            {
                "series": series.name,
                "dataset_id": request.dataset_id,
                "version": request.version,
                "part": request.part,
                "variables": list(request.variables),
                "period": [request.start.isoformat(), request.end.isoformat()],
                **_downloads(series_paths(series, ingest.data_directory)),
            }
        )
    return {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "software": {"arctic-sea-ice": package_version("arctic-sea-ice")},
        "product_doi": "10.48670/moi-00136",
        "sources": sources,
        "parameters": {
            "extent_threshold": config.extent_threshold,
            "area_minimum_concentration": config.area_minimum_concentration,
            "minimum_month_coverage": config.minimum_month_coverage,
            "baseline": list(config.baseline),
            "annual_minimum_windows": list(config.annual_minimum_windows),
            "units": "1e6 km2",
        },
        "configuration_sha256": {
            str(path.as_posix()): _sha256(path)
            for path in (analysis_path, ingest_config_path, config.regions)
        },
        "credits": list(CREDITS),
    }


def _csv(dataset: xr.Dataset, path: Path, order: list[str]) -> None:
    table = dataset.to_dataframe().reset_index()
    columns = [c for c in order if c in table.columns]
    table = table[columns + [c for c in table.columns if c not in columns]]
    for column in table.columns:
        if str(table[column].dtype).startswith("datetime64"):
            table[column] = table[column].dt.strftime("%Y-%m-%d")
    table.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


def write_products(
    daily: xr.Dataset,
    products: dict[str, xr.Dataset],
    output_directory: Path,
    provenance_record: dict[str, Any],
) -> list[Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    # The daily NetCDF first: it holds the slow part, reusable with --daily.
    path = output_directory / "daily_indicators.nc"
    daily.to_netcdf(path, engine="h5netcdf")
    written = [path]

    daily_table = daily.assign_coords(time=daily["time"].dt.floor("D"))
    path = output_directory / "daily_indicators.csv"
    _csv(daily_table, path, ["time", "region", "dataset_id", "extent", "area"])
    written.append(path)

    for name, dataset in products.items():
        path = output_directory / f"{name}.csv"
        order = ["indicator", "window_days", "year", "time", "month", "region"]
        _csv(dataset, path, order)
        written.append(path)

    path = output_directory / "provenance.json"
    path.write_text(json.dumps(provenance_record, indent=2) + "\n", encoding="utf-8")
    written.append(path)
    return written


def run(
    analysis_path: Path = DEFAULT_ANALYSIS_PATH,
    ingest_config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    daily_path: Path | None = None,
    progress: bool = False,
) -> list[Path]:
    """Rebuild all tables; with ``daily_path``, reuse a daily NetCDF written earlier."""
    config = load_analysis_config(analysis_path)
    if daily_path is None:
        daily = compute_daily(config, ingest_config_path, progress=progress)
    else:
        with xr.open_dataset(daily_path) as stored:
            daily = stored.load()
    products = build_products(daily, config)
    record = provenance(config, analysis_path, ingest_config_path)
    if daily_path is not None:
        record["daily_indicators_reused_from"] = Path(daily_path).as_posix()
    return write_products(daily, products, config.output_directory, record)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m arctic_sea_ice.pipeline",
        description="Rebuild the exported sea ice tables from the downloaded data.",
    )
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--daily",
        type=Path,
        help="reuse a daily_indicators.nc written by an earlier run (skips the slow part)",
    )
    parser.add_argument("--no-progress", action="store_true", help="do not show progress bars")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        # Log messages (e.g. dropped days) are printed above the bars, not through them.
        with logging_redirect_tqdm():
            written = run(
                args.analysis, args.config, daily_path=args.daily, progress=not args.no_progress
            )
    except (PipelineError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for path in written:
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
