"""Figures of the research report, rebuilt from the downloaded data and configuration.

Usage::

    uv run python -m arctic_sea_ice.figures

reads ``configs/figures.yaml`` (months, trend period, map settings),
``configs/ingest.yaml`` (where the downloaded months are) and the pipeline's
``monthly_indicators.csv`` (located via ``configs/analysis.yaml``). It writes PNG figures to the
output directory (``data/processed/figures``, ignored by Git). The per-cell monthly
means behind the maps are cached there as ``concentration_MM.nc``; delete them to
recompute. Every figure states its units, has a legend and carries its provenance:
the datasets and versions, the period, and the required credits.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr
import yaml
from tqdm import tqdm

from arctic_sea_ice.ingest import DEFAULT_CONFIG_PATH, load_ingest_config, open_chunk
from arctic_sea_ice.maps import concentration_stack, concentration_trend, plot_trend_map
from arctic_sea_ice.pipeline import (
    CREDITS,
    DEFAULT_ANALYSIS_PATH,
    load_analysis_config,
    series_paths,
)
from arctic_sea_ice.trends import ols_trend

logger = logging.getLogger(__name__)

DEFAULT_FIGURES_PATH = Path("configs") / "figures.yaml"
_FIELDS = {
    "output_directory",
    "months",
    "trend_period",
    "minimum_year_fraction",
    "map_minimum_latitude",
    "map_trend_limit",
}


class FigureError(ValueError):
    """The figures cannot be built from the configuration."""


@dataclass(frozen=True)
class FiguresConfig:
    output_directory: Path
    months: tuple[int, ...]
    trend_period: tuple[int, int]
    minimum_year_fraction: float
    map_minimum_latitude: float
    map_trend_limit: float


def load_figures_config(path: Path = DEFAULT_FIGURES_PATH) -> FiguresConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise FigureError(f"{path}: expected a mapping")
    unknown, missing = sorted(raw.keys() - _FIELDS), sorted(_FIELDS - raw.keys())
    if unknown or missing:
        raise FigureError(f"{path}: unknown fields {unknown}, missing fields {missing}")
    months = tuple(int(month) for month in raw["months"])
    period = tuple(int(year) for year in raw["trend_period"])
    if not months or any(not 1 <= month <= 12 for month in months):
        raise FigureError(f"{path}: months must be 1-12")
    if len(period) != 2 or period[1] <= period[0]:
        raise FigureError(f"{path}: trend_period must be [first year, last year]")
    return FiguresConfig(
        output_directory=Path(raw["output_directory"]),
        months=months,
        trend_period=(period[0], period[1]),
        minimum_year_fraction=float(raw["minimum_year_fraction"]),
        map_minimum_latitude=float(raw["map_minimum_latitude"]),
        map_trend_limit=float(raw["map_trend_limit"]),
    )


def month_paths(month: int, first: int, last: int, ingest_path: Path) -> dict[int, Path]:
    """Downloaded file of ``month`` for each year of the period, across the series."""
    ingest = load_ingest_config(ingest_path)
    found: dict[int, Path] = {}
    for series in ingest.series:
        for path in series_paths(series, ingest.data_directory):
            year, file_month = (int(part) for part in path.stem.rsplit("_", 1)[1].split("-"))
            if file_month == month and first <= year <= last:
                found[year] = path
    missing = sorted(set(range(first, last + 1)) - set(found))
    if missing:
        raise FigureError(f"Month {month} not downloaded for {missing}")
    return found


def provenance_lines(ingest_path: Path, extra: Sequence[str] = ()) -> list[str]:
    ingest = load_ingest_config(ingest_path)
    datasets = "; ".join(
        f"{s.request.dataset_id} v{s.request.version} ({s.request.start.year}-{s.request.end.year})"
        for s in ingest.series
    )
    return [f"Data: {datasets}", *extra, *CREDITS]


def _cached_stack(
    month: int, config: FiguresConfig, ingest_path: Path
) -> tuple[xr.DataArray, xr.DataArray]:
    first, last = config.trend_period
    cache = config.output_directory / f"concentration_{month:02d}.nc"
    if cache.is_file():
        with xr.open_dataset(cache) as stored:
            stored = stored.load()
        years = stored["year"].values
        if years.min() <= first and years.max() >= last:
            return stored["sic"], stored["ocean"]
    paths = month_paths(month, first, last, ingest_path)
    progress = tqdm(paths.items(), desc=calendar.month_abbr[month], unit="year", dynamic_ncols=True)
    stack, ocean = concentration_stack(dict(progress), open_chunk)
    config.output_directory.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"sic": stack, "ocean": ocean}).to_netcdf(cache, engine="h5netcdf")
    return stack, ocean


def trend_maps(config: FiguresConfig, ingest_path: Path = DEFAULT_CONFIG_PATH) -> list[Path]:
    """One trend map per configured month."""
    written = []
    first, last = config.trend_period
    for month in config.months:
        stack, ocean = _cached_stack(month, config, ingest_path)
        trend = concentration_trend(
            stack, first, last, minimum_fraction=config.minimum_year_fraction
        )
        figure = plot_trend_map(
            trend,
            ocean,
            title=f"{calendar.month_name[month]} sea ice concentration trend, {first}-{last}",
            provenance=provenance_lines(
                ingest_path,
                [
                    "Interim record (2021 on) moved to the 0.2-degree grid by nearest neighbour "
                    "for display; cells need a mean in "
                    f"{config.minimum_year_fraction:.0%} of the years."
                ],
            ),
            limit=config.map_trend_limit,
            minimum_latitude=config.map_minimum_latitude,
        )
        path = config.output_directory / f"trend_map_{month:02d}.png"
        figure.savefig(path, facecolor="#ffffff")
        plt.close(figure)
        written.append(path)
    return written


def seasonal_charts(
    config: FiguresConfig, monthly_csv: Path, ingest_path: Path = DEFAULT_CONFIG_PATH
) -> list[Path]:
    """Plot the monthly pan-Arctic extent and area over the core period."""
    metrics = {"extent": "Sea ice extent (15% threshold)", "area": "Sea ice area"}
    first, last = config.trend_period
    years = list(range(first, last + 1))
    if not monthly_csv.is_file():
        raise FigureError(f"{monthly_csv} is missing. Run python -m arctic_sea_ice.pipeline first.")
    with monthly_csv.open(encoding="utf-8", newline="") as source:
        observations = {
            date.fromisoformat(row["time"]): row
            for row in csv.DictReader(source)
            if row["region"] == "total"
        }

    sources, *credits = provenance_lines(ingest_path, ["Study domain: latitude ≥40°N."])
    footer = "\n".join([sources.replace("; ", ";\n"), *credits])
    config.output_directory.mkdir(parents=True, exist_ok=True)
    written = []
    for month in config.months:
        figure, axes = plt.subplots(len(metrics), 1, sharex=True, figsize=(11, 7))
        try:
            for ax, (metric, label) in zip(axes, metrics.items(), strict=True):
                values = [
                    float(observations.get(date(year, month, 1), {}).get(metric) or "nan")
                    for year in years
                ]
                series = xr.DataArray(values, dims="year", coords={"year": years})
                trend = ols_trend(series)
                low, high = trend.interval_per_decade
                ax.plot(years, values, ".-", color="#175779", label="Monthly mean")
                ax.plot(
                    [first, last],
                    [trend.intercept + trend.slope * year for year in (first, last)],
                    "--",
                    color="#a84023",
                    label=(
                        f"OLS {trend.slope_per_decade:+.2f} million km²/decade "
                        f"(95% CI {low:+.2f} to {high:+.2f})"
                    ),
                )
                ax.set_title(label, loc="left")
                ax.set_ylabel("Million km²")
                ax.grid(axis="y", alpha=0.25)
                ax.legend()
            axes[-1].set_xlabel("Year")
            figure.suptitle(f"{calendar.month_name[month]} Arctic sea ice, {first}-{last}")
            figure.text(0.08, 0.025, footer, fontsize=8)
            figure.tight_layout(rect=(0.03, 0.15, 0.98, 0.95))
            path = config.output_directory / f"seasonal_chart_{month:02d}.png"
            figure.savefig(path, dpi=150, facecolor="#ffffff")
            written.append(path)
        finally:
            plt.close(figure)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m arctic_sea_ice.figures",
        description="Draw the report figures from the downloaded data.",
    )
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS_PATH)
    parser.add_argument("--maps-only", action="store_true", help="Skip the seasonal charts.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        config = load_figures_config(args.figures)
        written = []
        if not args.maps_only:
            output = load_analysis_config(args.analysis).output_directory
            written.extend(seasonal_charts(config, output / "monthly_indicators.csv", args.config))
        written.extend(trend_maps(config, args.config))
    except (FigureError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for path in written:
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
