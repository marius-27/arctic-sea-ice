"""Figures of the research report, rebuilt from the downloaded data and configuration.

Usage::

    uv run python -m arctic_sea_ice.figures

reads ``configs/figures.yaml`` (months, trend period, map settings) and
``configs/ingest.yaml`` (where the downloaded months are) and writes PNG figures to the
output directory (``data/processed/figures``, ignored by Git). The per-cell monthly
means behind the maps are cached there as ``concentration_MM.nc``; delete them to
recompute. Every figure states its units, has a legend and carries its provenance:
the datasets and versions, the period, and the required credits.
"""

from __future__ import annotations

import argparse
import calendar
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr
import yaml
from tqdm import tqdm

from arctic_sea_ice.ingest import DEFAULT_CONFIG_PATH, load_ingest_config, open_chunk
from arctic_sea_ice.maps import concentration_stack, concentration_trend, plot_trend_map
from arctic_sea_ice.pipeline import CREDITS, series_paths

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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m arctic_sea_ice.figures",
        description="Draw the report figures from the downloaded data.",
    )
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        config = load_figures_config(args.figures)
        written = trend_maps(config, args.config)
    except (FigureError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for path in written:
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
