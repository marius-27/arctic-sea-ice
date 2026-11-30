"""Maps of the trend of sea ice concentration, in a polar view.

For one calendar month (e.g. September), the monthly mean concentration of every cell
and year is fitted with a least squares line; the map shows its slope in percentage
points of concentration per decade. A cell needs a mean in at least 80 % of the years
of the period, otherwise it is shown as "no data" (e.g. the fixed coastal strip without
values), never as a zero trend.

The two records are on different grids (0.2 x 0.2 degrees until 2020, 0.25 x 0.3 degrees
from 2021). For a per-cell map the interim record is moved onto the grid of the climate
data record by nearest neighbour; this is for display only. The indicators and their
trends (``metrics``, ``trends``) use the real cell areas of each grid and never this
regridding.

Maps use an azimuthal equidistant polar view with 45 degrees west pointing down, as in
the NSIDC polar maps; no map library is needed. Colours: a diverging red (loss) to blue
(gain) scale with a neutral grey at zero; land is grey; cells without data are dark
grey, so that they never read as a zero trend.
"""

from __future__ import annotations

import textwrap
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from arctic_sea_ice.qc import normalize

# Diverging scale: red arm (loss), a neutral grey class around zero, blue arm (gain);
# four classes per arm. Levels are fractions of the colour limit.
TREND_COLORS = (
    "#8f1d1f",
    "#c93234",
    "#ec6b6c",
    "#f6a5a5",
    "#efefef",
    "#9dc8f7",
    "#519ced",
    "#2370cd",
    "#0e3d7e",
)
TREND_LEVELS = (-1.0, -0.75, -0.5, -0.25, -0.05, 0.05, 0.25, 0.5, 0.75, 1.0)
LAND_COLOR = "#8c8c8c"
# Cells without data: dark, so they read neither as land nor as a zero trend.
NO_DATA_COLOR = "#3d3d3d"
INK = "#191919"
SECONDARY_INK = "#666666"
GRATICULE = "#c2c2c2"
CENTRAL_LONGITUDE = -45.0
# Characters per line of the provenance footer.
PROVENANCE_WIDTH = 125

TREND_CMAP = ListedColormap(TREND_COLORS, name="ice_trend").with_extremes(
    under=TREND_COLORS[0], over=TREND_COLORS[-1]
)


class MapError(ValueError):
    """A map cannot be drawn from the inputs."""


# --- Data ---------------------------------------------------------------------------


def monthly_mean_concentration(ds: xr.Dataset) -> tuple[xr.DataArray, xr.DataArray]:
    """Mean concentration of a monthly file over its observed days, and its ocean mask.

    Days of fill values only are left out of both: such a day carries no land flags
    either, so it would otherwise mark every cell of the domain as ocean.
    """
    normalized = normalize(ds)
    days = np.flatnonzero(normalized["observed"].values)
    if days.size == 0:
        raise MapError("The file has no observed day")
    observed = normalized.isel(time=days)
    return observed["sic"].mean("time", skipna=True), observed["ocean"].any("time")


def to_grid(field: xr.DataArray, latitude: xr.DataArray, longitude: xr.DataArray) -> xr.DataArray:
    """``field`` on another latitude-longitude grid by nearest neighbour.

    Target cells beyond the latitudes of the source are NaN, not copies of its edge.
    """
    source_latitude = field["latitude"].values
    moved = field.sel(latitude=latitude.values, longitude=longitude.values, method="nearest")
    moved = moved.assign_coords(latitude=latitude.values, longitude=longitude.values)
    step = float(np.abs(np.diff(source_latitude)).max())
    outside = (latitude.values < source_latitude.min() - step / 2) | (
        latitude.values > source_latitude.max() + step / 2
    )
    return moved.where(
        xr.DataArray(~outside, coords={"latitude": latitude.values}, dims="latitude")
    )


def concentration_stack(
    paths_by_year: Mapping[int, Path],
    open_dataset: Callable[[Path], xr.Dataset],
) -> tuple[xr.DataArray, xr.DataArray]:
    """Monthly mean concentration per year on the grid of the first file, and the ocean
    mask of that grid (ocean in any year).
    """
    if not paths_by_year:
        raise MapError("No files to map")
    years = sorted(paths_by_year)
    fields, oceans = [], []
    with open_dataset(paths_by_year[years[0]]) as ds:
        first_mean, _ = monthly_mean_concentration(ds)
    latitude, longitude = first_mean["latitude"], first_mean["longitude"]
    for year in years:
        with open_dataset(paths_by_year[year]) as ds:
            mean, ocean = monthly_mean_concentration(ds)
        same_grid = np.array_equal(mean["latitude"].values, latitude.values) and np.array_equal(
            mean["longitude"].values, longitude.values
        )
        if not same_grid:
            mean = to_grid(mean, latitude, longitude)
            ocean = to_grid(ocean.astype(float), latitude, longitude).fillna(0).astype(bool)
        fields.append(mean.drop_vars([c for c in mean.coords if c not in mean.dims]))
        oceans.append(ocean.drop_vars([c for c in ocean.coords if c not in ocean.dims]))
    stack = xr.concat(fields, dim=xr.DataArray(years, dims="year", name="year"))
    stack.name = "sic"
    stack.attrs = {"long_name": "monthly mean sea ice concentration", "units": "1"}
    ocean_mask = xr.concat(oceans, dim="year").any("year")
    return stack, ocean_mask


def concentration_trend(
    stack: xr.DataArray, start: int, end: int, *, minimum_fraction: float = 0.8
) -> xr.Dataset:
    """Per-cell least squares slope of the concentration, in percentage points per decade.

    Years without a value are left out cell by cell; cells with values in fewer than
    ``minimum_fraction`` of the years are NaN.
    """
    if not 0 < minimum_fraction <= 1:
        raise MapError(f"Minimum fraction must be in (0, 1], got {minimum_fraction}")
    period = stack.sel(year=slice(start, end))
    years = period["year"].values.astype(float)
    if years.size < 3:
        raise MapError(f"At least 3 years are needed for a trend, got {years.size}")
    values = period.values.astype(float)  # (year, latitude, longitude)
    present = np.isfinite(values)
    count = present.sum(axis=0)
    x = np.where(present, years[:, None, None], np.nan)
    # Land and gap cells have no value in any year: their means are NaN, silently.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x_mean = np.nanmean(x, axis=0)
        y_mean = np.nanmean(values, axis=0)
        dx = x - x_mean
        slope = np.nansum(dx * (values - y_mean), axis=0) / np.nansum(dx**2, axis=0)
    enough = count >= np.ceil(minimum_fraction * years.size)
    slope = np.where(enough, slope, np.nan)
    coords = {"latitude": stack["latitude"], "longitude": stack["longitude"]}
    return xr.Dataset(
        {
            "trend": (
                ("latitude", "longitude"),
                slope * 10 * 100,
                {
                    "long_name": "trend of monthly mean concentration",
                    "units": "percentage points per decade",
                },
            ),
            "n_years": (("latitude", "longitude"), count),
        },
        coords=coords,
        attrs={"first_year": int(years[0]), "last_year": int(years[-1])},
    )


# --- Drawing ------------------------------------------------------------------------


def polar_xy(latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthal equidistant coordinates (degrees from the pole), 45 W pointing down."""
    radius = 90.0 - latitude
    angle = np.radians(longitude - CENTRAL_LONGITUDE)
    return radius * np.sin(angle), -radius * np.cos(angle)


def _edges(centres: np.ndarray, low: float, high: float) -> np.ndarray:
    step = np.diff(centres)
    edges = np.concatenate(
        [[centres[0] - step[0] / 2], centres[:-1] + step / 2, [centres[-1] + step[-1] / 2]]
    )
    return np.clip(edges, low, high)


def _corners(latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat_edges = _edges(latitude, -90.0, 90.0)
    lon_edges = _edges(longitude, -360.0, 360.0)
    lon_grid, lat_grid = np.meshgrid(lon_edges, lat_edges)
    return polar_xy(lat_grid, lon_grid)


def _graticule(ax: plt.Axes, minimum_latitude: float) -> None:
    for latitude in range(int(np.ceil(minimum_latitude / 10) * 10), 90, 10):
        labelled = latitude > minimum_latitude
        theta = np.linspace(0, 2 * np.pi, 361)
        radius = 90 - latitude
        ax.plot(
            radius * np.sin(theta),
            radius * np.cos(theta),
            color=GRATICULE,
            lw=0.6,
            ls=(0, (2, 3)),
            zorder=3,
        )
        x, y = polar_xy(np.array(latitude), np.array(CENTRAL_LONGITUDE + 180 - 8))
        if not labelled:
            continue
        ax.text(
            float(x),
            float(y),
            f"{latitude}°N",
            color=SECONDARY_INK,
            fontsize=7,
            ha="center",
            va="center",
            zorder=4,
        )
    outer = 90 - minimum_latitude
    for longitude in range(-180, 180, 30):
        x, y = polar_xy(np.array([minimum_latitude, 88.0]), np.array([longitude, longitude]))
        ax.plot(x, y, color=GRATICULE, lw=0.6, ls=(0, (2, 3)), zorder=3)
        lx, ly = polar_xy(np.array(minimum_latitude - 2.5), np.array(longitude))
        label = f"{abs(longitude)}°{'E' if longitude > 0 else 'W' if longitude < 0 else ''}"
        ax.text(
            float(lx), float(ly), label, color=SECONDARY_INK, fontsize=7, ha="center", va="center"
        )
    ax.set_xlim(-outer - 4, outer + 4)
    ax.set_ylim(-outer - 4, outer + 4)


def plot_trend_map(
    trend: xr.Dataset,
    ocean: xr.DataArray,
    *,
    title: str,
    provenance: Sequence[str],
    limit: float = 20.0,
    minimum_latitude: float = 50.0,
) -> Figure:
    """Draw a per-cell trend map; returns the figure (save it with ``savefig``)."""
    region = trend.sel(latitude=trend["latitude"] >= minimum_latitude - 1e-6)
    is_ocean = ocean.sel(latitude=region["latitude"]).values.astype(bool)
    latitude, longitude = region["latitude"].values, region["longitude"].values
    x, y = _corners(latitude, longitude)
    values = region["trend"].values
    land = ~is_ocean
    no_data = is_ocean & ~np.isfinite(values)

    fig, ax = plt.subplots(figsize=(7.2, 8.9), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_aspect("equal")
    ax.axis("off")

    levels = [round(fraction * limit, 6) for fraction in TREND_LEVELS]
    norm = BoundaryNorm(levels, TREND_CMAP.N)
    mesh = ax.pcolormesh(
        x,
        y,
        np.ma.masked_invalid(np.where(is_ocean, values, np.nan)),
        cmap=TREND_CMAP,
        norm=norm,
        shading="flat",
        zorder=1,
    )
    ax.pcolormesh(
        x,
        y,
        np.ma.masked_where(~land, np.ones_like(values)),
        cmap=ListedColormap([LAND_COLOR]),
        shading="flat",
        zorder=2,
    )
    ax.pcolormesh(
        x,
        y,
        np.ma.masked_where(~no_data, np.ones_like(values)),
        cmap=ListedColormap([NO_DATA_COLOR]),
        shading="flat",
        zorder=2,
    )
    _graticule(ax, minimum_latitude)

    first, last = trend.attrs["first_year"], trend.attrs["last_year"]
    fig.suptitle(title, x=0.06, y=0.975, ha="left", fontsize=13, color=INK, fontweight="semibold")
    fig.text(
        0.06,
        0.935,
        f"Least squares trend of the monthly mean concentration, {first}-{last}",
        fontsize=9,
        color=SECONDARY_INK,
    )

    colorbar = fig.colorbar(
        mesh, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, aspect=40, extend="both"
    )
    colorbar.set_label(
        "Percentage points of concentration per decade  (red: loss, blue: gain)",
        fontsize=8,
        color=SECONDARY_INK,
    )
    colorbar.set_ticks(levels)
    colorbar.set_ticklabels([f"{level:g}" for level in levels])
    colorbar.ax.tick_params(labelsize=7, colors=SECONDARY_INK)
    colorbar.outline.set_edgecolor(GRATICULE)
    ax.legend(
        handles=[
            Patch(facecolor=LAND_COLOR, label="Land"),
            Patch(facecolor=NO_DATA_COLOR, label="No data (coastal gaps)"),
        ],
        loc="upper right",
        fontsize=7,
        frameon=False,
    )
    footer = "\n".join(textwrap.fill(line, PROVENANCE_WIDTH) for line in provenance)
    fig.text(0.06, 0.015, footer, fontsize=6, color=SECONDARY_INK, va="bottom")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.925, bottom=0.17)
    return fig
