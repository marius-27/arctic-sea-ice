"""Physical sea ice indicators computed from quality-controlled concentration fields.

Definitions (research plan, section 4; ``docs/scientific-scope.md``, section 2):

* **Extent**: total area of the ocean cells whose concentration is at least 15 %,
  ``E(t) = sum_i A_i * 1(C_i >= 0.15)``. The threshold is a parameter, for the 10 / 15 /
  20 % sensitivity test; a cell exactly at the threshold counts as ice.
* **Area**: ice-covered area weighted by concentration, ``A(t) = sum_i A_i * C_i``.
  By default every concentration counts, as in the scientific scope. Some published
  series (e.g. the NSIDC Sea Ice Index) leave out cells below 15 %; the
  ``minimum_concentration`` parameter reproduces that definition for comparisons.

Extent and area are different quantities: extent counts a cell at 20 % as fully
covered, area counts 20 % of it. They are returned as separate variables and never
mixed.

Inputs are the output of :func:`arctic_sea_ice.qc.normalize` and the real cell areas of
:func:`arctic_sea_ice.grid.cell_area`, on exactly the same grid. Missing cells (NaN) never
count as ice-free: they are left out of the sums and their area is reported next to the
indicators (:func:`daily_coverage`), both in total and where ice is possible.

Indicators are returned in millions of km^2, the unit of published sea ice series.

Aggregation of the daily series:

* **Monthly mean**: mean of the daily values with data in the calendar month. Missing
  days are not filled. The early record (SMMR, 1979-1987) has data every other day,
  some of its months lose another week or two (e.g. March 1980: 11 days), June 1986
  has its last week only and December 1987 two days. A mean is given when at least
  25 % of the month's days have data **and** both halves of the month (days 1-15 and
  16-end) have some: a mean of one half only would be biased by the seasonal cycle.
  Otherwise it is NaN. The number of days is reported with each mean.
* **Annual minimum**: lowest value of the daily series in a calendar year, with its
  date. It is never compared with a monthly mean. An optional trailing mean over
  calendar days (5 days for the NSIDC Sea Ice Index) is applied first. A minimum is
  flagged as not ``bounded`` when the real one may lie where there are no data: closer
  than 14 days to either end of the series (the interim record ends on 2025-09-29), or
  next to a gap of more than one missing day (``next_to_gap``; e.g. the 2024 minimum
  falls on 09-11, just before six days of fill values). Every-other-day sampling
  (SMMR, 1979-1987) is not a gap.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import xarray as xr

from arctic_sea_ice.grid import cell_area as grid_cell_area
from arctic_sea_ice.qc import normalize
from arctic_sea_ice.regions import Region, region_map

logger = logging.getLogger(__name__)

EXTENT_THRESHOLD = 0.15

# Fraction of a month's days that must have data for a monthly mean; both halves of
# the month must have data too.
MINIMUM_MONTH_COVERAGE = 0.25
LAST_DAY_OF_FIRST_HALF = 15

# Days of data needed on both sides of an annual minimum for it to be ``bounded``.
BOUNDED_MARGIN_DAYS = 14

# Largest spacing between a minimum and the days with data next to it that is not a gap:
# 2 days is every-other-day sampling.
MAXIMUM_NEIGHBOUR_SPACING_DAYS = 2

# Concentrations are stored as float32: 16 % becomes 0.15999999 after the unit
# conversion, below a float64 threshold of 0.16. A value at the threshold must still
# count as ice, whatever the threshold's type.
THRESHOLD_TOLERANCE = 1e-6

KM2_PER_UNIT = 1e6
UNITS = "1e6 km2"


class MetricsError(ValueError):
    """The inputs cannot produce a valid indicator."""


def _spatial_dims(da: xr.DataArray) -> list[str]:
    return [str(d) for d in da.dims if d != "time"]


def _check_grid(normalized: xr.Dataset, cell_area: xr.DataArray) -> None:
    """Concentration and cell areas must share the same horizontal grid, cell by cell.

    xarray would otherwise align them on the common coordinates and silently drop
    the cells that differ.
    """
    spatial = _spatial_dims(normalized["sic"])
    if sorted(map(str, cell_area.dims)) != sorted(spatial):
        raise MetricsError(
            f"Cell areas on dimensions {list(cell_area.dims)}, concentration on {spatial}"
        )
    try:
        xr.align(normalized["sic"], cell_area, join="exact")
    except ValueError as error:
        raise MetricsError("Cell areas and concentration are on different grids") from error


def _check_regions(normalized: xr.Dataset, regions: xr.DataArray) -> list[str]:
    """Region labels must lie on the concentration grid; returns the label order."""
    spatial = _spatial_dims(normalized["sic"])
    if sorted(map(str, regions.dims)) != sorted(spatial):
        raise MetricsError(
            f"Regions on dimensions {list(regions.dims)}, concentration on {spatial}"
        )
    try:
        xr.align(normalized["sic"], regions, join="exact")
    except ValueError as error:
        raise MetricsError("Regions and concentration are on different grids") from error
    names = [str(name) for name in regions.attrs.get("regions", np.unique(regions.values))]
    unknown = set(np.unique(regions.values)) - set(names)
    if unknown:
        raise MetricsError(f"Cells carry regions missing from the region list: {sorted(unknown)}")
    return names


def _labelled(normalized: xr.Dataset, regions: xr.DataArray | None) -> xr.DataArray | None:
    """Checked region labels, carrying their order in the ``regions`` attribute."""
    if regions is None:
        return None
    return regions.assign_attrs(regions=_check_regions(normalized, regions))


def _total(
    cell_area: xr.DataArray,
    weight: xr.DataArray,
    name: str,
    long_name: str,
    regions: xr.DataArray | None = None,
) -> xr.DataArray:
    """Daily sum of ``cell_area * weight`` over the grid, in millions of km^2.

    With ``regions`` (a label per cell, see :func:`arctic_sea_ice.regions.region_map`)
    the sum is taken per region, along a ``region`` dimension.
    """
    spatial = _spatial_dims(weight)
    weighted = cell_area * weight
    if regions is None:
        total = weighted.sum(spatial) / KM2_PER_UNIT
    else:
        names = [str(label) for label in regions.attrs["regions"]]
        labels = regions.transpose(*spatial).values.reshape(-1)
        # Explicit shape: a month without any day (e.g. April 1986) has 0 rows, from
        # which reshape cannot infer the number of cells.
        values = weighted.transpose("time", *spatial).values.reshape(
            weighted.sizes["time"], labels.size
        )
        # One pass over the data: a (cell x region) membership matrix.
        membership = (labels[:, None] == np.asarray(names)[None, :]).astype(np.float64)
        total = xr.DataArray(
            np.nan_to_num(values) @ membership / KM2_PER_UNIT,
            coords={"time": weighted["time"], "region": names},
            dims=("time", "region"),
        )
    total.name = name
    total.attrs = {"long_name": long_name, "units": UNITS}
    return total


def _check_threshold(threshold: float) -> None:
    if not 0.0 < threshold <= 1.0:
        raise MetricsError(f"Concentration threshold must be in (0, 1], got {threshold}")


def daily_extent(
    normalized: xr.Dataset,
    cell_area: xr.DataArray,
    *,
    threshold: float = EXTENT_THRESHOLD,
    regions: xr.DataArray | None = None,
) -> xr.DataArray:
    """Daily sea ice extent: area of the ocean cells with concentration >= ``threshold``.

    With ``regions`` (a label per cell) the extent is given per region.
    """
    _check_threshold(threshold)
    _check_grid(normalized, cell_area)
    regions = _labelled(normalized, regions)
    # NaN compares False: missing cells and cells outside the ocean are never ice.
    ice = normalized["sic"] >= threshold - THRESHOLD_TOLERANCE
    extent = _total(cell_area, ice, "extent", "sea ice extent", regions)
    extent.attrs.update(
        threshold=threshold,
        comment=f"Area of ocean cells with concentration >= {threshold:g}",
    )
    return extent


def daily_coverage(
    normalized: xr.Dataset, cell_area: xr.DataArray, *, regions: xr.DataArray | None = None
) -> xr.Dataset:
    """Daily ocean area and area without a valid concentration.

    ``missing_area_ice_possible`` is the part of the gaps where ice may occur (no
    ``max_ice_climo`` flag): only there can a gap lower extent or area.
    """
    _check_grid(normalized, cell_area)
    regions = _labelled(normalized, regions)
    missing = normalized["missing"]
    return xr.Dataset(
        {
            "ocean_area": _total(
                cell_area, normalized["ocean"], "ocean_area", "ocean area", regions
            ),
            "missing_area": _total(
                cell_area,
                missing,
                "missing_area",
                "ocean area without a valid concentration",
                regions,
            ),
            "missing_area_ice_possible": _total(
                cell_area,
                missing & normalized["ice_possible"],
                "missing_area_ice_possible",
                "ocean area without a valid concentration where ice is possible",
                regions,
            ),
        }
    )


def daily_area(
    normalized: xr.Dataset,
    cell_area: xr.DataArray,
    *,
    minimum_concentration: float = 0.0,
    regions: xr.DataArray | None = None,
) -> xr.DataArray:
    """Daily sea ice area: sum of cell area times concentration.

    Cells below ``minimum_concentration`` (0 by default: none) are left out. With
    ``regions`` (a label per cell) the area is given per region.
    """
    if not 0.0 <= minimum_concentration <= 1.0:
        raise MetricsError(f"Minimum concentration must be in [0, 1], got {minimum_concentration}")
    _check_grid(normalized, cell_area)
    regions = _labelled(normalized, regions)
    sic = normalized["sic"]
    if minimum_concentration > 0:
        sic = sic.where(sic >= minimum_concentration - THRESHOLD_TOLERANCE)
    # Missing cells (NaN) are left out of the sum, not counted as open water.
    area = _total(cell_area, sic.fillna(0.0), "area", "sea ice area", regions)
    area.attrs.update(
        minimum_concentration=minimum_concentration,
        comment=(
            "Sum of cell area times concentration"
            + (f", cells >= {minimum_concentration:g}" if minimum_concentration > 0 else "")
        ),
    )
    return area


def daily_indicators(
    normalized: xr.Dataset,
    cell_area: xr.DataArray,
    *,
    threshold: float = EXTENT_THRESHOLD,
    area_minimum_concentration: float = 0.0,
    regions: xr.DataArray | None = None,
) -> xr.Dataset:
    """Daily extent and area, with the ocean and missing areas that qualify them.

    Days without any valid concentration (``observed`` False) are NaN in every variable:
    a day of fill values is a missing day, not a day without ice. With ``regions`` (a
    label per cell) every variable is given per region; the regions partition the grid,
    so their sum is the total.
    """
    daily = daily_coverage(normalized, cell_area, regions=regions)
    # Assigned one by one: merging would combine (and could drop) the variables' attrs.
    daily["extent"] = daily_extent(normalized, cell_area, threshold=threshold, regions=regions)
    daily["area"] = daily_area(
        normalized,
        cell_area,
        minimum_concentration=area_minimum_concentration,
        regions=regions,
    )
    daily = daily[["extent", "area", "ocean_area", "missing_area", "missing_area_ice_possible"]]
    return daily.where(normalized["observed"])


def daily_indicators_from_files(
    paths: Iterable[Path],
    *,
    threshold: float = EXTENT_THRESHOLD,
    area_minimum_concentration: float = 0.0,
    open_dataset: Callable[[Path], xr.Dataset] = xr.open_dataset,
    regions: tuple[Region, ...] | None = None,
) -> xr.Dataset:
    """Daily indicators of a series stored as (monthly) NetCDF files, in time order.

    Each file is normalised and given its own cell areas, so files on different grids
    (e.g. the 1979-2020 record and the interim record) can be combined. For downloaded
    months pass ``open_dataset=arctic_sea_ice.ingest.open_chunk``, which drops days the
    toolbox returned from outside the requested month. A day found in two files stops
    the computation. Days without any valid concentration are dropped, with a warning:
    the series holds observed days only. With ``regions`` every variable is given per
    region, the cells of each file labelled on that file's own grid.
    """
    parts = []
    for path in paths:
        with open_dataset(path) as ds:
            labels = None
            if regions is not None:
                labels = region_map(ds["latitude"], ds["longitude"], regions)
            daily = daily_indicators(
                normalize(ds),
                grid_cell_area(ds),
                threshold=threshold,
                area_minimum_concentration=area_minimum_concentration,
                regions=labels,
            ).load()
        extent = daily["extent"]
        unobserved = extent.isnull().all([d for d in extent.dims if d != "time"]).values
        if unobserved.any():
            logger.warning(
                "%s: dropped %d day(s) without any valid concentration: %s",
                Path(path).name,
                int(unobserved.sum()),
                ", ".join(str(day)[:10] for day in daily["time"].values[unobserved]),
            )
        parts.append(daily.isel(time=np.flatnonzero(~unobserved)))
    if not parts:
        raise MetricsError("No files to compute indicators from")
    combined = xr.concat(parts, dim="time").sortby("time")
    _check_daily_time(combined)
    return combined


def _check_daily_time(daily: xr.Dataset | xr.DataArray) -> None:
    """A daily series has at most one value per calendar day, in time order."""
    if "time" not in daily.dims or daily.sizes["time"] == 0:
        raise MetricsError("A daily series needs a non-empty 'time' dimension")
    days = daily["time"].dt.floor("D").values
    if not bool(np.all(days[1:] > days[:-1])):
        raise MetricsError("The daily series must be sorted with one value per day")


def monthly_means(
    daily: xr.Dataset,
    *,
    minimum_coverage: float = MINIMUM_MONTH_COVERAGE,
) -> xr.Dataset:
    """Calendar-month means of daily indicators, with the number of days behind each.

    A month is NaN when its days with data are fewer than ``minimum_coverage`` of the
    calendar days, or when one half of the month has none. ``time`` is the first day
    of the month.
    """
    if not 0.0 < minimum_coverage <= 1.0:
        raise MetricsError(f"Minimum coverage must be in (0, 1], got {minimum_coverage}")
    # A day without values (e.g. from daily_indicators) is not a day with data.
    daily = daily.dropna("time", how="all")
    _check_daily_time(daily)
    means = daily.resample(time="MS").mean(keep_attrs=True)

    def days_per_month(selected: xr.DataArray) -> xr.DataArray:
        # Resampling gives NaN for a month without any day: that month has 0 days.
        counts = selected.resample(time="MS").sum().reindex(time=means["time"])
        return counts.fillna(0).astype(np.int64)

    with_data = xr.ones_like(daily["time"], dtype=bool)
    first_half = daily["time"].dt.day <= LAST_DAY_OF_FIRST_HALF
    n_days = days_per_month(with_data)
    both_halves = (days_per_month(first_half) > 0) & (days_per_month(~first_half) > 0)
    coverage = n_days / means["time"].dt.days_in_month
    monthly = means.where((coverage >= minimum_coverage) & both_halves)
    monthly["n_days"] = n_days.assign_attrs(long_name="days with data in the month")
    monthly.attrs = {
        "aggregation": "mean of daily values in the calendar month",
        "minimum_coverage": minimum_coverage,
        "comment": f"NaN unless both halves of the month (days 1-{LAST_DAY_OF_FIRST_HALF} "
        "and the rest) have data",
    }
    return monthly


def _trailing_mean(days: xr.DataArray, window_days: int) -> xr.DataArray:
    """Mean over the ``window_days`` calendar days ending on each day with data."""
    calendar = days.resample(time="1D").asfreq()
    smoothed = calendar.rolling(time=window_days, min_periods=1).mean()
    return smoothed.sel(time=days["time"])


def annual_minima(series: xr.DataArray, *, window_days: int = 1) -> xr.Dataset:
    """Lowest value of a daily series in each calendar year, with its date.

    With ``window_days`` > 1 the minimum is taken from a trailing mean over that many
    calendar days (days without data are skipped). ``next_to_gap`` is True when the day
    with data before or after the minimum is more than ``MAXIMUM_NEIGHBOUR_SPACING_DAYS``
    away. ``bounded`` is False when the minimum lies within ``BOUNDED_MARGIN_DAYS`` of
    either end of the series or next to a gap: the real minimum may then be missed.
    """
    if window_days < 1:
        raise MetricsError(f"The smoothing window must be at least 1 day, got {window_days}")
    _check_daily_time(series)
    days = series.assign_coords(time=series["time"].dt.floor("D"))
    if window_days > 1:
        days = _trailing_mean(days, window_days)
    days = days.dropna("time")
    if days.sizes["time"] == 0:
        raise MetricsError("The daily series has no values")

    all_days = days["time"].values
    margin = np.timedelta64(BOUNDED_MARGIN_DAYS, "D")
    spacing = np.timedelta64(MAXIMUM_NEIGHBOUR_SPACING_DAYS, "D")
    years, minima, dates, n_days, next_to_gap, bounded = [], [], [], [], [], []
    for year, group in days.groupby("time.year"):
        position = int(group.argmin("time"))
        date = group["time"].values[position]
        index = int(np.searchsorted(all_days, date))
        gap = (index > 0 and date - all_days[index - 1] > spacing) or (
            index < all_days.size - 1 and all_days[index + 1] - date > spacing
        )
        years.append(int(year))
        minima.append(float(group.values[position]))
        dates.append(date)
        n_days.append(group.sizes["time"])
        next_to_gap.append(bool(gap))
        bounded.append(bool(all_days[0] + margin <= date <= all_days[-1] - margin) and not gap)

    name = series.attrs.get("long_name", series.name)
    return xr.Dataset(
        {
            "minimum": (
                "year",
                np.asarray(minima),
                {
                    **series.attrs,
                    "long_name": f"annual minimum of daily {name}",
                    "window_days": window_days,
                },
            ),
            "date": ("year", np.asarray(dates, dtype="datetime64[ns]")),
            "n_days": ("year", np.asarray(n_days), {"long_name": "days with data in the year"}),
            "next_to_gap": (
                "year",
                np.asarray(next_to_gap),
                {"long_name": "more than one day without data next to the minimum"},
            ),
            "bounded": (
                "year",
                np.asarray(bounded),
                {
                    "long_name": f"data extend {BOUNDED_MARGIN_DAYS} days around the minimum, "
                    "without a gap next to it"
                },
            ),
        },
        coords={"year": np.asarray(years)},
    )
