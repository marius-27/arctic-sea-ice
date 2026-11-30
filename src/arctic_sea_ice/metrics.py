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
"""

from __future__ import annotations

import xarray as xr

EXTENT_THRESHOLD = 0.15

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


def _total(
    cell_area: xr.DataArray, weight: xr.DataArray, name: str, long_name: str
) -> xr.DataArray:
    """Daily sum of ``cell_area * weight`` over the grid, in millions of km^2."""
    total = (cell_area * weight).sum(_spatial_dims(weight)) / KM2_PER_UNIT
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
) -> xr.DataArray:
    """Daily sea ice extent: area of the ocean cells with concentration >= ``threshold``."""
    _check_threshold(threshold)
    _check_grid(normalized, cell_area)
    # NaN compares False: missing cells and cells outside the ocean are never ice.
    ice = normalized["sic"] >= threshold - THRESHOLD_TOLERANCE
    extent = _total(cell_area, ice, "extent", "sea ice extent")
    extent.attrs.update(
        threshold=threshold,
        comment=f"Area of ocean cells with concentration >= {threshold:g}",
    )
    return extent


def daily_coverage(normalized: xr.Dataset, cell_area: xr.DataArray) -> xr.Dataset:
    """Daily ocean area and area without a valid concentration.

    ``missing_area_ice_possible`` is the part of the gaps where ice may occur (no
    ``max_ice_climo`` flag): only there can a gap lower extent or area.
    """
    _check_grid(normalized, cell_area)
    missing = normalized["missing"]
    return xr.Dataset(
        {
            "ocean_area": _total(cell_area, normalized["ocean"], "ocean_area", "ocean area"),
            "missing_area": _total(
                cell_area, missing, "missing_area", "ocean area without a valid concentration"
            ),
            "missing_area_ice_possible": _total(
                cell_area,
                missing & normalized["ice_possible"],
                "missing_area_ice_possible",
                "ocean area without a valid concentration where ice is possible",
            ),
        }
    )


def daily_area(
    normalized: xr.Dataset,
    cell_area: xr.DataArray,
    *,
    minimum_concentration: float = 0.0,
) -> xr.DataArray:
    """Daily sea ice area: sum of cell area times concentration.

    Cells below ``minimum_concentration`` (0 by default: none) are left out.
    """
    if not 0.0 <= minimum_concentration <= 1.0:
        raise MetricsError(f"Minimum concentration must be in [0, 1], got {minimum_concentration}")
    _check_grid(normalized, cell_area)
    sic = normalized["sic"]
    if minimum_concentration > 0:
        sic = sic.where(sic >= minimum_concentration - THRESHOLD_TOLERANCE)
    # Missing cells (NaN) are left out of the sum, not counted as open water.
    area = _total(cell_area, sic.fillna(0.0), "area", "sea ice area")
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
) -> xr.Dataset:
    """Daily extent and area, with the ocean and missing areas that qualify them."""
    daily = daily_coverage(normalized, cell_area)
    # Assigned one by one: merging would combine (and could drop) the variables' attrs.
    daily["extent"] = daily_extent(normalized, cell_area, threshold=threshold)
    daily["area"] = daily_area(
        normalized, cell_area, minimum_concentration=area_minimum_concentration
    )
    return daily[["extent", "area", "ocean_area", "missing_area", "missing_area_ice_possible"]]
