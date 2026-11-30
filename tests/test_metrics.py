"""Tests for the sea ice indicators on small grids with hand-computable values.

Cell areas are whole millions of km^2, so every indicator is a small exact number in the
output unit (1e6 km^2).
"""

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.metrics import (
    EXTENT_THRESHOLD,
    UNITS,
    MetricsError,
    daily_area,
    daily_coverage,
    daily_extent,
    daily_indicators,
)
from arctic_sea_ice.qc import StatusFlag, normalize

NAN = np.nan
LAND = int(StatusFlag.LAND)
CLIMO = int(StatusFlag.MAX_ICE_CLIMO)

LATITUDE = [60.0, 70.0]
LONGITUDE = [0.0, 10.0, 20.0]

# Cell areas in millions of km^2.
AREA = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

# Day 1: threshold edge cases (exactly 15 %, just below) and a missing ocean value.
# Day 2: land with no value, a missing value where ice is impossible, 10-30 % ice.
CONC = [
    [[15.0, 14.9, NAN], [100.0, 0.0, 50.0]],
    [[NAN, 20.0, 10.0], [NAN, 16.0, 30.0]],
]
FLAGS = [
    [[0, 0, 0], [0, 0, 0]],
    [[LAND, 0, 0], [CLIMO, 0, 0]],
]


def _dataset(conc=CONC, flags=FLAGS) -> xr.Dataset:
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {
            "ice_conc": (dims, np.asarray(conc, dtype=float), {"units": "%"}),
            "status_flag": (dims, np.asarray(flags, dtype=np.float32)),
        },
        coords={
            "time": np.array(["2012-09-01", "2012-09-02"], dtype="datetime64[ns]"),
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
        },
    )


def _area(latitude=LATITUDE, longitude=LONGITUDE) -> xr.DataArray:
    return xr.DataArray(
        np.asarray(AREA) * 1e6,
        coords={"latitude": latitude, "longitude": longitude},
        dims=("latitude", "longitude"),
        attrs={"units": "km2"},
    )


@pytest.fixture
def normalized() -> xr.Dataset:
    return normalize(_dataset())


# --- Extent -------------------------------------------------------------------------


def test_extent_sums_cells_at_or_above_15_percent(normalized: xr.Dataset) -> None:
    extent = daily_extent(normalized, _area())

    # Day 1: 15 % (1) + 100 % (4) + 50 % (6). Day 2: 20 % (2) + 16 % (5) + 30 % (6).
    assert extent.values.tolist() == pytest.approx([11.0, 13.0])
    assert extent.dims == ("time",)


def test_default_threshold_is_15_percent() -> None:
    assert EXTENT_THRESHOLD == 0.15


@pytest.mark.parametrize("percent", [10.0, 15.0, 16.0, 20.0, 21.0])
def test_cell_exactly_at_the_threshold_counts_as_ice(percent: float) -> None:
    conc = np.zeros((2, 2, 3))
    conc[:, 0, 0] = percent
    normalized = normalize(_dataset(conc, np.zeros((2, 2, 3))))

    extent = daily_extent(normalized, _area(), threshold=percent / 100)

    assert extent.values.tolist() == [1.0, 1.0]


@pytest.mark.parametrize("threshold", [0.16, np.float64(0.16)])
def test_float32_rounding_below_the_threshold_still_counts(threshold: float) -> None:
    # 16 % stored as float32 is slightly below 0.16; a float64 threshold (e.g. from
    # numpy) is compared in float64 and would miss it without the tolerance.
    conc = np.zeros((2, 2, 3))
    conc[:, 0, 0] = 16.0
    normalized = normalize(_dataset(conc, np.zeros((2, 2, 3))))
    assert float(normalized["sic"][0, 0, 0]) < 0.16

    extent = daily_extent(normalized, _area(), threshold=threshold)

    assert extent.values.tolist() == [1.0, 1.0]


@pytest.mark.parametrize(("threshold", "expected"), [(0.10, [13.0, 16.0]), (0.20, [10.0, 8.0])])
def test_threshold_is_configurable(
    normalized: xr.Dataset, threshold: float, expected: list[float]
) -> None:
    extent = daily_extent(normalized, _area(), threshold=threshold)

    assert extent.values.tolist() == pytest.approx(expected)
    assert extent.attrs["threshold"] == threshold


@pytest.mark.parametrize("threshold", [0.0, -0.15, 1.5, 15.0])
def test_invalid_threshold_is_rejected(normalized: xr.Dataset, threshold: float) -> None:
    with pytest.raises(MetricsError, match="threshold"):
        daily_extent(normalized, _area(), threshold=threshold)


def test_missing_cells_are_never_ice_and_never_open_water(normalized: xr.Dataset) -> None:
    # Filling the gap with full ice would raise the extent: the gap was left out,
    # not counted as ice and not counted as open water.
    conc = np.asarray(CONC)
    conc[0, 0, 2] = 100.0
    filled = daily_extent(normalize(_dataset(conc)), _area())

    assert filled.values[0] == daily_extent(normalized, _area()).values[0] + 3.0


def test_extent_has_units_and_definition(normalized: xr.Dataset) -> None:
    extent = daily_extent(normalized, _area())

    assert extent.name == "extent"
    assert extent.attrs["units"] == UNITS == "1e6 km2"
    assert "0.15" in extent.attrs["comment"]


# --- Grid consistency ---------------------------------------------------------------


def test_cell_areas_on_another_grid_are_rejected(normalized: xr.Dataset) -> None:
    shifted = _area(longitude=[0.0, 10.0, 20.1])

    with pytest.raises(MetricsError, match="different grids"):
        daily_extent(normalized, shifted)


def test_cell_areas_on_other_dimensions_are_rejected(normalized: xr.Dataset) -> None:
    projected = _area().rename({"latitude": "yc", "longitude": "xc"})

    with pytest.raises(MetricsError, match="dimensions"):
        daily_extent(normalized, projected)


# --- Coverage -----------------------------------------------------------------------


def test_coverage_reports_ocean_and_missing_area(normalized: xr.Dataset) -> None:
    coverage = daily_coverage(normalized, _area())

    # Day 2: the land cell (1) is not ocean.
    assert coverage["ocean_area"].values.tolist() == pytest.approx([21.0, 20.0])
    # Day 1: one gap (3). Day 2: one gap (4), where ice is climatologically impossible.
    assert coverage["missing_area"].values.tolist() == pytest.approx([3.0, 4.0])
    assert coverage["missing_area_ice_possible"].values.tolist() == pytest.approx([3.0, 0.0])


def test_coverage_variables_have_units(normalized: xr.Dataset) -> None:
    coverage = daily_coverage(normalized, _area())

    assert {da.attrs["units"] for da in coverage.data_vars.values()} == {UNITS}


# --- Area ---------------------------------------------------------------------------


def test_area_weights_cell_area_by_concentration(normalized: xr.Dataset) -> None:
    area = daily_area(normalized, _area())

    # Day 1: 0.15*1 + 0.149*2 + 1.0*4 + 0.0*5 + 0.5*6 (the gap, 3, is left out).
    # Day 2: 0.20*2 + 0.10*3 + 0.16*5 + 0.30*6 (land and the gap are left out).
    assert area.values.tolist() == pytest.approx([7.448, 3.3], rel=1e-6)
    assert area.name == "area"
    assert area.attrs["units"] == UNITS


def test_area_below_15_percent_can_be_left_out(normalized: xr.Dataset) -> None:
    area = daily_area(normalized, _area(), minimum_concentration=0.15)

    assert area.values.tolist() == pytest.approx([7.15, 3.0], rel=1e-6)
    assert area.attrs["minimum_concentration"] == 0.15


@pytest.mark.parametrize("minimum", [-0.1, 1.5, 15.0])
def test_invalid_minimum_concentration_is_rejected(normalized: xr.Dataset, minimum: float) -> None:
    with pytest.raises(MetricsError, match="Minimum concentration"):
        daily_area(normalized, _area(), minimum_concentration=minimum)


def test_area_never_exceeds_extent_and_differs_from_it(normalized: xr.Dataset) -> None:
    extent = daily_extent(normalized, _area())
    area = daily_area(normalized, _area(), minimum_concentration=EXTENT_THRESHOLD)

    assert bool((area <= extent).all())
    assert bool((area < extent).all())


def test_area_equals_extent_for_full_ice_cover() -> None:
    normalized = normalize(_dataset(np.full((2, 2, 3), 100.0), np.zeros((2, 2, 3))))

    extent = daily_extent(normalized, _area())
    area = daily_area(normalized, _area())

    assert area.values.tolist() == pytest.approx(extent.values.tolist())
    assert extent.values.tolist() == pytest.approx([21.0, 21.0])


def test_missing_cells_add_no_area(normalized: xr.Dataset) -> None:
    conc = np.asarray(CONC)
    conc[0, 0, 2] = 0.0  # the gap of day 1 becomes open water

    assert daily_area(normalize(_dataset(conc)), _area()).values[0] == pytest.approx(
        daily_area(normalized, _area()).values[0]
    )


# --- All daily indicators -----------------------------------------------------------


def test_daily_indicators_keep_extent_and_area_separate(normalized: xr.Dataset) -> None:
    daily = daily_indicators(normalized, _area())

    assert set(daily.data_vars) == {
        "extent",
        "area",
        "ocean_area",
        "missing_area",
        "missing_area_ice_possible",
    }
    assert daily["extent"].values.tolist() == pytest.approx([11.0, 13.0])
    assert daily["area"].values.tolist() == pytest.approx([7.448, 3.3], rel=1e-6)
    assert all(da.attrs["units"] == UNITS for da in daily.data_vars.values())
    assert daily["extent"].attrs["threshold"] == EXTENT_THRESHOLD


def test_daily_indicators_pass_their_options_on(normalized: xr.Dataset) -> None:
    daily = daily_indicators(normalized, _area(), threshold=0.2, area_minimum_concentration=0.15)

    assert daily["extent"].values.tolist() == pytest.approx([10.0, 8.0])
    assert daily["area"].values.tolist() == pytest.approx([7.15, 3.0], rel=1e-6)


def test_day_without_data_is_missing_not_ice_free() -> None:
    conc = np.asarray(CONC, dtype=float)
    flags = np.asarray(FLAGS, dtype=np.float32)
    conc[1], flags[1] = NAN, NAN

    daily = daily_indicators(normalize(_dataset(conc, flags)), _area())

    assert daily["extent"].values[0] == pytest.approx(11.0)
    # Not an extent of 0, nor the whole domain counted as missing ocean.
    for name in daily.data_vars:
        assert np.isnan(daily[name].values[1]), name


# --- Regions ------------------------------------------------------------------------


def _labels(names=("a", "b"), values=(("a", "a", "b"), ("b", "b", "a"))) -> xr.DataArray:
    return xr.DataArray(
        np.asarray(values),
        coords={"latitude": LATITUDE, "longitude": LONGITUDE},
        dims=("latitude", "longitude"),
        attrs={"regions": list(names)},
    )


def test_extent_per_region(normalized: xr.Dataset) -> None:
    extent = daily_extent(normalized, _area(), regions=_labels())

    assert extent.dims == ("time", "region")
    assert extent["region"].values.tolist() == ["a", "b"]
    # Day 1: a = 15 % (1) + 50 % (6), b = 100 % (4). Day 2: a = 2 + 6, b = 5.
    assert extent.values.ravel().tolist() == pytest.approx([7.0, 4.0, 8.0, 5.0])


def test_regions_sum_to_the_total(normalized: xr.Dataset) -> None:
    total = daily_indicators(normalized, _area())
    regional = daily_indicators(normalized, _area(), regions=_labels())

    for name in total.data_vars:
        assert regional[name].dims == ("time", "region"), name
        assert regional[name].sum("region").values.tolist() == pytest.approx(
            total[name].values.tolist()
        ), name


def test_region_without_cells_is_zero(normalized: xr.Dataset) -> None:
    area = daily_area(normalized, _area(), regions=_labels(names=("a", "b", "c")))

    assert area.sel(region="c").values.tolist() == [0.0, 0.0]


def test_cells_of_an_unlisted_region_are_rejected(normalized: xr.Dataset) -> None:
    with pytest.raises(MetricsError, match="missing from the region list"):
        daily_extent(normalized, _area(), regions=_labels(names=("a",)))


def test_regions_on_another_grid_are_rejected(normalized: xr.Dataset) -> None:
    shifted = _labels().assign_coords(longitude=[0.0, 10.0, 20.1])

    with pytest.raises(MetricsError, match="different grids"):
        daily_coverage(normalized, _area(), regions=shifted)


def test_region_order_defaults_to_sorted_labels(normalized: xr.Dataset) -> None:
    labels = _labels(values=(("b", "b", "a"), ("a", "a", "b")))
    del labels.attrs["regions"]

    extent = daily_extent(normalized, _area(), regions=labels)

    assert extent["region"].values.tolist() == ["a", "b"]


def test_unobserved_day_is_missing_in_every_region() -> None:
    conc = np.asarray(CONC, dtype=float)
    flags = np.asarray(FLAGS, dtype=np.float32)
    conc[1], flags[1] = NAN, NAN

    daily = daily_indicators(normalize(_dataset(conc, flags)), _area(), regions=_labels())

    assert bool(daily["extent"].isel(time=1).isnull().all())
    assert bool(daily["extent"].isel(time=0).notnull().all())
