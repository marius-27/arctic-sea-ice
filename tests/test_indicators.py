"""End-to-end checks of the indicators: raw concentration -> QC -> cell areas -> metrics.

Synthetic grids have ice in latitude bands whose edges fall on cell edges, so every
indicator equals a sum of spherical caps, known exactly: the area north of latitude
phi is 2 pi R^2 (1 - sin phi). Tests marked ``data`` read files downloaded into
``data/raw`` and are skipped when they are absent (as in CI).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.grid import AUTHALIC_EARTH_RADIUS_KM, cell_area
from arctic_sea_ice.ingest import open_chunk
from arctic_sea_ice.metrics import (
    KM2_PER_UNIT,
    annual_minima,
    daily_area,
    daily_extent,
    daily_indicators,
    daily_indicators_from_files,
    monthly_means,
)
from arctic_sea_ice.qc import StatusFlag, normalize

R = AUTHALIC_EARTH_RADIUS_KM
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CDR = "OSISAF-GLO-SEAICE_CONC_TIMESERIES-NH-LA-OBS"
ICDR = "OSISAF-GLO-SEAICE_CONC_CONT_TIMESERIES-NH-LA-OBS"


def cap(latitude: float) -> float:
    """Area north of ``latitude``, in millions of km^2."""
    return 2 * np.pi * R**2 * (1 - np.sin(np.radians(latitude))) / KM2_PER_UNIT


def band(south: float, north: float) -> float:
    return cap(south) - cap(north)


# --- Synthetic latitude-longitude grid ------------------------------------------------

STEP = 0.5
LAT = np.arange(30 + STEP / 2, 90, STEP)  # cell edges on whole and half degrees
LON = np.arange(-180, 180, STEP)


def _rows(south: float, north: float) -> np.ndarray:
    return (south < LAT) & (north > LAT)


def _arctic() -> xr.Dataset:
    """Full ice north of 80 N, 50 % at 70-80 N, 10 % at 60-70 N, open water south.

    Land at 50-55 N. A gap where ice is possible at 75-76 N, and a gap at 45-46 N
    flagged as climatologically ice-free.
    """
    conc = np.zeros((LAT.size, LON.size))
    flags = np.zeros((LAT.size, LON.size), dtype=np.float32)
    conc[_rows(80, 90)] = 100.0
    conc[_rows(70, 80)] = 50.0
    conc[_rows(60, 70)] = 10.0
    conc[_rows(50, 55)], flags[_rows(50, 55)] = np.nan, StatusFlag.LAND
    conc[_rows(75, 76)] = np.nan
    conc[_rows(45, 46)], flags[_rows(45, 46)] = np.nan, StatusFlag.MAX_ICE_CLIMO

    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {
            "ice_conc": (dims, conc[None], {"units": "%"}),
            "status_flag": (dims, flags[None]),
        },
        coords={
            "time": np.array(["2012-09-01"], dtype="datetime64[ns]"),
            "latitude": LAT,
            "longitude": LON,
        },
    )


@pytest.fixture(scope="module")
def arctic() -> xr.Dataset:
    ds = _arctic()
    return daily_indicators(normalize(ds), cell_area(ds)).isel(time=0)


def test_extent_is_the_area_of_cells_at_or_above_15_percent(arctic: xr.Dataset) -> None:
    # Cells at 50 % and 100 % count fully; the gap at 75-76 N is left out.
    assert float(arctic["extent"]) == pytest.approx(cap(70) - band(75, 76), rel=1e-9)


def test_area_weights_each_band_by_its_concentration(arctic: xr.Dataset) -> None:
    expected = cap(80) + 0.5 * (band(70, 80) - band(75, 76)) + 0.1 * band(60, 70)

    assert float(arctic["area"]) == pytest.approx(expected, rel=1e-6)


def test_ocean_and_missing_areas(arctic: xr.Dataset) -> None:
    assert float(arctic["ocean_area"]) == pytest.approx(cap(40) - band(50, 55), rel=1e-9)
    assert float(arctic["missing_area"]) == pytest.approx(band(75, 76) + band(45, 46), rel=1e-9)
    # Only the 75-76 N gap can hide ice.
    assert float(arctic["missing_area_ice_possible"]) == pytest.approx(band(75, 76), rel=1e-9)


@pytest.mark.parametrize(
    ("threshold", "south_edge"), [(0.10, 60), (0.15, 70), (0.20, 70), (0.6, 80)]
)
def test_extent_follows_the_threshold(threshold: float, south_edge: float) -> None:
    ds = _arctic()
    extent = daily_extent(normalize(ds), cell_area(ds), threshold=threshold)

    gap = band(75, 76) if south_edge < 76 else 0.0
    assert float(extent[0]) == pytest.approx(cap(south_edge) - gap, rel=1e-9)


def test_area_is_below_extent_unless_the_ice_is_compact() -> None:
    ds = _arctic()
    normalized, areas = normalize(ds), cell_area(ds)

    extent = float(daily_extent(normalized, areas)[0])
    area = float(daily_area(normalized, areas, minimum_concentration=0.15)[0])

    assert area < extent
    # The difference is the open water inside the 50 % band.
    assert extent - area == pytest.approx(0.5 * (band(70, 80) - band(75, 76)), rel=1e-6)


# --- Synthetic equal-area projected grid ------------------------------------------


def test_indicators_on_an_equal_area_projected_grid() -> None:
    # 25 km cells (625 km^2), as on EASE-Grid 2.0: 100 cells at 30 %, 50 at 100 %.
    size = 20
    x = xr.DataArray(np.arange(size) * 25.0, dims="xc", attrs={"units": "km"})
    y = xr.DataArray(np.arange(size) * 25.0, dims="yc", attrs={"units": "km"})
    conc = np.zeros((1, size, size))
    conc[0].flat[:100] = 30.0
    conc[0].flat[100:150] = 100.0
    ds = xr.Dataset(
        {"ice_conc": (("time", "yc", "xc"), conc, {"units": "%"})},
        coords={
            "time": np.array(["2012-09-01"], dtype="datetime64[ns]"),
            "yc": y,
            "xc": x,
            "latitude": (("yc", "xc"), np.full((size, size), 80.0)),
        },
    )

    daily = daily_indicators(
        normalize(ds, flags=None), cell_area(ds, equal_area_projection=True)
    ).isel(time=0)

    assert float(daily["extent"]) == pytest.approx(150 * 625 / KM2_PER_UNIT)
    assert float(daily["area"]) == pytest.approx((100 * 0.3 + 50) * 625 / KM2_PER_UNIT)


# --- Synthetic daily series in monthly files ----------------------------------------

COARSE = 1.0
COARSE_LAT = np.arange(40 + COARSE / 2, 90, COARSE)
COARSE_LON = np.arange(-180, 180, 10 * COARSE)


def _ice_edge(day: int) -> int:
    """Latitude of the ice edge on day ``day`` of September: furthest north (85) on the 15th."""
    return 85 - abs(day - 15)


def _write_september(path: Path) -> Path:
    days = list(range(1, 31))
    conc = np.zeros((len(days), COARSE_LAT.size, COARSE_LON.size))
    for i, day in enumerate(days):
        conc[i, _ice_edge(day) < COARSE_LAT] = 100.0
    time = np.array([f"2012-09-{d:02d}T12:00" for d in days], dtype="datetime64[ns]")
    dims = ("time", "latitude", "longitude")
    xr.Dataset(
        {
            "ice_conc": (dims, conc, {"units": "%"}),
            "status_flag": (dims, np.zeros(conc.shape, dtype=np.float32)),
        },
        coords={"time": time, "latitude": COARSE_LAT, "longitude": COARSE_LON},
    ).to_netcdf(path, engine="h5netcdf")
    return path


def test_monthly_mean_and_annual_minimum_from_files(tmp_path: Path) -> None:
    daily = daily_indicators_from_files([_write_september(tmp_path / "2012-09.nc")])

    expected = [cap(_ice_edge(day)) for day in range(1, 31)]
    assert daily["extent"].values.tolist() == pytest.approx(expected, rel=1e-9)

    monthly = monthly_means(daily)
    assert monthly["extent"].values.tolist() == pytest.approx([np.mean(expected)], rel=1e-9)
    assert monthly["n_days"].values.tolist() == [30]

    minima = annual_minima(daily["extent"])
    assert minima["minimum"].values.tolist() == pytest.approx([cap(85)], rel=1e-9)
    assert minima["date"].dt.strftime("%Y-%m-%d").values.tolist() == ["2012-09-15"]
    # A daily minimum is lower than the monthly mean of the same month.
    assert float(minima["minimum"][0]) < float(monthly["extent"][0])


# --- Downloaded data --------------------------------------------------------------


def _month(dataset_id: str, year: int, month: int) -> Path:
    path = (
        RAW / dataset_id / "202003" / "default" / f"{year}" / f"{dataset_id}_{year}-{month:02d}.nc"
    )
    if not path.is_file():
        pytest.skip(f"{path.name} not downloaded")
    return path


def _daily(*months: tuple[str, int, int]) -> xr.Dataset:
    return daily_indicators_from_files(
        [_month(*month) for month in months], open_dataset=open_chunk
    )


@pytest.mark.data
def test_real_september_and_march_extents_are_plausible() -> None:
    september = monthly_means(_daily((CDR, 2012, 9)))
    march = monthly_means(_daily((CDR, 2012, 3)))

    # Published September 2012 mean: about 3.6 million km^2; March: about 15.
    # This record misses a coastal strip, so values are somewhat lower.
    assert 3.0 < float(september["extent"][0]) < 4.0
    assert 13.0 < float(march["extent"][0]) < 16.0
    # Compact winter pack vs. loose summer ice.
    assert 0.85 < float(march["area"][0] / march["extent"][0]) < 0.95
    assert 0.65 < float(september["area"][0] / september["extent"][0]) < 0.85


@pytest.mark.data
def test_area_is_below_extent_every_real_day() -> None:
    daily = _daily((CDR, 2012, 9), (CDR, 2012, 3))

    assert bool((daily["area"] < daily["extent"]).all())


@pytest.mark.data
def test_september_2012_is_below_september_2007() -> None:
    minima = annual_minima(_daily((CDR, 2007, 9), (CDR, 2012, 9))["extent"])

    assert float(minima["minimum"].sel(year=2012)) < float(minima["minimum"].sel(year=2007))


@pytest.mark.data
def test_days_of_fill_values_are_dropped_not_counted_as_zero() -> None:
    # The interim record has fill values only on 2024-09-12..17, at the minimum.
    daily = _daily((ICDR, 2024, 9))

    assert daily.sizes["time"] == 24
    assert not bool(daily["time"].dt.day.isin(range(12, 18)).any())
    assert float(daily["extent"].min()) > 3.0


@pytest.mark.data
def test_month_without_data_is_empty_after_reading() -> None:
    # April 1986 has no data; the downloaded file holds 1986-03-28 instead.
    with open_chunk(_month(CDR, 1986, 4)) as ds:
        assert ds.sizes["time"] == 0


@pytest.mark.data
def test_no_jump_at_the_transition_between_records() -> None:
    daily = _daily((CDR, 2020, 12), (ICDR, 2021, 1))
    last_cdr = daily.sel(time="2020-12-31").isel(time=0)
    first_icdr = daily.sel(time="2021-01-01").isel(time=0)

    # Day-to-day changes in early winter are a few tenths of a percent.
    for name in ("extent", "area"):
        assert float(first_icdr[name]) == pytest.approx(float(last_cdr[name]), rel=0.01)
    # The coastal gaps where ice is possible are nearly the same in both records.
    assert float(first_icdr["missing_area_ice_possible"]) == pytest.approx(
        float(last_cdr["missing_area_ice_possible"]), rel=0.05
    )


@pytest.mark.data
def test_2024_minimum_next_to_the_gap_is_flagged() -> None:
    # The lowest day before the fill values of 2024-09-12..17 may not be the minimum.
    daily = _daily((ICDR, 2024, 8), (ICDR, 2024, 9), (ICDR, 2024, 10))

    minima = annual_minima(daily["extent"])

    assert minima["date"].dt.strftime("%Y-%m-%d").values.tolist() == ["2024-09-11"]
    assert minima["next_to_gap"].values.tolist() == [True]
    assert minima["bounded"].values.tolist() == [False]
