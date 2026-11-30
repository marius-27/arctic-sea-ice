"""Tests for the daily series built from files and their monthly and annual aggregates.

Daily series are synthetic, at 12:00 UTC as in the OSI SAF files, with known means,
minima and dates; gaps mimic the real record (every other day in 1979-1987, two days
in December 1987, the interim record ending on 2025-09-29).
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.metrics import (
    MINIMUM_MONTH_COVERAGE,
    UNITS,
    MetricsError,
    annual_minima,
    daily_indicators_from_files,
    monthly_means,
)
from arctic_sea_ice.regions import Region

LATITUDE = [60.0, 70.0]
LONGITUDE = [0.0, 10.0, 20.0]


def _iso(da: xr.DataArray) -> list[str]:
    return da.dt.strftime("%Y-%m-%d").values.tolist()


# --- Daily series from files --------------------------------------------------------


def _write_month(
    path: Path, days: list[str], conc_percent: float, *, longitude: list[float] = LONGITUDE
) -> Path:
    """One file on a small grid, uniform concentration, no flags."""
    time = np.asarray(days, dtype="datetime64[D]").astype("datetime64[ns]")
    shape = (time.size, len(LATITUDE), len(longitude))
    dims = ("time", "latitude", "longitude")
    xr.Dataset(
        {
            "ice_conc": (dims, np.full(shape, conc_percent), {"units": "%"}),
            "status_flag": (dims, np.zeros(shape, dtype=np.float32)),
        },
        coords={
            "time": time + np.timedelta64(12, "h"),
            "latitude": LATITUDE,
            "longitude": longitude,
        },
    ).to_netcdf(path, engine="h5netcdf")
    return path


def test_daily_series_from_files_on_different_grids(tmp_path: Path) -> None:
    # Like the 2020/2021 transition: two files on different grids, given out of order.
    later = _write_month(tmp_path / "b.nc", ["2021-01-01"], 50.0, longitude=[0.0, 20.0])
    earlier = _write_month(tmp_path / "a.nc", ["2020-12-30", "2020-12-31"], 50.0)

    daily = daily_indicators_from_files([later, earlier])

    assert _iso(daily["time"]) == ["2020-12-30", "2020-12-31", "2021-01-01"]
    # Each file gets its own cell areas: 3 x 10-degree vs. 2 x 20-degree columns.
    extent = daily["extent"].values
    assert extent[2] == pytest.approx(extent[1] * 40 / 30, rel=1e-9)
    assert daily["area"].values.tolist() == pytest.approx((extent / 2).tolist(), rel=1e-6)
    assert daily["extent"].attrs["units"] == UNITS


def test_daily_series_options_reach_every_file(tmp_path: Path) -> None:
    path = _write_month(tmp_path / "a.nc", ["2020-12-31"], 12.0)

    assert float(daily_indicators_from_files([path])["extent"][0]) == 0.0
    assert float(daily_indicators_from_files([path], threshold=0.1)["extent"][0]) > 0.0
    area = daily_indicators_from_files([path], area_minimum_concentration=0.15)["area"]
    assert float(area[0]) == 0.0


def test_overlapping_files_are_rejected(tmp_path: Path) -> None:
    first = _write_month(tmp_path / "a.nc", ["2020-12-30", "2020-12-31"], 50.0)
    second = _write_month(tmp_path / "b.nc", ["2020-12-31"], 50.0)

    with pytest.raises(MetricsError, match="one value per day"):
        daily_indicators_from_files([first, second])


def test_no_files_is_an_error() -> None:
    with pytest.raises(MetricsError, match="No files"):
        daily_indicators_from_files([])


# --- Monthly means ------------------------------------------------------------------


def _daily(days: np.ndarray | list[str], values: np.ndarray | list[float]) -> xr.Dataset:
    time = np.asarray(days, dtype="datetime64[D]").astype("datetime64[ns]")
    return xr.Dataset(
        {"extent": ("time", np.asarray(values, dtype=float), {"units": UNITS})},
        coords={"time": time + np.timedelta64(12, "h")},
    )


def _month_days(month: str, step: int = 1) -> np.ndarray:
    start = np.datetime64(f"{month}-01", "D")
    end = (np.datetime64(month, "M") + np.timedelta64(1, "M")).astype("datetime64[D]")
    return np.arange(start, end, np.timedelta64(step, "D"))


def test_monthly_mean_of_daily_values() -> None:
    days = np.concatenate([_month_days("2012-01"), _month_days("2012-02")])
    daily = _daily(days, np.arange(1, days.size + 1))
    daily["area"] = (daily["extent"] / 2).assign_attrs(units=UNITS)

    monthly = monthly_means(daily)

    # January: mean of 1..31; February (29 days in 2012): mean of 32..60.
    assert monthly["extent"].values.tolist() == pytest.approx([16.0, 46.0])
    assert monthly["area"].values.tolist() == pytest.approx([8.0, 23.0])
    assert monthly["n_days"].values.tolist() == [31, 29]
    assert _iso(monthly["time"]) == ["2012-01-01", "2012-02-01"]
    assert monthly["extent"].attrs["units"] == UNITS


@pytest.mark.parametrize(("month", "count"), [("1979-01", 16), ("1979-02", 14), ("1979-04", 15)])
def test_every_other_day_months_have_a_mean(month: str, count: int) -> None:
    # The SMMR era (1979-1987) has data every other day: about half of each month.
    days = _month_days(month, step=2)

    monthly = monthly_means(_daily(days, np.full(days.size, 7.0)))

    assert monthly["n_days"].values.tolist() == [count]
    assert monthly["extent"].values.tolist() == [7.0]


def test_month_with_too_few_days_has_no_mean() -> None:
    # December 1987: data on the 1st and 2nd only. January 1988: from the 13th (19 days).
    december = np.array(["1987-12-01", "1987-12-02"], dtype="datetime64[D]")
    days = np.concatenate([december, _month_days("1988-01")[12:]])

    monthly = monthly_means(_daily(days, np.full(days.size, 10.0)))

    assert monthly["n_days"].values.tolist() == [2, 19]
    assert np.isnan(monthly["extent"].values[0])
    assert monthly["extent"].values[1] == 10.0


def test_missing_days_are_not_filled() -> None:
    # 20 of 31 days, all at 10: the mean is 10, not 10 * 20 / 31.
    days = _month_days("2012-03")[:20]

    assert monthly_means(_daily(days, np.full(20, 10.0)))["extent"].values.tolist() == [10.0]


def test_a_month_without_data_inside_the_series_is_nan() -> None:
    days = np.concatenate([_month_days("2012-01"), _month_days("2012-03")])

    monthly = monthly_means(_daily(days, np.ones(days.size)))

    assert monthly["n_days"].values.tolist() == [31, 0, 31]
    assert np.isnan(monthly["extent"].values[1])


def _some_days(month: str, days: list[int]) -> np.ndarray:
    return np.array([f"{month}-{day:02d}" for day in days], dtype="datetime64[D]")


@pytest.mark.parametrize(
    ("month", "days", "has_mean"),
    [
        # Real SMMR months with an extra gap (as downloaded).
        ("1980-03", [5, 7, 9, 11, 13, 15, 23, 25, 27, 29, 31], True),
        ("1984-08", [1, 3, 5, 7, 9, 11, 25, 27, 29, 31], True),
        ("1987-01", [2, 16, 18, 20, 22, 24, 26, 28, 30], True),
        # The last week only: a June mean of it would be biased low by the melt.
        ("1986-06", [24, 26, 28, 30], False),
        # Enough days, but all in the first half.
        ("2012-01", list(range(1, 16)), False),
    ],
)
def test_month_needs_a_quarter_of_its_days_in_both_halves(
    month: str, days: list[int], has_mean: bool
) -> None:
    monthly = monthly_means(_daily(_some_days(month, days), np.full(len(days), 5.0)))

    assert monthly["n_days"].values.tolist() == [len(days)]
    assert bool(monthly["extent"].values[0] == 5.0) is has_mean


def test_minimum_coverage_is_configurable() -> None:
    # 8 of 31 days (26 %), in both halves.
    daily = _daily(_some_days("2012-01", [1, 2, 3, 4, 28, 29, 30, 31]), np.ones(8))

    assert monthly_means(daily)["extent"].values[0] == 1.0
    assert np.isnan(monthly_means(daily, minimum_coverage=0.3)["extent"].values[0])
    assert monthly_means(daily).attrs["minimum_coverage"] == MINIMUM_MONTH_COVERAGE == 0.25


@pytest.mark.parametrize("coverage", [0.0, -0.5, 1.5])
def test_invalid_minimum_coverage_is_rejected(coverage: float) -> None:
    with pytest.raises(MetricsError, match="coverage"):
        monthly_means(_daily(_month_days("2012-01"), np.ones(31)), minimum_coverage=coverage)


@pytest.mark.parametrize(
    "days",
    [
        ["2012-01-02", "2012-01-01"],  # unsorted
        ["2012-01-01", "2012-01-01"],  # duplicate day
    ],
)
def test_daily_series_must_be_sorted_without_duplicates(days: list[str]) -> None:
    with pytest.raises(MetricsError, match="one value per day"):
        monthly_means(_daily(days, [1.0, 2.0]))


# --- Annual minima ------------------------------------------------------------------


def _position(days: np.ndarray, day: str) -> int:
    return int(np.flatnonzero(days == np.datetime64(day))[0])


def _seasonal(years: list[int], minima: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Whole years at 15, with a V-shaped dip to each year's minimum on 15 September."""
    days = np.arange(f"{years[0]}-01-01", f"{years[-1] + 1}-01-01", dtype="datetime64[D]")
    values = np.full(days.size, 15.0)
    for year, minimum in zip(years, minima, strict=True):
        centre = _position(days, f"{year}-09-15")
        for offset in range(-30, 31):
            values[centre + offset] = minimum + (15.0 - minimum) * abs(offset) / 30
    return days, values


def test_annual_minimum_and_its_date() -> None:
    days, values = _seasonal([2010, 2011, 2012], [4.9, 4.6, 3.4])

    minima = annual_minima(_daily(days, values)["extent"])

    assert minima["year"].values.tolist() == [2010, 2011, 2012]
    assert minima["minimum"].values.tolist() == pytest.approx([4.9, 4.6, 3.4])
    assert _iso(minima["date"]) == ["2010-09-15", "2011-09-15", "2012-09-15"]
    assert minima["n_days"].values.tolist() == [365, 365, 366]
    assert minima["bounded"].values.tolist() == [True, True, True]
    assert minima["minimum"].attrs["units"] == UNITS
    assert minima["minimum"].attrs["window_days"] == 1


def test_trailing_mean_smooths_a_one_day_dip() -> None:
    days, values = _seasonal([2012], [15.0])
    values[_position(days, "2012-09-15")] = 0.0
    series = _daily(days, values)["extent"]

    raw = annual_minima(series)
    smoothed = annual_minima(series, window_days=5)

    assert raw["minimum"].values.tolist() == [0.0]
    # Each 5-day window holding the dip averages it with four days at 15.
    assert smoothed["minimum"].values.tolist() == pytest.approx([12.0])
    assert _iso(smoothed["date"]) == ["2012-09-15"]
    assert smoothed["minimum"].attrs["window_days"] == 5


def test_trailing_mean_skips_days_without_data() -> None:
    # Every other day (SMMR): a 5-day window holds two or three days with data.
    days = np.arange("1980-01-01", "1981-01-01", 2, dtype="datetime64[D]")
    values = np.full(days.size, 6.0)
    values[_position(days, "1980-09-13")] = 0.0

    smoothed = annual_minima(_daily(days, values)["extent"], window_days=5)

    # The window ending on 1980-09-13 holds 09-09, 09-11 and 09-13: (6 + 6 + 0) / 3.
    assert smoothed["minimum"].values.tolist() == pytest.approx([4.0])
    assert smoothed["n_days"].values.tolist() == [days.size]


def test_minimum_at_the_end_of_the_series_is_not_bounded() -> None:
    # Like 2025: the data stop on 2025-09-29 while the ice is still shrinking.
    days = np.arange("2024-01-01", "2025-09-30", dtype="datetime64[D]")
    values = np.linspace(15.0, 4.0, days.size)
    values[:366] = _seasonal([2024], [4.3])[1]

    minima = annual_minima(_daily(days, values)["extent"])

    assert minima["bounded"].values.tolist() == [True, False]
    assert _iso(minima["date"])[1] == "2025-09-29"


def test_minimum_well_inside_a_partial_year_is_bounded() -> None:
    # A minimum on 09-10 with data up to 09-29 (19 days later) can be trusted.
    days = np.arange("2025-01-01", "2025-09-30", dtype="datetime64[D]")
    values = np.full(days.size, 15.0)
    values[_position(days, "2025-09-10")] = 4.5

    minima = annual_minima(_daily(days, values)["extent"])

    assert minima["bounded"].values.tolist() == [True]
    assert minima["n_days"].values.tolist() == [272]


def test_minimum_at_the_start_of_the_series_is_not_bounded() -> None:
    days = _month_days("2012-01")

    minima = annual_minima(_daily(days, np.arange(31.0))["extent"])

    assert minima["bounded"].values.tolist() == [False]


@pytest.mark.parametrize("window", [0, -5])
def test_invalid_window_is_rejected(window: int) -> None:
    with pytest.raises(MetricsError, match="window"):
        annual_minima(_daily(_month_days("2012-01"), np.ones(31))["extent"], window_days=window)


def test_a_file_without_days_adds_nothing(tmp_path: Path) -> None:
    # April 1986 has no data: once the wrong day is dropped, its file is empty.
    march = _write_month(tmp_path / "a.nc", ["1986-03-28"], 50.0)
    april = _write_month(tmp_path / "b.nc", ["1986-03-28"], 50.0)

    def open_without_days(path: Path) -> xr.Dataset:
        ds = xr.open_dataset(path)
        return ds.isel(time=slice(0, 0)) if path == april else ds

    daily = daily_indicators_from_files([march, april], open_dataset=open_without_days)

    assert _iso(daily["time"]) == ["1986-03-28"]


def test_days_without_data_are_dropped_from_the_series(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _write_month(tmp_path / "a.nc", ["2024-09-11", "2024-09-12", "2024-09-18"], 40.0)
    with xr.open_dataset(path) as ds:
        emptied = ds.load()
    emptied["ice_conc"][1] = np.nan
    emptied["status_flag"][1] = np.nan
    emptied.to_netcdf(tmp_path / "b.nc", engine="h5netcdf")

    with caplog.at_level("WARNING", logger="arctic_sea_ice.metrics"):
        daily = daily_indicators_from_files([tmp_path / "b.nc"])

    assert _iso(daily["time"]) == ["2024-09-11", "2024-09-18"]
    assert bool(daily["extent"].notnull().all())
    assert "2024-09-12" in caplog.text


def test_monthly_means_do_not_count_days_without_values() -> None:
    days = _month_days("2012-01")
    values = np.full(days.size, 3.0)
    values[:25] = np.nan  # only 6 days with values, all in the second half

    monthly = monthly_means(_daily(days, values))

    assert monthly["n_days"].values.tolist() == [6]
    assert np.isnan(monthly["extent"].values[0])


# --- Regional series ----------------------------------------------------------------


def _west() -> tuple[Region, ...]:
    ring = np.array([[-1.0, 50.0], [15.0, 50.0], [15.0, 80.0], [-1.0, 80.0], [-1.0, 50.0]])
    return (Region("west", "West", 1, (ring,)),)


def test_regional_series_from_files_on_different_grids(tmp_path: Path) -> None:
    december = _write_month(tmp_path / "a.nc", ["2020-12-31"], 50.0)
    january = _write_month(tmp_path / "b.nc", ["2021-01-01"], 50.0, longitude=[0.0, 20.0])

    total = daily_indicators_from_files([december, january])
    regional = daily_indicators_from_files([december, january], regions=_west())

    assert regional["region"].values.tolist() == ["west", "other"]
    # Each file labels its own grid: 2 of 3 columns, then 1 of 2 columns are west.
    west = regional["extent"].sel(region="west").values
    assert west.tolist() == pytest.approx(
        [total["extent"].values[0] * 2 / 3, total["extent"].values[1] / 2]
    )
    assert regional["extent"].sum("region").values.tolist() == pytest.approx(
        total["extent"].values.tolist()
    )


def test_unobserved_days_are_dropped_from_regional_series(tmp_path: Path) -> None:
    path = _write_month(tmp_path / "a.nc", ["2024-09-11", "2024-09-12"], 40.0)
    with xr.open_dataset(path) as ds:
        emptied = ds.load()
    emptied["ice_conc"][1] = np.nan
    emptied["status_flag"][1] = np.nan
    emptied.to_netcdf(tmp_path / "b.nc", engine="h5netcdf")

    daily = daily_indicators_from_files([tmp_path / "b.nc"], regions=_west())

    assert _iso(daily["time"]) == ["2024-09-11"]


def test_monthly_means_per_region() -> None:
    days = _month_days("2012-01")
    daily = xr.Dataset(
        {"extent": (("time", "region"), np.tile([1.0, 3.0], (days.size, 1)), {"units": UNITS})},
        coords={
            "time": days.astype("datetime64[ns]") + np.timedelta64(12, "h"),
            "region": ["a", "b"],
        },
    )

    monthly = monthly_means(daily)

    assert monthly["extent"].sel(region="b").values.tolist() == [3.0]
    assert monthly["n_days"].values.tolist() == [31]


# --- Minima next to gaps ------------------------------------------------------------


def _with_dip(days: np.ndarray, day: str) -> xr.DataArray:
    values = np.full(days.size, 15.0)
    values[_position(days, day)] = 4.0
    return _daily(days, values)["extent"]


def test_minimum_just_before_a_gap_is_not_bounded() -> None:
    # Like 2024: the minimum on 09-11, then no data until 09-18.
    days = np.arange("2024-01-01", "2024-12-31", dtype="datetime64[D]")
    days = days[(days < np.datetime64("2024-09-12")) | (days > np.datetime64("2024-09-17"))]

    minima = annual_minima(_with_dip(days, "2024-09-11"))

    assert minima["next_to_gap"].values.tolist() == [True]
    assert minima["bounded"].values.tolist() == [False]


def test_minimum_just_after_a_gap_is_not_bounded() -> None:
    days = np.arange("2024-01-01", "2024-12-31", dtype="datetime64[D]")
    days = days[(days < np.datetime64("2024-09-12")) | (days > np.datetime64("2024-09-17"))]

    minima = annual_minima(_with_dip(days, "2024-09-18"))

    assert minima["next_to_gap"].values.tolist() == [True]


@pytest.mark.parametrize("missing", [[], ["1980-09-13"]])
def test_single_missing_days_are_not_gaps(missing: list[str]) -> None:
    # Every other day (SMMR), or one day missing in a daily record.
    step = 2 if not missing else 1
    days = np.arange("1980-01-01", "1981-01-01", step, dtype="datetime64[D]")
    days = days[~np.isin(days, np.asarray(missing, dtype="datetime64[D]"))]

    minima = annual_minima(_with_dip(days, "1980-09-14" if missing else "1980-09-13"))

    assert minima["next_to_gap"].values.tolist() == [False]
    assert minima["bounded"].values.tolist() == [True]


def test_a_file_without_days_adds_nothing_to_regional_series(tmp_path: Path) -> None:
    # April 1986 again, now with regions: an empty month must not break the sums.
    march = _write_month(tmp_path / "a.nc", ["1986-03-28"], 50.0)
    april = _write_month(tmp_path / "b.nc", ["1986-03-28"], 50.0)

    def open_without_days(path: Path) -> xr.Dataset:
        ds = xr.open_dataset(path)
        return ds.isel(time=slice(0, 0)) if path == april else ds

    daily = daily_indicators_from_files(
        [march, april], open_dataset=open_without_days, regions=_west()
    )

    assert _iso(daily["time"]) == ["1986-03-28"]
    assert daily["extent"].dims == ("time", "region")
