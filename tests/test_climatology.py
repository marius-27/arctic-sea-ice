"""Tests for the 1991-2020 monthly climatology on series with known statistics.

The synthetic extent of month m in year y is 10 + m + 0.1 (y - 1991): over the
baseline its mean is 10 + m + 1.45 and its sample standard deviation is
0.1 * sqrt(30 * 31 / 12). Years outside the baseline hold values far away, so any
leak into the statistics shows.
"""

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.climatology import (
    BASELINE_END,
    BASELINE_START,
    MINIMUM_BASELINE_FRACTION,
    MINIMUM_MEAN_FOR_PERCENT,
    ClimatologyError,
    monthly_anomalies,
    monthly_climatology,
)
from arctic_sea_ice.metrics import UNITS

TREND_STD = 0.1 * np.sqrt(30 * 31 / 12)


def _monthly(first_year: int = 1989, last_year: int = 2022) -> xr.Dataset:
    time = np.arange(f"{first_year}-01", f"{last_year + 1}-01", dtype="datetime64[M]")
    years = time.astype("datetime64[Y]").astype(int) + 1970
    months = time.astype(int) % 12 + 1
    extent = 10.0 + months + 0.1 * (years - 1991)
    outside = (years < 1991) | (years > 2020)
    extent[outside] = 1000.0
    return xr.Dataset(
        {
            "extent": ("time", extent, {"units": UNITS, "long_name": "sea ice extent"}),
            "area": ("time", extent / 2, {"units": UNITS, "long_name": "sea ice area"}),
            "n_days": ("time", np.full(time.size, 30)),
        },
        coords={"time": time.astype("datetime64[ns]")},
    )


def test_baseline_is_1991_2020() -> None:
    assert (BASELINE_START, BASELINE_END) == (1991, 2020)


def test_mean_and_std_of_each_calendar_month() -> None:
    climatology = monthly_climatology(_monthly())

    months = np.arange(1, 13)
    assert climatology["month"].values.tolist() == months.tolist()
    assert climatology["extent_mean"].values.tolist() == pytest.approx(10 + months + 1.45)
    assert climatology["extent_std"].values.tolist() == pytest.approx([TREND_STD] * 12)
    assert climatology["area_mean"].values.tolist() == pytest.approx((10 + months + 1.45) / 2)
    assert climatology["extent_n_years"].values.tolist() == [30] * 12


def test_bookkeeping_variables_get_no_climatology() -> None:
    climatology = monthly_climatology(_monthly())

    assert not any(str(name).startswith("n_days") for name in climatology.data_vars)


def test_units_and_baseline_are_recorded() -> None:
    climatology = monthly_climatology(_monthly())

    assert climatology["extent_mean"].attrs["units"] == UNITS
    assert climatology["extent_std"].attrs["units"] == UNITS
    assert "1991-2020" in climatology["extent_mean"].attrs["long_name"]
    assert climatology.attrs["baseline"] == "1991-2020"


def test_variables_without_units_keep_none() -> None:
    monthly = _monthly()
    monthly["extent"].attrs.pop("units")

    assert "units" not in monthly_climatology(monthly)["extent_mean"].attrs


def test_empty_months_are_left_out() -> None:
    monthly = _monthly()
    # Six Marches of the baseline without a mean (as for months with too few days).
    march = monthly["time"].dt.month == 3
    years = monthly["time"].dt.year
    monthly["extent"] = monthly["extent"].where(~(march & (years <= 1996)))

    climatology = monthly_climatology(monthly)

    assert int(climatology["extent_n_years"].sel(month=3)) == 24
    assert float(climatology["extent_mean"].sel(month=3)) == pytest.approx(
        10 + 3 + 0.1 * 14.5 + 0.3
    )


def test_month_with_too_few_baseline_years_has_no_climatology() -> None:
    monthly = _monthly()
    march = monthly["time"].dt.month == 3
    years = monthly["time"].dt.year
    monthly["extent"] = monthly["extent"].where(~(march & (years <= 1997)))

    climatology = monthly_climatology(monthly)

    # 23 of 30 years: below 80 %.
    assert int(climatology["extent_n_years"].sel(month=3)) == 23
    assert np.isnan(float(climatology["extent_mean"].sel(month=3)))
    assert np.isnan(float(climatology["extent_std"].sel(month=3)))
    assert climatology.attrs["minimum_years"] == 24
    assert MINIMUM_BASELINE_FRACTION == 0.8


def test_calendar_month_absent_from_the_baseline() -> None:
    monthly = _monthly()
    monthly = monthly.isel(time=(monthly["time"].dt.month != 2).values)

    climatology = monthly_climatology(monthly)

    assert climatology.sizes["month"] == 12
    assert int(climatology["extent_n_years"].sel(month=2)) == 0
    assert np.isnan(float(climatology["extent_mean"].sel(month=2)))


def test_other_dimensions_are_kept() -> None:
    monthly = _monthly()
    regional = xr.concat([monthly, monthly * 2], dim="region").assign_coords(
        region=["barents", "kara"]
    )
    regional["extent"].attrs["units"] = UNITS

    climatology = monthly_climatology(regional)

    assert dict(climatology["extent_mean"].sizes) == {"region": 2, "month": 12}
    assert float(climatology["extent_mean"].sel(region="kara", month=1)) == pytest.approx(
        2 * (11 + 1.45)
    )


def test_a_different_baseline_can_be_chosen() -> None:
    climatology = monthly_climatology(_monthly(), start=1991, end=2000)

    assert climatology["extent_mean"].sel(month=1).item() == pytest.approx(11 + 0.45)
    assert climatology.attrs["baseline"] == "1991-2000"


@pytest.mark.parametrize(("first", "last"), [(1995, 2022), (1979, 2015)])
def test_series_must_span_the_whole_baseline(first: int, last: int) -> None:
    with pytest.raises(ClimatologyError, match="baseline"):
        monthly_climatology(_monthly(first, last))


def test_invalid_baseline_is_rejected() -> None:
    with pytest.raises(ClimatologyError, match="before"):
        monthly_climatology(_monthly(), start=2020, end=1991)


@pytest.mark.parametrize("fraction", [0.0, 1.5])
def test_invalid_minimum_fraction_is_rejected(fraction: float) -> None:
    with pytest.raises(ClimatologyError, match="fraction"):
        monthly_climatology(_monthly(), minimum_fraction=fraction)


# --- Anomalies ----------------------------------------------------------------------


def test_anomaly_is_the_departure_from_the_month_mean() -> None:
    monthly = _monthly()

    anomalies = monthly_anomalies(monthly, monthly_climatology(monthly))

    # Inside the baseline: 0.1 (y - 1991) - 1.45 for every month.
    september_2012 = anomalies.sel(time="2012-09-01")
    assert float(september_2012["extent_anomaly"]) == pytest.approx(0.1 * 21 - 1.45)
    assert float(september_2012["extent_percent_anomaly"]) == pytest.approx(
        100 * (0.1 * 21 - 1.45) / (10 + 9 + 1.45)
    )
    # Outside it the values are compared with the same baseline.
    assert float(anomalies["extent_anomaly"].sel(time="2022-03-01")) == pytest.approx(
        1000 - (10 + 3 + 1.45)
    )
    assert anomalies["extent_anomaly"].attrs["units"] == UNITS
    assert anomalies["extent_percent_anomaly"].attrs["units"] == "%"
    assert anomalies.attrs["baseline"] == "1991-2020"


def test_every_indicator_gets_anomalies_and_bookkeeping_none() -> None:
    monthly = _monthly()

    anomalies = monthly_anomalies(monthly, monthly_climatology(monthly))

    assert set(anomalies.data_vars) == {
        "extent_anomaly",
        "extent_percent_anomaly",
        "area_anomaly",
        "area_percent_anomaly",
    }
    assert anomalies.sizes["time"] == monthly.sizes["time"]


def test_months_without_a_value_or_a_climatology_have_no_anomaly() -> None:
    monthly = _monthly()
    years, months = monthly["time"].dt.year, monthly["time"].dt.month
    monthly["extent"] = monthly["extent"].where(~((months == 3) & (years <= 1997)))
    monthly["extent"] = monthly["extent"].where(~((months == 9) & (years == 2012)))

    anomalies = monthly_anomalies(monthly, monthly_climatology(monthly))

    # No March climatology (23 of 30 years); September 2012 itself is empty.
    assert bool(anomalies["extent_anomaly"].sel(time=months == 3).isnull().all())
    assert np.isnan(float(anomalies["extent_anomaly"].sel(time="2012-09-01")))
    assert bool(anomalies["extent_anomaly"].sel(time=months == 4).notnull().all())


def test_percent_anomaly_needs_a_baseline_mean_of_some_ice() -> None:
    monthly = _monthly()
    # A region without ice in September: mean 0 in the baseline, a little ice later.
    september = monthly["time"].dt.month == 9
    monthly["area"] = monthly["area"].where(~september, 0.0)
    monthly["area"].loc[{"time": "2022-09-01"}] = 0.2

    anomalies = monthly_anomalies(monthly, monthly_climatology(monthly))

    assert float(anomalies["area_anomaly"].sel(time="2022-09-01")) == pytest.approx(0.2)
    assert np.isnan(float(anomalies["area_percent_anomaly"].sel(time="2022-09-01")))
    assert MINIMUM_MEAN_FOR_PERCENT == 0.01


def test_regions_are_matched_by_label() -> None:
    monthly = _monthly()
    regional = xr.concat([monthly, monthly * 2], dim="region").assign_coords(
        region=["barents", "kara"]
    )
    climatology = monthly_climatology(regional)

    anomalies = monthly_anomalies(regional.sel(region=["kara", "barents"]), climatology)

    assert anomalies["region"].values.tolist() == ["kara", "barents"]
    kara = anomalies["extent_anomaly"].sel(region="kara", time="2012-09-01")
    assert float(kara) == pytest.approx(2 * (0.1 * 21 - 1.45))


def test_region_without_a_climatology_is_an_error() -> None:
    monthly = _monthly()
    regional = xr.concat([monthly, monthly], dim="region").assign_coords(region=["a", "b"])
    climatology = monthly_climatology(regional.sel(region=["a"]))

    with pytest.raises(ClimatologyError, match="no climatology for region"):
        monthly_anomalies(regional, climatology)


def test_series_and_climatology_on_different_dimensions_are_rejected() -> None:
    monthly = _monthly()
    regional = xr.concat([monthly, monthly], dim="region").assign_coords(region=["a", "b"])

    with pytest.raises(ClimatologyError, match="climatology on"):
        monthly_anomalies(regional, monthly_climatology(monthly))


def test_series_without_any_climatology_is_rejected() -> None:
    monthly = _monthly()
    climatology = monthly_climatology(monthly).rename({"extent_mean": "x", "area_mean": "y"})

    with pytest.raises(ClimatologyError, match="No indicator"):
        monthly_anomalies(monthly, climatology)
