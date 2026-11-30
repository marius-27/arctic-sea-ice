"""Tests for the trend estimators on series with known slopes.

scipy.stats.linregress serves as an independent reference for the OLS fit.
"""

import numpy as np
import pytest
import xarray as xr
from scipy import stats

from arctic_sea_ice.metrics import UNITS
from arctic_sea_ice.trends import (
    CONFIDENCE,
    MINIMUM_YEARS,
    TrendError,
    mann_kendall,
    ols_trend,
    theil_sen_trend,
    yearly_series,
)

YEARS = np.arange(1979, 2025)


def _series(values, years=YEARS) -> xr.DataArray:
    return xr.DataArray(
        np.asarray(values, dtype=float),
        coords={"year": np.asarray(years)},
        dims="year",
        attrs={"units": UNITS},
    )


def _noisy(slope: float = -0.08, sigma: float = 0.4, seed: int = 0) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    return _series(7.0 + slope * (YEARS - 1979) + rng.normal(0, sigma, YEARS.size))


# --- OLS ----------------------------------------------------------------------------


def test_exact_line_gives_its_slope_and_a_zero_width_interval() -> None:
    trend = ols_trend(_series(7.0 - 0.08 * (YEARS - 1979)))

    assert trend.slope == pytest.approx(-0.08)
    assert trend.slope_per_decade == pytest.approx(-0.8)
    assert trend.low == pytest.approx(trend.high)
    assert trend.intercept == pytest.approx(7.0 + 0.08 * 1979)
    assert trend.p_value == 0.0
    assert trend.method == "ols"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ols_matches_scipy_linregress(seed: int) -> None:
    series = _noisy(seed=seed)
    reference = stats.linregress(YEARS, series.values)

    trend = ols_trend(series)

    assert trend.slope == pytest.approx(reference.slope)
    assert trend.intercept == pytest.approx(reference.intercept)
    assert trend.p_value == pytest.approx(reference.pvalue)
    half_width = stats.t.ppf(0.975, YEARS.size - 2) * reference.stderr
    assert trend.high - trend.slope == pytest.approx(half_width)
    assert trend.slope - trend.low == pytest.approx(half_width)


def test_confidence_level_sets_the_interval_width() -> None:
    series = _noisy()

    wide = ols_trend(series, confidence=0.99)
    default = ols_trend(series)

    assert default.confidence == CONFIDENCE == 0.95
    assert wide.high - wide.low > default.high - default.low


@pytest.mark.parametrize("confidence", [0.0, 1.0, 95.0])
def test_invalid_confidence_is_rejected(confidence: float) -> None:
    with pytest.raises(TrendError, match="Confidence"):
        ols_trend(_noisy(), confidence=confidence)


def test_flat_noisy_series_has_no_significant_trend() -> None:
    trend = ols_trend(_noisy(slope=0.0, seed=3))

    assert not trend.significant()
    assert trend.low < 0 < trend.high
    assert trend.p_value > 0.05


def test_strong_decline_is_significant() -> None:
    trend = ols_trend(_noisy(slope=-0.08, sigma=0.3))

    assert trend.significant()
    assert trend.high < 0
    assert trend.p_value < 0.001


# --- Periods and gaps ---------------------------------------------------------------


def test_period_is_fixed_by_its_first_and_last_year() -> None:
    values = 7.0 - 0.08 * (YEARS - 1979)
    values[YEARS > 2010] += 5.0  # outside the period: must not count

    trend = ols_trend(_series(values), start=1979, end=2010)

    assert trend.slope == pytest.approx(-0.08)
    assert (trend.first_year, trend.last_year, trend.n_years) == (1979, 2010, 32)


def test_years_without_a_value_are_left_out_and_reported() -> None:
    values = 7.0 - 0.08 * (YEARS - 1979)
    values[[7, 8]] = np.nan  # e.g. 1986 and 1987

    trend = ols_trend(_series(values))

    assert trend.slope == pytest.approx(-0.08)
    assert trend.n_years == YEARS.size - 2
    assert trend.missing_years == (1986, 1987)


def test_too_few_years_are_rejected() -> None:
    years = np.arange(2020, 2020 + MINIMUM_YEARS - 1)

    with pytest.raises(TrendError, match="years with a value"):
        ols_trend(_series(np.arange(years.size), years))


def test_series_must_be_along_unique_increasing_years() -> None:
    with pytest.raises(TrendError, match="along 'year'"):
        ols_trend(_series(np.ones(YEARS.size)).rename(year="time"))
    with pytest.raises(TrendError, match="increasing"):
        ols_trend(_series(np.ones(YEARS.size), YEARS[::-1]))


# --- Units and records --------------------------------------------------------------


def test_percent_per_decade_of_a_reference_mean() -> None:
    trend = ols_trend(_series(7.0 - 0.08 * (YEARS - 1979)))

    assert trend.percent_per_decade(6.4) == pytest.approx(-12.5)
    with pytest.raises(TrendError, match="positive"):
        trend.percent_per_decade(0.0)


def test_record_holds_slopes_per_decade_and_units() -> None:
    values = 7.0 - 0.08 * (YEARS - 1979)
    values[0] = np.nan

    record = ols_trend(_series(values)).as_record()

    assert record["slope_per_decade"] == pytest.approx(-0.8)
    assert record["low_per_decade"] == pytest.approx(-0.8)
    assert record["missing_years"] == [1979]
    assert record["units"] == UNITS
    assert record["first_year"] == 1980


# --- Yearly series from monthly means -----------------------------------------------


def test_yearly_series_picks_one_calendar_month() -> None:
    time = np.arange("1979-01", "1982-01", dtype="datetime64[M]").astype("datetime64[ns]")
    monthly = xr.DataArray(
        np.arange(time.size, dtype=float),
        coords={"time": time},
        dims="time",
        attrs={"units": UNITS},
    )

    september = yearly_series(monthly, 9)

    assert september.dims == ("year",)
    assert september["year"].values.tolist() == [1979, 1980, 1981]
    assert september.values.tolist() == [8.0, 20.0, 32.0]
    assert september.attrs == {"units": UNITS, "month": 9}


def test_yearly_series_keeps_other_dimensions_for_selection() -> None:
    time = np.arange("1979-01", "1981-01", dtype="datetime64[M]").astype("datetime64[ns]")
    monthly = xr.DataArray(
        np.ones((time.size, 2)),
        coords={"time": time, "region": ["a", "b"]},
        dims=("time", "region"),
    )

    march = yearly_series(monthly, 3)

    assert dict(march.sizes) == {"year": 2, "region": 2}
    assert march.sel(region="a").dims == ("year",)


@pytest.mark.parametrize("month", [0, 13])
def test_invalid_month_is_rejected(month: int) -> None:
    monthly = xr.DataArray([1.0], coords={"time": [np.datetime64("2000-01-01", "ns")]}, dims="time")

    with pytest.raises(TrendError, match="Month"):
        yearly_series(monthly, month)


# --- Theil-Sen ----------------------------------------------------------------------


def test_theil_sen_exact_line() -> None:
    trend = theil_sen_trend(_series(7.0 - 0.08 * (YEARS - 1979)))

    assert trend.method == "theil_sen"
    assert trend.slope == pytest.approx(-0.08)
    assert trend.low == pytest.approx(-0.08)
    assert trend.high == pytest.approx(-0.08)
    assert trend.p_value < 1e-10


def test_theil_sen_resists_an_extreme_year() -> None:
    # One extreme year (like 2012) pulls the least squares line, not the median slope.
    values = 7.0 - 0.08 * (YEARS - 1979) + 0.01 * np.sin(YEARS)
    values[YEARS == 2023] -= 4.0
    series = _series(values)

    robust = theil_sen_trend(series)
    least_squares = ols_trend(series)

    assert robust.slope == pytest.approx(-0.08, abs=0.002)
    assert abs(least_squares.slope + 0.08) > 10 * abs(robust.slope + 0.08)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_theil_sen_interval_brackets_the_slope(seed: int) -> None:
    series = _noisy(seed=seed)
    reference = stats.theilslopes(series.values, YEARS, alpha=0.95)

    trend = theil_sen_trend(series)

    assert trend.low < trend.slope < trend.high
    assert (trend.slope, trend.low, trend.high) == pytest.approx(
        (reference.slope, reference.low_slope, reference.high_slope)
    )


def test_theil_sen_leaves_out_years_without_a_value() -> None:
    values = 7.0 - 0.08 * (YEARS - 1979)
    values[[7, 8]] = np.nan

    trend = theil_sen_trend(_series(values), start=1980, end=2020)

    assert trend.slope == pytest.approx(-0.08)
    assert trend.missing_years == (1986, 1987)
    assert (trend.first_year, trend.last_year, trend.n_years) == (1980, 2020, 39)


def test_theil_sen_rejects_an_invalid_confidence() -> None:
    with pytest.raises(TrendError, match="Confidence"):
        theil_sen_trend(_noisy(), confidence=1.5)


# --- Mann-Kendall -------------------------------------------------------------------


def test_mann_kendall_by_hand() -> None:
    result = mann_kendall(_series([1.0, 2.0, 3.0, 4.0, 5.0], np.arange(2000, 2005)))

    # S = 10 rising pairs; Var(S) = 5 * 4 * 15 / 18; Z = (10 - 1) / sqrt(Var).
    assert result.s == 10
    assert result.variance == pytest.approx(300 / 18)
    assert result.z == pytest.approx(9 / np.sqrt(300 / 18))
    assert result.p_value == pytest.approx(0.02749, abs=1e-5)
    assert result.tau == 1.0
    assert result.n_years == 5


def test_mann_kendall_with_ties() -> None:
    result = mann_kendall(_series([1.0, 1.0, 2.0, 2.0, 3.0], np.arange(2000, 2005)))

    # Equal pairs count 0; each pair of ties lowers the variance by 2 * 1 * 9.
    assert result.s == 8
    assert result.variance == pytest.approx((300 - 2 * 18) / 18)


def test_mann_kendall_of_a_falling_series_is_negative() -> None:
    result = mann_kendall(_series([5.0, 4.0, 3.0, 2.0, 1.0], np.arange(2000, 2005)))

    assert result.s == -10
    assert result.z == pytest.approx(-9 / np.sqrt(300 / 18))
    assert result.tau == -1.0


def test_mann_kendall_of_a_constant_series_finds_nothing() -> None:
    result = mann_kendall(_series(np.full(10, 3.0), np.arange(2000, 2010)))

    assert (result.s, result.z, result.p_value) == (0, 0.0, 1.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mann_kendall_tau_matches_scipy_without_ties(seed: int) -> None:
    series = _noisy(seed=seed)

    assert mann_kendall(series).tau == pytest.approx(
        stats.kendalltau(YEARS, series.values).statistic
    )


def test_mann_kendall_separates_a_decline_from_noise() -> None:
    assert mann_kendall(_noisy(slope=-0.08, sigma=0.3)).p_value < 0.001
    assert mann_kendall(_noisy(slope=0.0, seed=3)).p_value > 0.05


def test_mann_kendall_follows_the_period() -> None:
    values = np.concatenate([np.arange(20.0), np.arange(20.0, 0.0, -1.0)])
    series = _series(values, np.arange(1980, 2020))

    assert mann_kendall(series, end=1999).s > 0
    assert mann_kendall(series, start=2000).s < 0
