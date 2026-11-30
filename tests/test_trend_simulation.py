"""Synthetic series with a known slope: do the estimators recover it, and do the 95 %
intervals contain it about 95 % of the time?

Each simulation draws 400 series of 46 years (as 1979-2024) with a fixed seed, so the
results are reproducible. With 400 draws a true coverage of 95 % is observed between
about 93 % and 97 %; the bounds below leave room for that sampling error. Persistent
noise (AR(1), phi = 0.6) shows why the autocorrelation correction is needed.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.metrics import UNITS, monthly_means
from arctic_sea_ice.trends import (
    autocorrelation_sensitivity,
    ols_trend,
    theil_sen_trend,
    yearly_series,
)

YEARS = np.arange(1979, 2025)
SLOPE = -0.075  # per year, close to the September decline
DRAWS = 400


def _ar1(phi: float, rng: np.random.Generator, sigma: float = 0.45) -> np.ndarray:
    noise = rng.normal(0, sigma, YEARS.size)
    out = np.empty(YEARS.size)
    out[0] = noise[0] / np.sqrt(1 - phi**2)
    for i in range(1, YEARS.size):
        out[i] = phi * out[i - 1] + noise[i]
    return out


def _simulate(phi: float) -> dict[str, list[tuple[float, bool]]]:
    """Slope and whether the interval holds the true slope, per method and draw."""
    rng = np.random.default_rng(2026)
    results: dict[str, list[tuple[float, bool]]] = {}
    for _ in range(DRAWS):
        series = xr.DataArray(
            7.0 + SLOPE * (YEARS - 1979) + _ar1(phi, rng),
            coords={"year": YEARS},
            dims="year",
            attrs={"units": UNITS},
        )
        for trend in autocorrelation_sensitivity(series):
            results.setdefault(trend.method, []).append(
                (trend.slope, trend.low <= SLOPE <= trend.high)
            )
    return results


@pytest.fixture(scope="module")
def independent() -> dict[str, list[tuple[float, bool]]]:
    return _simulate(0.0)


@pytest.fixture(scope="module")
def persistent() -> dict[str, list[tuple[float, bool]]]:
    return _simulate(0.6)


def _coverage(results: list[tuple[float, bool]]) -> float:
    return float(np.mean([inside for _, inside in results]))


def _mean_slope(results: list[tuple[float, bool]]) -> float:
    return float(np.mean([slope for slope, _ in results]))


@pytest.mark.parametrize("method", ["ols", "theil_sen"])
@pytest.mark.parametrize("noise", ["independent", "persistent"])
def test_slopes_are_recovered_on_average(
    method: str, noise: str, request: pytest.FixtureRequest
) -> None:
    results = request.getfixturevalue(noise)[method]

    # Standard error of the mean over 400 draws is below 0.001 per year.
    assert _mean_slope(results) == pytest.approx(SLOPE, abs=0.002)


@pytest.mark.parametrize("method", ["ols", "ols_ar1", "theil_sen", "theil_sen_ar1"])
def test_intervals_cover_95_percent_for_independent_noise(
    method: str, independent: dict[str, list[tuple[float, bool]]]
) -> None:
    assert 0.91 <= _coverage(independent[method]) <= 0.98


@pytest.mark.parametrize("method", ["ols", "theil_sen"])
def test_plain_intervals_are_too_narrow_for_persistent_noise(
    method: str, persistent: dict[str, list[tuple[float, bool]]]
) -> None:
    # Observed: about two thirds instead of 95 %.
    assert _coverage(persistent[method]) < 0.80


@pytest.mark.parametrize("method", ["ols", "theil_sen"])
def test_corrected_intervals_recover_most_of_the_coverage(
    method: str, persistent: dict[str, list[tuple[float, bool]]]
) -> None:
    plain = _coverage(persistent[method])
    corrected = _coverage(persistent[f"{method}_ar1"])

    # Observed: about 90 %. The AR(1) corrections are known to stay slightly liberal.
    assert corrected >= 0.85
    assert corrected >= plain + 0.15


def test_the_slope_of_a_synthetic_daily_series_is_reproduced() -> None:
    # The whole chain: daily values -> monthly means -> September of each year -> trend.
    days = np.arange("1979-01-01", "2025-01-01", dtype="datetime64[D]")
    year = days.astype("datetime64[Y]").astype(int) + 1970
    day_of_year = (days - days.astype("datetime64[Y]")).astype(int)
    seasonal = 4.0 * np.cos(2 * np.pi * day_of_year / 365.25)  # low in summer
    extent = 11.0 + seasonal + SLOPE * (year - 1979)
    daily = xr.Dataset(
        {"extent": ("time", extent, {"units": UNITS})},
        coords={"time": days.astype("datetime64[ns]") + np.timedelta64(12, "h")},
    )

    september = yearly_series(monthly_means(daily)["extent"], 9)
    trends = [ols_trend(september), theil_sen_trend(september)]

    for trend in trends:
        assert trend.slope == pytest.approx(SLOPE, abs=1e-3)
        assert trend.slope_per_decade == pytest.approx(10 * SLOPE, abs=1e-2)
        assert trend.units == UNITS
        assert (trend.first_year, trend.last_year, trend.n_years) == (1979, 2024, 46)
