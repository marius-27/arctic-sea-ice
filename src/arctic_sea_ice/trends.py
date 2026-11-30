"""Linear trends of yearly indicator series and their uncertainty.

Research plan, section 4: an ordinary least squares (OLS) trend with confidence
intervals, the robust Theil-Sen estimator and the Mann-Kendall test, with a treatment of
autocorrelation. The periods compared are fixed in advance, never chosen after seeing
the results.

A series has one value per year (e.g. the September mean extent of each year, see
:func:`yearly_series`). Years without a value are left out and reported; the trend is
never computed over a gap filled with zeros. Slopes are returned per year and per
decade, in the units of the series, and optionally as a percentage of a reference mean
(NSIDC reports % per decade relative to its 1981-2010 average).

* **OLS**: least squares slope; Student t interval with n - 2 degrees of freedom.
* **Theil-Sen**: the median of the slopes between all pairs of years, robust to outliers
  (e.g. 2012); its interval is the one of Sen (1968), from the Mann-Kendall variance, as
  computed by ``scipy.stats.theilslopes``. Its p-value is that of the Mann-Kendall test.
* **Mann-Kendall**: a rank test for a monotonic trend. S counts rising minus falling
  pairs; its variance allows for ties; Z includes the continuity correction.

**Autocorrelation.** Sea ice of one year carries over to the next, so yearly values
are not independent and the plain intervals are too narrow. With
``autocorrelation=True``:

* OLS uses the effective number of years of Santer et al. (2000),
  ``n_eff = n (1 - r1) / (1 + r1)``, with r1 the lag-1 autocorrelation of the
  residuals: the standard error grows by ``sqrt((n - 2) / (n_eff - 2))`` and the t
  distribution has ``n_eff - 2`` degrees of freedom.
* Mann-Kendall (and the Theil-Sen interval and p-value built on its variance) uses the
  variance correction of Yue and Wang (2004): r1 of the series detrended by the
  Theil-Sen slope, and ``Var*(S) = Var(S) [1 + 2 sum_k (1 - k/n) r1^k]``.

Only a positive r1 widens the intervals; a negative one leaves them unchanged, so the
correction never makes a result look more certain. r1 uses pairs of consecutive years
only. :func:`autocorrelation_sensitivity` gives all four variants side by side.

Statistical significance describes the fit of a trend to the series; it is not
evidence of a cause (acceptance criterion E).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import xarray as xr
from scipy import stats

CONFIDENCE = 0.95
YEARS_PER_DECADE = 10.0

# Fewer years than this give no meaningful trend or interval.
MINIMUM_YEARS = 5


class TrendError(ValueError):
    """The series cannot give a trend."""


@dataclass(frozen=True)
class Trend:
    """A fitted trend; slopes and bounds are in series units per year.

    ``lag1_autocorrelation`` and ``effective_years`` are set when the interval allows
    for autocorrelation (methods ending in ``_ar1``).
    """

    method: str
    slope: float
    low: float
    high: float
    confidence: float
    p_value: float
    intercept: float
    n_years: int
    first_year: int
    last_year: int
    missing_years: tuple[int, ...] = ()
    units: str | None = None
    lag1_autocorrelation: float | None = None
    effective_years: float | None = None

    @property
    def slope_per_decade(self) -> float:
        return self.slope * YEARS_PER_DECADE

    @property
    def interval_per_decade(self) -> tuple[float, float]:
        return self.low * YEARS_PER_DECADE, self.high * YEARS_PER_DECADE

    def percent_per_decade(self, reference_mean: float) -> float:
        """Slope per decade as a percentage of ``reference_mean`` (e.g. a baseline mean)."""
        if not reference_mean > 0:
            raise TrendError(f"The reference mean must be positive, got {reference_mean}")
        return 100.0 * self.slope_per_decade / reference_mean

    def significant(self) -> bool:
        """True when the interval excludes a zero trend."""
        return self.low > 0 or self.high < 0

    def as_record(self) -> dict[str, Any]:
        """Plain values for tables, slopes per decade."""
        record = asdict(self)
        record["missing_years"] = list(self.missing_years)
        record["slope_per_decade"] = self.slope_per_decade
        record["low_per_decade"], record["high_per_decade"] = self.interval_per_decade
        return record


def yearly_series(monthly: xr.DataArray, month: int) -> xr.DataArray:
    """The values of one calendar month, one per year, along a ``year`` dimension."""
    if not 1 <= month <= 12:
        raise TrendError(f"Month must be 1-12, got {month}")
    selected = monthly.sel(time=monthly["time"].dt.month == month)
    years = selected["time"].dt.year.values
    return (
        selected.drop_vars("time")
        .rename(time="year")
        .assign_coords(year=years)
        .assign_attrs(monthly.attrs, month=month)
    )


def _prepare(
    series: xr.DataArray, start: int | None, end: int | None
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Years and values of the period, without the years that have no value."""
    if series.dims != ("year",):
        raise TrendError(f"A series along 'year' only is needed, got dimensions {series.dims}")
    years = series["year"].values.astype(int)
    if np.any(np.diff(years) <= 0):
        raise TrendError("Years must be increasing and unique")
    inside = np.ones(years.size, dtype=bool)
    if start is not None:
        inside &= years >= start
    if end is not None:
        inside &= years <= end
    years, values = years[inside], series.values[inside].astype(np.float64)
    present = np.isfinite(values)
    missing = tuple(int(year) for year in years[~present])
    if present.sum() < MINIMUM_YEARS:
        raise TrendError(
            f"At least {MINIMUM_YEARS} years with a value are needed, got {int(present.sum())}"
        )
    return years[present].astype(np.float64), values[present], missing


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise TrendError(f"Confidence must be in (0, 1), got {confidence}")


def lag1_autocorrelation(years: np.ndarray, values: np.ndarray) -> float:
    """Lag-1 autocorrelation from the pairs of consecutive years only.

    The mean product of consecutive anomalies over their mean square; a year next to a
    missing one contributes no pair.
    """
    anomalies = values - values.mean()
    variance = float(np.mean(anomalies**2))
    consecutive = np.diff(years) == 1
    if variance == 0 or not consecutive.any():
        return 0.0
    products = anomalies[:-1][consecutive] * anomalies[1:][consecutive]
    return float(np.mean(products) / variance)


def _effective_years(n: int, r1: float) -> float:
    """Santer et al. (2000): independent years equivalent to n AR(1) values."""
    return n * (1 - r1) / (1 + r1) if r1 > 0 else float(n)


def _variance_factor(n: int, r1: float) -> float:
    """Yue and Wang (2004): inflation of Var(S) for an AR(1) series."""
    if r1 <= 0:
        return 1.0
    lags = np.arange(1, n)
    return float(1 + 2 * np.sum((1 - lags / n) * r1**lags))


def _trend(
    method: str,
    slope: float,
    low: float,
    high: float,
    *,
    confidence: float,
    p_value: float,
    intercept: float,
    years: np.ndarray,
    missing: tuple[int, ...],
    series: xr.DataArray,
    r1: float | None = None,
    effective_years: float | None = None,
) -> Trend:
    return Trend(
        method=method,
        slope=slope,
        low=low,
        high=high,
        confidence=confidence,
        p_value=p_value,
        intercept=intercept,
        n_years=years.size,
        first_year=int(years[0]),
        last_year=int(years[-1]),
        missing_years=missing,
        units=series.attrs.get("units"),
        lag1_autocorrelation=r1,
        effective_years=effective_years,
    )


def ols_trend(
    series: xr.DataArray,
    *,
    start: int | None = None,
    end: int | None = None,
    confidence: float = CONFIDENCE,
    autocorrelation: bool = False,
) -> Trend:
    """Ordinary least squares trend with a Student t confidence interval.

    With ``autocorrelation`` the interval and p-value use the effective number of
    years (Santer et al., 2000); the slope is unchanged.
    """
    _check_confidence(confidence)
    years, values, missing = _prepare(series, start, end)
    n = years.size
    x = years - years.mean()
    sxx = float(np.sum(x**2))
    slope = float(np.sum(x * (values - values.mean())) / sxx)
    intercept = float(values.mean() - slope * years.mean())
    residuals = values - (intercept + slope * years)
    dof = float(n - 2)
    standard_error = float(np.sqrt(np.sum(residuals**2) / dof / sxx))

    r1: float | None = None
    n_effective: float | None = None
    if autocorrelation:
        r1 = lag1_autocorrelation(years, residuals)
        n_effective = _effective_years(n, r1)
        if n_effective <= 2:
            raise TrendError(
                f"Only {n_effective:.1f} effective years (lag-1 autocorrelation {r1:.2f}): "
                "too few for an interval"
            )
        standard_error *= float(np.sqrt(dof / (n_effective - 2)))
        dof = n_effective - 2

    half_width = float(stats.t.ppf(0.5 + confidence / 2, dof)) * standard_error
    if standard_error > 0:
        p_value = float(2 * stats.t.sf(abs(slope) / standard_error, dof))
    else:
        p_value = 0.0 if slope != 0 else 1.0
    return _trend(
        "ols_ar1" if autocorrelation else "ols",
        slope,
        slope - half_width,
        slope + half_width,
        confidence=confidence,
        p_value=p_value,
        intercept=intercept,
        years=years,
        missing=missing,
        series=series,
        r1=r1,
        effective_years=n_effective,
    )


@dataclass(frozen=True)
class MannKendall:
    """Mann-Kendall test of a monotonic trend.

    ``variance`` already includes ``variance_factor`` (1 without the autocorrelation
    correction).
    """

    s: int
    variance: float
    z: float
    p_value: float
    tau: float
    n_years: int
    lag1_autocorrelation: float | None = None
    variance_factor: float = 1.0


def _mann_kendall(
    years: np.ndarray, values: np.ndarray, *, autocorrelation: bool = False
) -> MannKendall:
    n = values.size
    differences = values[None, :] - values[:, None]
    s = int(np.sign(differences[np.triu_indices(n, k=1)]).sum())
    _, ties = np.unique(values, return_counts=True)
    variance = float((n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18)

    r1: float | None = None
    factor = 1.0
    if autocorrelation:
        slope = float(stats.theilslopes(values, years).slope)
        r1 = lag1_autocorrelation(years, values - slope * years)
        factor = _variance_factor(n, r1)
        variance *= factor

    # Continuity correction: S moves towards zero by one before standardising.
    z = 0.0 if s == 0 or variance == 0 else (s - np.sign(s)) / np.sqrt(variance)
    p_value = 2 * (1 - NormalDist().cdf(abs(z)))
    return MannKendall(
        s=s,
        variance=variance,
        z=float(z),
        p_value=float(p_value),
        tau=s / (n * (n - 1) / 2),
        n_years=n,
        lag1_autocorrelation=r1,
        variance_factor=factor,
    )


def mann_kendall(
    series: xr.DataArray,
    *,
    start: int | None = None,
    end: int | None = None,
    autocorrelation: bool = False,
) -> MannKendall:
    """Mann-Kendall test over the years of the period that have a value.

    With ``autocorrelation`` the variance of S is corrected after Yue and Wang (2004).
    """
    years, values, _ = _prepare(series, start, end)
    return _mann_kendall(years, values, autocorrelation=autocorrelation)


def _sen_interval(
    years: np.ndarray, values: np.ndarray, variance: float, confidence: float
) -> tuple[float, float]:
    """Sen (1968) interval of the Theil-Sen slope for a given Var(S).

    Same ranks as ``scipy.stats.theilslopes``, so both agree without a correction.
    """
    upper = np.triu_indices(years.size, k=1)
    slopes = np.sort(
        (values[None, :] - values[:, None])[upper] / (years[None, :] - years[:, None])[upper]
    )
    count = slopes.size
    spread = NormalDist().inv_cdf(0.5 + confidence / 2) * np.sqrt(variance)
    high = min(int(np.round((count + spread) / 2)), count - 1)
    low = max(int(np.round((count - spread) / 2)) - 1, 0)
    return float(slopes[low]), float(slopes[high])


def theil_sen_trend(
    series: xr.DataArray,
    *,
    start: int | None = None,
    end: int | None = None,
    confidence: float = CONFIDENCE,
    autocorrelation: bool = False,
) -> Trend:
    """Theil-Sen slope with the Sen (1968) interval and the Mann-Kendall p-value.

    With ``autocorrelation`` the interval and p-value use the Mann-Kendall variance
    corrected after Yue and Wang (2004); the slope is unchanged.
    """
    _check_confidence(confidence)
    years, values, missing = _prepare(series, start, end)
    fit = stats.theilslopes(values, years, alpha=confidence)
    test = _mann_kendall(years, values, autocorrelation=autocorrelation)
    if autocorrelation:
        low, high = _sen_interval(years, values, test.variance, confidence)
    else:
        low, high = float(fit.low_slope), float(fit.high_slope)
    return _trend(
        "theil_sen_ar1" if autocorrelation else "theil_sen",
        float(fit.slope),
        low,
        high,
        confidence=confidence,
        p_value=test.p_value,
        intercept=float(fit.intercept),
        years=years,
        missing=missing,
        series=series,
        r1=test.lag1_autocorrelation,
        effective_years=years.size / test.variance_factor if autocorrelation else None,
    )


def autocorrelation_sensitivity(
    series: xr.DataArray,
    *,
    start: int | None = None,
    end: int | None = None,
    confidence: float = CONFIDENCE,
) -> list[Trend]:
    """OLS and Theil-Sen trends, each without and with the autocorrelation correction."""
    return [
        estimator(series, start=start, end=end, confidence=confidence, autocorrelation=adjusted)
        for estimator in (ols_trend, theil_sen_trend)
        for adjusted in (False, True)
    ]
