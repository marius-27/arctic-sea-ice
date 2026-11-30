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
    """A fitted trend; slopes and bounds are in series units per year."""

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


def ols_trend(
    series: xr.DataArray,
    *,
    start: int | None = None,
    end: int | None = None,
    confidence: float = CONFIDENCE,
) -> Trend:
    """Ordinary least squares trend with a Student t confidence interval.

    The interval assumes independent residuals; see the autocorrelation-adjusted
    variant for yearly series that persist from one year to the next.
    """
    _check_confidence(confidence)
    years, values, missing = _prepare(series, start, end)
    n = years.size
    x = years - years.mean()
    sxx = float(np.sum(x**2))
    slope = float(np.sum(x * (values - values.mean())) / sxx)
    intercept = float(values.mean() - slope * years.mean())
    residuals = values - (intercept + slope * years)
    dof = n - 2
    standard_error = float(np.sqrt(np.sum(residuals**2) / dof / sxx))
    half_width = float(stats.t.ppf(0.5 + confidence / 2, dof)) * standard_error
    if standard_error > 0:
        p_value = float(2 * stats.t.sf(abs(slope) / standard_error, dof))
    else:
        p_value = 0.0 if slope != 0 else 1.0
    return Trend(
        method="ols",
        slope=slope,
        low=slope - half_width,
        high=slope + half_width,
        confidence=confidence,
        p_value=p_value,
        intercept=intercept,
        n_years=n,
        first_year=int(years[0]),
        last_year=int(years[-1]),
        missing_years=missing,
        units=series.attrs.get("units"),
    )


@dataclass(frozen=True)
class MannKendall:
    """Mann-Kendall test of a monotonic trend."""

    s: int
    variance: float
    z: float
    p_value: float
    tau: float
    n_years: int


def _mann_kendall(values: np.ndarray) -> MannKendall:
    n = values.size
    differences = values[None, :] - values[:, None]
    s = int(np.sign(differences[np.triu_indices(n, k=1)]).sum())
    _, ties = np.unique(values, return_counts=True)
    variance = float((n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18)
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
    )


def mann_kendall(
    series: xr.DataArray, *, start: int | None = None, end: int | None = None
) -> MannKendall:
    """Mann-Kendall test over the years of the period that have a value."""
    _, values, _ = _prepare(series, start, end)
    return _mann_kendall(values)


def theil_sen_trend(
    series: xr.DataArray,
    *,
    start: int | None = None,
    end: int | None = None,
    confidence: float = CONFIDENCE,
) -> Trend:
    """Theil-Sen slope with the Sen (1968) interval and the Mann-Kendall p-value."""
    _check_confidence(confidence)
    years, values, missing = _prepare(series, start, end)
    fit = stats.theilslopes(values, years, alpha=confidence)
    return Trend(
        method="theil_sen",
        slope=float(fit.slope),
        low=float(fit.low_slope),
        high=float(fit.high_slope),
        confidence=confidence,
        p_value=_mann_kendall(values).p_value,
        intercept=float(fit.intercept),
        n_years=years.size,
        first_year=int(years[0]),
        last_year=int(years[-1]),
        missing_years=missing,
        units=series.attrs.get("units"),
    )
