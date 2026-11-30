"""Monthly climatology over a fixed reference period.

Research plan, section 4: the climatology is the mean and the standard deviation of each
calendar month over the **1991-2020** baseline (the current WMO climate normal). The
baseline is fixed in advance, never chosen after seeing the results.

Inputs are monthly means, e.g. from :func:`arctic_sea_ice.metrics.monthly_means`: a
dataset with a monthly ``time`` dimension and any other dimensions (such as ``region``).
Months left empty (NaN) are not used. A calendar month needs values in at least 80 % of
the baseline years (24 of 30), otherwise its climatology is NaN; the number of years is
reported with each value. The standard deviation is the sample one (``ddof=1``).

In the downloaded record the 1991-2020 baseline lies entirely in the climate data record
(CDR), so it does not straddle the transition to the interim record.

**Anomaly** = monthly value minus the baseline mean of the same calendar month (and the
same region), in the units of the indicator. The **percent anomaly** divides it by that
mean; it is left empty where the mean is below 0.01 (10 000 km^2 for indicators in
millions of km^2), e.g. a region without ice in September, where a percentage would be
meaningless. Anomalies are differences from a reference, not trends.
"""

from __future__ import annotations

import math

import xarray as xr

BASELINE_START = 1991
BASELINE_END = 2020

# Fraction of the baseline years a calendar month needs for its climatology.
MINIMUM_BASELINE_FRACTION = 0.8

# Smallest baseline mean, in the indicator units, for which a percent anomaly is given.
MINIMUM_MEAN_FOR_PERCENT = 0.01

# Variables of a monthly dataset that are bookkeeping, not indicators.
_NOT_INDICATORS = {"n_days"}


class ClimatologyError(ValueError):
    """The series cannot give a climatology over the requested baseline."""


def monthly_climatology(
    monthly: xr.Dataset,
    *,
    start: int = BASELINE_START,
    end: int = BASELINE_END,
    minimum_fraction: float = MINIMUM_BASELINE_FRACTION,
) -> xr.Dataset:
    """Per calendar month: ``<var>_mean``, ``<var>_std`` and ``<var>_n_years``.

    The series must span the whole baseline. The result has a ``month`` dimension
    (1-12) in place of ``time``.
    """
    if end < start:
        raise ClimatologyError(f"Baseline end {end} is before its start {start}")
    if not 0.0 < minimum_fraction <= 1.0:
        raise ClimatologyError(f"Minimum fraction must be in (0, 1], got {minimum_fraction}")
    if "time" not in monthly.dims or monthly.sizes["time"] == 0:
        raise ClimatologyError("A monthly series with a non-empty 'time' dimension is needed")
    years = monthly["time"].dt.year
    if int(years.min()) > start or int(years.max()) < end:
        raise ClimatologyError(
            f"The series covers {int(years.min())}-{int(years.max())}, "
            f"not the whole {start}-{end} baseline"
        )

    indicators = [name for name in monthly.data_vars if name not in _NOT_INDICATORS]
    baseline = monthly[indicators].isel(time=((years >= start) & (years <= end)).values)
    by_month = baseline.groupby("time.month")
    # Every calendar month appears, even one without any value in the baseline.
    months = xr.DataArray(list(range(1, 13)), dims="month", name="month")
    means = by_month.mean().reindex(month=months)
    stds = by_month.std(ddof=1).reindex(month=months)
    counts = by_month.count().reindex(month=months).fillna(0).astype("int64")
    needed = math.ceil(minimum_fraction * (end - start + 1))

    climatology = xr.Dataset(
        attrs={
            "baseline": f"{start}-{end}",
            "minimum_years": needed,
            "comment": "Mean and sample standard deviation of each calendar month",
        }
    )
    for name in indicators:
        enough = counts[name] >= needed
        units = {"units": monthly[name].attrs["units"]} if "units" in monthly[name].attrs else {}
        long_name = monthly[name].attrs.get("long_name", name)
        climatology[f"{name}_mean"] = (
            means[name]
            .where(enough)
            .assign_attrs(long_name=f"{start}-{end} mean of monthly {long_name}", **units)
        )
        climatology[f"{name}_std"] = (
            stds[name]
            .where(enough)
            .assign_attrs(
                long_name=f"{start}-{end} standard deviation of monthly {long_name}", **units
            )
        )
        climatology[f"{name}_n_years"] = counts[name].assign_attrs(
            long_name=f"baseline years with a monthly {long_name}"
        )
    return climatology


def monthly_anomalies(monthly: xr.Dataset, climatology: xr.Dataset) -> xr.Dataset:
    """``<var>_anomaly`` and ``<var>_percent_anomaly`` for every indicator with a climatology.

    Each monthly value is compared with the baseline mean of its calendar month. Other
    dimensions (such as ``region``) are matched by label.
    """
    if "time" not in monthly.dims:
        raise ClimatologyError("A monthly series with a 'time' dimension is needed")
    names = [
        name
        for name in monthly.data_vars
        if name not in _NOT_INDICATORS and f"{name}_mean" in climatology
    ]
    if not names:
        raise ClimatologyError("No indicator of the series has a climatology")

    anomalies = xr.Dataset(
        coords={"time": monthly["time"]},
        attrs={"baseline": climatology.attrs.get("baseline", "unknown")},
    )
    for name in names:
        # The baseline mean of each value's calendar month, along ``time``.
        mean = climatology[f"{name}_mean"].sel(month=monthly["time"].dt.month).drop_vars("month")
        values = monthly[name]
        if set(values.dims) != set(mean.dims):
            raise ClimatologyError(
                f"{name}: series on {list(values.dims)}, climatology on {list(mean.dims)}"
            )
        for dim in (d for d in values.dims if d != "time" and d in values.coords):
            missing = set(values[dim].values.tolist()) - set(mean[dim].values.tolist())
            if missing:
                raise ClimatologyError(f"{name}: no climatology for {dim} {sorted(missing)}")
        # Matched by label, in the order of the series.
        values, mean = xr.align(values, mean, join="left")
        anomaly = values - mean
        percent = 100 * anomaly / mean.where(mean >= MINIMUM_MEAN_FOR_PERCENT)
        units = {"units": monthly[name].attrs["units"]} if "units" in monthly[name].attrs else {}
        long_name = monthly[name].attrs.get("long_name", name)
        baseline = anomalies.attrs["baseline"]
        anomalies[f"{name}_anomaly"] = anomaly.assign_attrs(
            long_name=f"monthly {long_name} minus its {baseline} mean", **units
        )
        anomalies[f"{name}_percent_anomaly"] = percent.assign_attrs(
            long_name=f"monthly {long_name} anomaly relative to its {baseline} mean",
            units="%",
        )
    return anomalies
