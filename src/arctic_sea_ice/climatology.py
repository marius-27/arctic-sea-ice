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
"""

from __future__ import annotations

import math

import xarray as xr

BASELINE_START = 1991
BASELINE_END = 2020

# Fraction of the baseline years a calendar month needs for its climatology.
MINIMUM_BASELINE_FRACTION = 0.8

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
