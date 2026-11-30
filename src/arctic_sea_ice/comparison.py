"""Comparison of this project's results with published values (research plan, section 6).

Rules, applied before any number is compared:

* **Like with like.** A published value is compared only with the same indicator,
  statistic, smoothing window, month and period computed from this project's data: a
  daily minimum with a daily minimum (same trailing window), a monthly mean with a
  monthly mean, a trend with a trend of the same method over the same years.
* **Blocked, with a reason**, when no matching value exists: a year or period the data
  do not cover (e.g. 2026, or a trend for 1979-2026 when the data end in 2025), a
  smoothing window or method not computed, a different definition (e.g. area including
  concentrations below 15 % against an area that leaves them out). A trend over
  1979-2025 is never presented as the one published for 1979-2026.
* **Compared, with warnings**, when the match is valid but caveats remain: a partial
  month or year, a minimum next to a data gap, and always the product difference: a
  Copernicus (OSI SAF) record is not expected to reproduce NSIDC exactly, because
  algorithms, grids and masks differ. Differences are reported, never adjusted away.

Besides the published values, the NSIDC Sea Ice Index series give year-by-year
comparisons over identical years: monthly means, annual minima and trends computed the
same way from both series.

Usage, after the pipeline and the benchmark download::

    uv run python -m arctic_sea_ice.comparison

writes ``comparison.csv`` (published values), ``nsidc_monthly_comparison.csv``,
``nsidc_trend_comparison.csv``, ``nsidc_minima_comparison.csv``, the discrepancy
diagnostics (``nsidc_discrepancy_by_month.csv``, ``nsidc_discrepancy_drift.csv``,
``nsidc_discrepancy_steps.csv``) and ``comparison_provenance.json`` to the output
directory of ``configs/analysis.yaml``.

**Discrepancy diagnostics** explain differences, never remove them: the mean difference
of each calendar month next to the own area of coastal gaps where ice is possible
(cells the reference counts but this record leaves without a value), the drift of the
yearly difference (why the trends differ), and the step of the difference at each
change of source product on either side (CDR to interim record here in 2021; NSIDC-0051
to NSIDC-0803 in 2025).
"""

from __future__ import annotations

import argparse
import calendar
import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scipy import stats

from arctic_sea_ice.benchmark import (
    DEFAULT_BENCHMARKS_PATH,
    BenchmarkError,
    PublishedValue,
    SeaIceIndex,
    access_record,
    load_benchmarks,
    read_daily,
    read_monthly,
)
from arctic_sea_ice.metrics import annual_minima, monthly_means
from arctic_sea_ice.pipeline import CREDITS, DEFAULT_ANALYSIS_PATH, TOTAL, load_analysis_config
from arctic_sea_ice.trends import Trend, ols_trend, theil_sen_trend, yearly_series

COMPARED = "compared"
BLOCKED = "blocked"
PRODUCT_WARNING = (
    "different product (OSI SAF climate data record vs. NSIDC Sea Ice Index): "
    "algorithms, grids and masks differ, an exact match is not expected"
)
TREND_METHODS = {"ols": ols_trend, "theil_sen": theil_sen_trend}


@dataclass(frozen=True)
class OwnResults:
    """This project's total (all regions) daily series and the definitions behind it."""

    daily: xr.Dataset
    extent_threshold: float
    area_minimum_concentration: float
    minimum_windows: tuple[int, ...]
    minimum_month_coverage: float
    monthly: xr.Dataset = field(init=False)

    def __post_init__(self) -> None:
        if "region" in self.daily.dims:
            raise ValueError("Own results need the total series, without a region dimension")
        indicators = self.daily.drop_vars("dataset_id", errors="ignore")
        object.__setattr__(
            self,
            "monthly",
            monthly_means(indicators, minimum_coverage=self.minimum_month_coverage),
        )

    @property
    def first_day(self) -> date:
        return _day(self.daily["time"].values[0])

    @property
    def last_day(self) -> date:
        return _day(self.daily["time"].values[-1])


def _day(value: Any) -> date:
    return date.fromisoformat(str(np.datetime_as_string(value, unit="D")))


@dataclass(frozen=True)
class Comparison:
    """A published value next to the matching own value, or the reasons it has none."""

    id: str
    description: str
    definition: str
    status: str
    published: float | None
    own: float | None = None
    own_low: float | None = None
    own_high: float | None = None
    published_date: str | None = None
    own_date: str | None = None
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    source: str = ""
    url: str = ""
    verified: str = ""

    @property
    def difference(self) -> float | None:
        if self.own is None or self.published is None:
            return None
        return self.own - self.published

    @property
    def percent_difference(self) -> float | None:
        if self.difference is None or not self.published:
            return None
        return 100.0 * self.difference / abs(self.published)

    def as_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "definition": self.definition,
            "status": self.status,
            "published": self.published,
            "own": self.own,
            "difference": self.difference,
            "percent_difference": self.percent_difference,
            "own_low": self.own_low,
            "own_high": self.own_high,
            "published_date": self.published_date,
            "own_date": self.own_date,
            "reasons": "; ".join(self.reasons),
            "warnings": "; ".join(self.warnings),
            "source": self.source,
            "url": self.url,
            "verified": self.verified,
        }


def _definition(value: PublishedValue) -> str:
    match value.statistic:
        case "annual_minimum":
            return (
                f"lowest {value.window_days}-day trailing mean of daily {value.indicator}, "
                f"{value.year}"
            )
        case "monthly_mean":
            month = calendar.month_name[value.month or 1]
            return f"mean of daily {value.indicator}, {month} {value.year}"
        case "trend":
            return (
                f"{value.method} trend of {calendar.month_name[value.month or 1]} mean "
                f"{value.indicator}, {value.start}-{value.end}, per year"
            )
        case _:
            return f"{value.indicator}: cells with concentration >= {value.extent_threshold}"


def _result(value: PublishedValue, status: str, **fields: Any) -> Comparison:
    return Comparison(
        id=value.id,
        description=value.description,
        definition=_definition(value),
        status=status,
        published=value.value if value.statistic != "definition" else value.extent_threshold,
        source=value.source,
        url=value.url,
        verified=value.verified.isoformat(),
        published_date=None if value.date is None else value.date.isoformat(),
        **fields,
    )


def _indicator_problems(value: PublishedValue, own: OwnResults, index: SeaIceIndex) -> list[str]:
    if (
        value.indicator == "area"
        and own.area_minimum_concentration != index.area_minimum_concentration
    ):
        return [
            "area definitions differ: this project counts cells from concentration "
            f"{own.area_minimum_concentration:g}, the reference from "
            f"{index.area_minimum_concentration:g}"
        ]
    if value.indicator == "extent" and own.extent_threshold != index.extent_threshold:
        return [
            f"extent thresholds differ: {own.extent_threshold:g} here, "
            f"{index.extent_threshold:g} in the reference"
        ]
    return []


def _compare_minimum(value: PublishedValue, own: OwnResults, index: SeaIceIndex) -> Comparison:
    reasons = _indicator_problems(value, own, index)
    assert value.year is not None and value.window_days is not None
    if value.window_days not in own.minimum_windows:
        reasons.append(
            f"no {value.window_days}-day trailing minimum is computed "
            f"(windows: {list(own.minimum_windows)})"
        )
    years = own.daily["time"].dt.year
    if not bool((years == value.year).any()):
        reasons.append(
            f"year {value.year} is not covered by the data ({own.first_day}..{own.last_day})"
        )
    if reasons:
        return _result(value, BLOCKED, reasons=tuple(reasons))

    minima = annual_minima(own.daily[value.indicator], window_days=value.window_days)
    row = minima.sel(year=value.year)
    warnings = [PRODUCT_WARNING]
    if not bool(row["bounded"]):
        warnings.append(
            "the minimum may be missed: it lies next to a data gap or near the end of the data"
        )
    if value.year == own.last_day.year and own.last_day < date(value.year, 12, 31):
        warnings.append(f"partial year: data end on {own.last_day}")
    return _result(
        value,
        COMPARED,
        own=float(row["minimum"]),
        own_date=str(np.datetime_as_string(row["date"].values, unit="D")),
        warnings=tuple(warnings),
    )


def _compare_monthly_mean(value: PublishedValue, own: OwnResults, index: SeaIceIndex) -> Comparison:
    reasons = _indicator_problems(value, own, index)
    assert value.year is not None and value.month is not None
    month = np.datetime64(f"{value.year:04d}-{value.month:02d}-01", "ns")
    present = bool((own.monthly["time"] == month).any())
    if not present:
        reasons.append(
            f"{calendar.month_name[value.month]} {value.year} is not covered by the data "
            f"({own.first_day}..{own.last_day})"
        )
    elif np.isnan(float(own.monthly[value.indicator].sel(time=month))):
        reasons.append(
            f"{calendar.month_name[value.month]} {value.year} has too few days for a mean"
        )
    if reasons:
        return _result(value, BLOCKED, reasons=tuple(reasons))

    n_days = int(own.monthly["n_days"].sel(time=month))
    length = calendar.monthrange(value.year, value.month)[1]
    warnings = [PRODUCT_WARNING]
    if n_days < length:
        warnings.append(f"mean of {n_days} of {length} days")
    return _result(
        value,
        COMPARED,
        own=float(own.monthly[value.indicator].sel(time=month)),
        warnings=tuple(warnings),
    )


def _compare_trend(value: PublishedValue, own: OwnResults, index: SeaIceIndex) -> Comparison:
    reasons = _indicator_problems(value, own, index)
    assert value.month is not None and value.start is not None and value.end is not None
    if value.method not in TREND_METHODS:
        reasons.append(f"trend method {value.method!r} is not computed ({sorted(TREND_METHODS)})")
    series = yearly_series(own.monthly[value.indicator], value.month)
    covered = series["year"].values[np.isfinite(series.values)]
    if covered.size == 0 or covered.min() > value.start or covered.max() < value.end:
        span = "none" if covered.size == 0 else f"{covered.min()}-{covered.max()}"
        reasons.append(
            f"period {value.start}-{value.end} is not covered: "
            f"{calendar.month_name[value.month]} means exist for {span}; a trend over "
            "another period is not the published one"
        )
    if reasons:
        return _result(value, BLOCKED, reasons=tuple(reasons))

    trend: Trend = TREND_METHODS[str(value.method)](series, start=value.start, end=value.end)
    return _result(
        value,
        COMPARED,
        own=trend.slope,
        own_low=trend.low,
        own_high=trend.high,
        warnings=(PRODUCT_WARNING,),
    )


def _compare_definition(value: PublishedValue, own: OwnResults, index: SeaIceIndex) -> Comparison:
    if value.indicator != "extent":
        return _result(value, BLOCKED, reasons=(f"no definition check for {value.indicator!r}",))
    if own.extent_threshold != value.extent_threshold:
        return _result(
            value,
            BLOCKED,
            reasons=(
                f"extent threshold {own.extent_threshold:g} differs from the published "
                f"{value.extent_threshold:g}",
            ),
        )
    return _result(value, COMPARED, own=own.extent_threshold)


_COMPARE = {
    "annual_minimum": _compare_minimum,
    "monthly_mean": _compare_monthly_mean,
    "trend": _compare_trend,
    "definition": _compare_definition,
}


def compare_published(
    published: tuple[PublishedValue, ...], own: OwnResults, index: SeaIceIndex
) -> list[Comparison]:
    """Each published value against the matching own value, or blocked with reasons.

    A blocked comparison carries no own value and no difference, only its reasons.
    """
    results = []
    for value in published:
        if value.statistic != "definition" and value.indicator not in own.daily:
            reason = f"indicator {value.indicator!r} is not computed"
            results.append(_result(value, BLOCKED, reasons=(reason,)))
        else:
            results.append(_COMPARE[value.statistic](value, own, index))
    return results


# --- Year-by-year comparison with the Sea Ice Index ----------------------------------


def compare_monthly_series(
    own: OwnResults, reference: xr.Dataset, month: int, *, indicator: str = "extent"
) -> xr.Dataset:
    """Own and reference monthly means of one calendar month, for the years both have."""
    own_series = yearly_series(own.monthly[indicator], month)
    reference_series = yearly_series(reference[indicator], month)
    own_series, reference_series = xr.align(own_series, reference_series, join="inner")
    both = np.isfinite(own_series.values) & np.isfinite(reference_series.values)
    own_series, reference_series = own_series[both], reference_series[both]
    return xr.Dataset(
        {
            "own": own_series,
            "reference": reference_series,
            "difference": own_series - reference_series,
        },
        attrs={"month": month, "indicator": indicator, "units": "1e6 km2"},
    )


def compare_annual_minima(
    own: OwnResults, reference_daily: xr.Dataset, window_days: int
) -> xr.Dataset:
    """Own and reference annual minima of the extent with the same trailing window."""
    own_minima = annual_minima(own.daily["extent"], window_days=window_days)
    reference_minima = annual_minima(reference_daily["extent"], window_days=window_days)
    own_minima, reference_minima = xr.align(own_minima, reference_minima, join="inner")
    return xr.Dataset(
        {
            "own": own_minima["minimum"],
            "reference": reference_minima["minimum"],
            "difference": own_minima["minimum"] - reference_minima["minimum"],
            "own_date": own_minima["date"],
            "reference_date": reference_minima["date"],
            "days_apart": (
                (own_minima["date"] - reference_minima["date"]) / np.timedelta64(1, "D")
            ).astype(int),
            "own_bounded": own_minima["bounded"],
            "reference_bounded": reference_minima["bounded"],
        },
        attrs={"window_days": window_days, "units": "1e6 km2"},
    )


def compare_trends(
    series: xr.Dataset, start: int, end: int, *, methods: tuple[str, ...] = ("ols", "theil_sen")
) -> list[dict[str, Any]]:
    """Trends of the own and reference series over the same years, one row per method."""
    years = series["year"].values
    if years.size == 0 or years.min() > start or years.max() < end:
        raise ValueError(f"Both series must cover {start}-{end}")
    rows = []
    for method in methods:
        own = TREND_METHODS[method](series["own"], start=start, end=end)
        reference = TREND_METHODS[method](series["reference"], start=start, end=end)
        rows.append(
            {
                "method": method,
                "first_year": start,
                "last_year": end,
                "own_per_decade": own.slope_per_decade,
                "own_low_per_decade": own.interval_per_decade[0],
                "own_high_per_decade": own.interval_per_decade[1],
                "reference_per_decade": reference.slope_per_decade,
                "reference_low_per_decade": reference.interval_per_decade[0],
                "reference_high_per_decade": reference.interval_per_decade[1],
                "difference_per_decade": own.slope_per_decade - reference.slope_per_decade,
                "intervals_overlap": own.low <= reference.high and reference.low <= own.high,
            }
        )
    return rows


# --- Discrepancy diagnostics --------------------------------------------------------

# Years before a product change used as the reference for its step.
STEP_REFERENCE_YEARS = 10


def _monthly_differences(own: OwnResults, reference: xr.Dataset) -> xr.Dataset:
    """Own minus reference extent over the months both have, with the own coastal gaps."""
    own_monthly, reference_monthly = xr.align(own.monthly, reference, join="inner")
    difference = own_monthly["extent"] - reference_monthly["extent"]
    if "missing_area_ice_possible" in own_monthly:
        gaps = own_monthly["missing_area_ice_possible"]
    else:
        gaps = xr.full_like(difference, np.nan)
    data = xr.Dataset(
        {
            "own": own_monthly["extent"],
            "reference": reference_monthly["extent"],
            "difference": difference,
            "gap_ice_possible": gaps,
        }
    )
    return data.isel(time=np.flatnonzero(np.isfinite(difference.values)))


def discrepancy_by_month(own: OwnResults, reference: xr.Dataset) -> xr.Dataset:
    """Per calendar month: mean, spread and RMS of the extent difference (own - reference),
    the correlation of the two series, and the own area of coastal gaps where ice is
    possible.

    ``gap_share`` is the part of that gap area the mean difference amounts to; a
    difference no larger than the gaps (``within_gaps``) can be explained by them, since
    those cells are counted by the reference but have no value here.
    """
    differences = _monthly_differences(own, reference)
    names = (
        "mean_difference",
        "std_difference",
        "rms_difference",
        "correlation",
        "gap_ice_possible",
        "gap_share",
    )
    rows: dict[str, list[float]] = {name: [] for name in names}
    n_years, within = [], []
    for month in range(1, 13):
        selected = differences.isel(
            time=np.flatnonzero(differences["time"].dt.month.values == month)
        )
        values = selected["difference"].values
        count = values.size
        mean = float(np.mean(values)) if count else np.nan
        gap = float(np.mean(selected["gap_ice_possible"].values)) if count else np.nan
        rows["mean_difference"].append(mean)
        rows["std_difference"].append(float(np.std(values, ddof=1)) if count > 1 else np.nan)
        rows["rms_difference"].append(float(np.sqrt(np.mean(values**2))) if count else np.nan)
        rows["correlation"].append(
            float(np.corrcoef(selected["own"].values, selected["reference"].values)[0, 1])
            if count > 2
            else np.nan
        )
        rows["gap_ice_possible"].append(gap)
        rows["gap_share"].append(-mean / gap if gap > 0 else np.nan)
        n_years.append(int(count))
        within.append(bool(np.isfinite(gap) and abs(mean) <= gap))
    dataset = xr.Dataset(
        {name: ("month", np.asarray(values)) for name, values in rows.items()},
        coords={"month": np.arange(1, 13)},
        attrs={"units": "1e6 km2", "difference": "own - reference"},
    )
    dataset["n_years"] = ("month", np.asarray(n_years))
    dataset["within_gaps"] = ("month", np.asarray(within))
    return dataset


def product_changes(own: OwnResults, reference: xr.Dataset) -> list[dict[str, Any]]:
    """Years in which either series switches to another source product."""
    changes = []
    sources = (("own", own.daily, "dataset_id"), ("reference", reference, "source_dataset"))
    for side, data, name in sources:
        if name not in data.coords and name not in data:
            continue
        labels = data[name]
        values = np.asarray(labels.values).astype(str)
        years = labels["time"].dt.year.values
        known = values != ""
        values, years = values[known], years[known]
        for position in np.flatnonzero(values[1:] != values[:-1]) + 1:
            changes.append(
                {
                    "side": side,
                    "year": int(years[position]),
                    "from": str(values[position - 1]),
                    "to": str(values[position]),
                }
            )
    return sorted(changes, key=lambda change: change["year"])


def transition_steps(own: OwnResults, reference: xr.Dataset) -> list[dict[str, Any]]:
    """Step of the deseasonalised difference at each product change.

    Differences minus their calendar-month mean over the ``STEP_REFERENCE_YEARS`` years
    before the change, compared after the change up to the next change or the end of
    the common data (Welch t-test). A step near zero means the change does not shift
    one series against the other. With few months after a change the test has little
    power: the p-value is reported, not turned into a verdict.
    """
    differences = _monthly_differences(own, reference)
    years = differences["time"].dt.year.values
    months = differences["time"].dt.month.values
    values = differences["difference"].values
    changes = product_changes(own, reference)
    steps = []
    for position, change in enumerate(changes):
        year = change["year"]
        before = (years >= year - STEP_REFERENCE_YEARS) & (years < year)
        later = [c["year"] for c in changes[position + 1 :] if c["year"] > year]
        after = (years >= year) & (years < (later[0] if later else years.max() + 1))
        seasonal = {m: values[before & (months == m)].mean() for m in np.unique(months[before])}
        anomalies = np.array(
            [
                v - seasonal[m] if m in seasonal else np.nan
                for v, m in zip(values, months, strict=True)
            ]
        )
        reference_part = anomalies[before & np.isfinite(anomalies)]
        after_part = anomalies[after & np.isfinite(anomalies)]
        p_value = np.nan
        if after_part.size > 1 and reference_part.size > 1:
            p_value = float(stats.ttest_ind(after_part, reference_part, equal_var=False).pvalue)
        step = float(after_part.mean() - reference_part.mean()) if after_part.size else np.nan
        steps.append(
            {
                **change,
                "step": step,
                "months_before": int(reference_part.size),
                "months_after": int(after_part.size),
                "p_value": p_value,
            }
        )
    return steps


def difference_drift(series: xr.Dataset, start: int, end: int) -> dict[str, Any]:
    """OLS trend of the yearly difference: how far the two trends drift apart."""
    trend = ols_trend(series["difference"], start=start, end=end)
    low, high = trend.interval_per_decade
    return {
        "month": series.attrs.get("month"),
        "first_year": trend.first_year,
        "last_year": trend.last_year,
        "drift_per_decade": trend.slope_per_decade,
        "drift_low_per_decade": low,
        "drift_high_per_decade": high,
        "p_value": trend.p_value,
    }


# --- Command line -------------------------------------------------------------------


def _write_rows(rows: list[dict[str, Any]], path: Path) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{value:.6g}" if isinstance(value, float) else value
                    for key, value in row.items()
                }
            )
    return path


def _dataset_rows(dataset: xr.Dataset, **extra: Any) -> list[dict[str, Any]]:
    rows = []
    for position in range(dataset.sizes["year"]):
        row: dict[str, Any] = {**extra, "year": int(dataset["year"].values[position])}
        for name, variable in dataset.data_vars.items():
            value = variable.values[position]
            if np.issubdtype(variable.dtype, np.datetime64):
                row[str(name)] = str(np.datetime_as_string(value, unit="D"))
            elif np.issubdtype(variable.dtype, np.bool_):
                row[str(name)] = bool(value)
            elif np.issubdtype(variable.dtype, np.integer):
                row[str(name)] = int(value)
            else:
                row[str(name)] = float(value)
        rows.append(row)
    return rows


def run_comparison(
    benchmarks_path: Path = DEFAULT_BENCHMARKS_PATH,
    analysis_path: Path = DEFAULT_ANALYSIS_PATH,
    daily_path: Path | None = None,
) -> list[Path]:
    """Write the comparison tables next to the pipeline's outputs."""
    benchmarks = load_benchmarks(benchmarks_path)
    analysis = load_analysis_config(analysis_path)
    output = analysis.output_directory
    daily_path = daily_path or output / "daily_indicators.nc"
    if not daily_path.is_file():
        raise BenchmarkError(
            f"{daily_path} not found; run: uv run python -m arctic_sea_ice.pipeline"
        )
    with xr.open_dataset(daily_path) as stored:
        daily = stored.sel(region=TOTAL).load()
    own = OwnResults(
        daily,
        extent_threshold=analysis.extent_threshold,
        area_minimum_concentration=analysis.area_minimum_concentration,
        minimum_windows=analysis.annual_minimum_windows,
        minimum_month_coverage=analysis.minimum_month_coverage,
    )
    index = benchmarks.sea_ice_index
    reference_monthly, reference_daily = read_monthly(index), read_daily(index)
    first, last = benchmarks.comparison.trend_period

    published = [c.as_record() for c in compare_published(benchmarks.published, own, index)]
    monthly_rows, trend_rows, drift_rows = [], [], []
    for month in benchmarks.comparison.months:
        series = compare_monthly_series(own, reference_monthly, month)
        monthly_rows += _dataset_rows(series, month=month)
        trend_rows += [{"month": month, **row} for row in compare_trends(series, first, last)]
        drift_rows.append(difference_drift(series, first, last))
    minima = compare_annual_minima(own, reference_daily, index.minimum_window_days)
    by_month = discrepancy_by_month(own, reference_monthly)
    by_month_rows = [
        {"month": int(month), **{str(n): by_month[n].values[i].item() for n in by_month.data_vars}}
        for i, month in enumerate(by_month["month"].values)
    ]
    steps = transition_steps(own, reference_monthly)

    written = [
        _write_rows(published, output / "comparison.csv"),
        _write_rows(monthly_rows, output / "nsidc_monthly_comparison.csv"),
        _write_rows(trend_rows, output / "nsidc_trend_comparison.csv"),
        _write_rows(
            _dataset_rows(minima, window_days=index.minimum_window_days),
            output / "nsidc_minima_comparison.csv",
        ),
        _write_rows(by_month_rows, output / "nsidc_discrepancy_by_month.csv"),
        _write_rows(drift_rows, output / "nsidc_discrepancy_drift.csv"),
    ]
    if steps:
        written.append(_write_rows(steps, output / "nsidc_discrepancy_steps.csv"))
    record = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "own_results": daily_path.as_posix(),
        "reference": access_record(index),
        "comparison": {
            "months": list(benchmarks.comparison.months),
            "trend_period": [first, last],
            "minimum_window_days": index.minimum_window_days,
        },
        "credits": [*CREDITS, f"NSIDC Sea Ice Index: {index.citation}"],
    }
    path = output / "comparison_provenance.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return [*written, path]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m arctic_sea_ice.comparison",
        description="Compare the exported results with the published NSIDC values.",
    )
    parser.add_argument("--benchmarks", type=Path, default=DEFAULT_BENCHMARKS_PATH)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS_PATH)
    parser.add_argument("--daily", type=Path, help="daily_indicators.nc (default: output dir)")
    args = parser.parse_args(argv)
    try:
        written = run_comparison(args.benchmarks, args.analysis, args.daily)
    except (BenchmarkError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for path in written:
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
