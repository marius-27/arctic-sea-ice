"""Incompatible comparisons are blocked, each with the reason (research plan, section 6).

"A daily minimum is never compared with a monthly mean; a trend over 1979-2025 is not
declared identical to one published for 1979-2026." Every rule of the comparison is
checked here: a blocked comparison carries no own value and no difference, only reasons.
Tests marked ``data`` apply the repository benchmarks to the exported results.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.benchmark import DEFAULT_BENCHMARKS_PATH, PublishedValue, load_benchmarks
from arctic_sea_ice.comparison import (
    BLOCKED,
    COMPARED,
    Comparison,
    OwnResults,
    compare_published,
)
from arctic_sea_ice.metrics import UNITS
from arctic_sea_ice.pipeline import DEFAULT_ANALYSIS_PATH, TOTAL, load_analysis_config

ROOT = Path(__file__).resolve().parents[1]
INDEX = load_benchmarks(ROOT / DEFAULT_BENCHMARKS_PATH).sea_ice_index


def _daily(drop: tuple[str, str] | None = None) -> xr.Dataset:
    """1979-01-01 to 2025-09-29 with a seasonal cycle; optionally without some days."""
    days = np.arange("1979-01-01", "2025-09-30", dtype="datetime64[D]")
    if drop is not None:
        days = days[(days < np.datetime64(drop[0])) | (days > np.datetime64(drop[1]))]
    year = days.astype("datetime64[Y]").astype(int) + 1970
    day_of_year = (days - days.astype("datetime64[Y]")).astype(int)
    extent = 11.0 + 4.0 * np.cos(2 * np.pi * (day_of_year + 10) / 365.25) - 0.075 * (year - 1979)
    return xr.Dataset(
        {
            "extent": ("time", extent, {"units": UNITS}),
            "area": ("time", 0.85 * extent, {"units": UNITS}),
        },
        coords={"time": days.astype("datetime64[ns]") + np.timedelta64(12, "h")},
    )


def _own(daily: xr.Dataset | None = None, **changes: Any) -> OwnResults:
    settings: dict[str, Any] = {
        "extent_threshold": 0.15,
        "area_minimum_concentration": 0.0,
        "minimum_windows": (1, 5),
        "minimum_month_coverage": 0.25,
    }
    settings.update(changes)
    return OwnResults(_daily() if daily is None else daily, **settings)


@pytest.fixture(scope="module")
def own() -> OwnResults:
    return _own()


def _value(**fields: Any) -> PublishedValue:
    base: dict[str, Any] = {
        "id": "test",
        "description": "test value",
        "indicator": "extent",
        "source": "test source",
        "url": "https://example.org",
        "verified": date(2026, 11, 9),
    }
    base.update(fields)
    return PublishedValue(**base)


MINIMUM_2012 = {"statistic": "annual_minimum", "window_days": 5, "year": 2012, "value": 3.39}
SEPTEMBER_2012 = {"statistic": "monthly_mean", "month": 9, "year": 2012, "value": 3.57}
TREND = {"statistic": "trend", "month": 9, "method": "ols", "start": 1979, "end": 2024}


def _compare(own: OwnResults, **fields: Any) -> Comparison:
    (result,) = compare_published((_value(**fields),), own, INDEX)
    return result


def _assert_blocked(result: Comparison, *fragments: str) -> None:
    assert result.status == BLOCKED
    assert result.own is None
    assert result.difference is None
    assert result.percent_difference is None
    reasons = " | ".join(result.reasons)
    for fragment in fragments:
        assert fragment in reasons, reasons


# --- Periods the data do not cover ----------------------------------------------------


@pytest.mark.parametrize("year", [1978, 2026])
def test_minimum_of_a_year_without_data(own: OwnResults, year: int) -> None:
    result = _compare(own, **{**MINIMUM_2012, "year": year})

    _assert_blocked(result, f"year {year} is not covered", "1979-01-01..2025-09-29")


@pytest.mark.parametrize(("month", "year"), [(10, 2025), (9, 2026), (12, 1978)])
def test_monthly_mean_of_a_month_without_data(own: OwnResults, month: int, year: int) -> None:
    result = _compare(own, **{**SEPTEMBER_2012, "month": month, "year": year})

    _assert_blocked(result, "is not covered by the data")


def test_monthly_mean_of_a_month_with_too_few_days() -> None:
    # As December 1987: two days of data only.
    own = _own(_daily(drop=("1987-12-03", "1987-12-31")))

    result = _compare(own, **{**SEPTEMBER_2012, "month": 12, "year": 1987})

    _assert_blocked(result, "December 1987 has too few days for a mean")


@pytest.mark.parametrize(
    ("start", "end"),
    [(1979, 2026), (1978, 2024), (2020, 2030)],
)
def test_trend_over_a_period_the_data_do_not_cover(own: OwnResults, start: int, end: int) -> None:
    result = _compare(own, **{**TREND, "start": start, "end": end, "value": -0.0741})

    _assert_blocked(
        result,
        f"period {start}-{end} is not covered",
        "September means exist for 1979-2025",
        "a trend over another period is not the published one",
    )


def test_published_1979_2026_trend_is_not_replaced_by_a_shorter_one(own: OwnResults) -> None:
    # The data reach 2025: a 1979-2025 trend exists but must not stand in for 1979-2026.
    shorter = _compare(own, **{**TREND, "end": 2025, "value": -0.0741})
    published = _compare(own, **{**TREND, "end": 2026, "value": -0.0741})

    assert shorter.status == COMPARED
    _assert_blocked(published, "period 1979-2026 is not covered")


# --- Statistics, windows and methods ------------------------------------------------


@pytest.mark.parametrize("window", [3, 7])
def test_minimum_with_a_window_that_is_not_computed(own: OwnResults, window: int) -> None:
    result = _compare(own, **{**MINIMUM_2012, "window_days": window})

    _assert_blocked(result, f"no {window}-day trailing minimum is computed", "windows: [1, 5]")


def test_minimum_window_follows_the_configuration() -> None:
    result = _compare(_own(minimum_windows=(1,)), **MINIMUM_2012)

    _assert_blocked(result, "no 5-day trailing minimum is computed", "windows: [1]")


@pytest.mark.parametrize("method", ["lowess", "spline"])
def test_trend_with_a_method_that_is_not_computed(own: OwnResults, method: str) -> None:
    result = _compare(own, **{**TREND, "method": method, "value": -0.0741})

    _assert_blocked(result, f"trend method {method!r} is not computed")


def test_a_daily_minimum_is_never_compared_with_a_monthly_mean(own: OwnResults) -> None:
    minimum = _compare(own, **MINIMUM_2012)
    september = _compare(own, **SEPTEMBER_2012)

    assert minimum.status == september.status == COMPARED
    assert minimum.own is not None and september.own is not None
    # Each is matched with its own statistic: the minimum lies below the monthly mean.
    assert minimum.own < september.own
    assert "trailing mean of daily" in minimum.definition
    assert "mean of daily extent, September" in september.definition


# --- Indicators and definitions -------------------------------------------------------


def test_an_indicator_that_is_not_computed(own: OwnResults) -> None:
    result = _compare(own, **{**SEPTEMBER_2012, "indicator": "volume"})

    _assert_blocked(result, "indicator 'volume' is not computed")


def test_area_with_another_concentration_floor(own: OwnResults) -> None:
    # Here area counts every concentration; NSIDC leaves out cells below 15 %.
    result = _compare(own, **{**SEPTEMBER_2012, "indicator": "area"})

    _assert_blocked(result, "area definitions differ", "from concentration 0", "from 0.15")


def test_area_with_the_same_concentration_floor_is_compared() -> None:
    result = _compare(
        _own(area_minimum_concentration=0.15), **{**SEPTEMBER_2012, "indicator": "area"}
    )

    assert result.status == COMPARED


def test_extent_with_another_threshold() -> None:
    own = _own(extent_threshold=0.10)

    for fields in (MINIMUM_2012, SEPTEMBER_2012, {**TREND, "value": -0.0741}):
        _assert_blocked(_compare(own, **fields), "extent thresholds differ: 0.1 here, 0.15")


def test_definition_with_another_threshold() -> None:
    result = _compare(_own(extent_threshold=0.20), statistic="definition", extent_threshold=0.15)

    assert result.status == BLOCKED
    assert "extent threshold 0.2 differs from the published 0.15" in result.reasons
    assert result.difference is None


def test_every_reason_is_reported() -> None:
    own = _own(extent_threshold=0.10)

    result = _compare(own, **{**MINIMUM_2012, "window_days": 3, "year": 2026})

    _assert_blocked(
        result,
        "extent thresholds differ",
        "no 3-day trailing minimum is computed",
        "year 2026 is not covered",
    )
    assert len(result.reasons) == 3


def test_blocked_records_leave_the_own_columns_empty(own: OwnResults) -> None:
    record = _compare(own, **{**MINIMUM_2012, "year": 2026}).as_record()

    assert record["status"] == BLOCKED
    assert (record["own"], record["difference"], record["percent_difference"]) == (None, None, None)
    assert record["reasons"]
    assert record["warnings"] == ""


# --- Compared, but with caveats -------------------------------------------------------


def test_minimum_next_to_a_data_gap_is_flagged() -> None:
    # The lowest days of the synthetic cycle (late June) fall in a gap, as the
    # September 2024 minimum does in the interim record.
    own = _own(_daily(drop=("2012-06-18", "2012-06-30")))

    result = _compare(own, **MINIMUM_2012)

    assert result.status == COMPARED
    assert any("may be missed" in warning for warning in result.warnings)


def test_minimum_of_the_partial_last_year_is_flagged(own: OwnResults) -> None:
    result = _compare(own, **{**MINIMUM_2012, "year": 2025, "value": 4.6})

    assert result.status == COMPARED
    assert "partial year: data end on 2025-09-29" in result.warnings


# --- The repository benchmarks on the exported results ---------------------------------


@pytest.mark.data
def test_repository_benchmarks_on_the_exported_results() -> None:
    path = ROOT / "data" / "processed" / "daily_indicators.nc"
    if not path.is_file():
        pytest.skip("daily_indicators.nc not built; run: uv run python -m arctic_sea_ice.pipeline")
    analysis = load_analysis_config(ROOT / DEFAULT_ANALYSIS_PATH)
    benchmarks = load_benchmarks(ROOT / DEFAULT_BENCHMARKS_PATH)
    with xr.open_dataset(path) as stored:
        daily = stored.sel(region=TOTAL).load()
    own = OwnResults(
        daily,
        analysis.extent_threshold,
        analysis.area_minimum_concentration,
        analysis.annual_minimum_windows,
        analysis.minimum_month_coverage,
    )

    results = {r.id: r for r in compare_published(benchmarks.published, own, INDEX)}

    for identifier in (
        "nsidc_minimum_2026",
        "nsidc_september_2026",
        "nsidc_september_trend_1979_2026",
    ):
        _assert_blocked(results[identifier], "not covered")
    record = results["nsidc_record_minimum_2012"]
    assert record.status == COMPARED
    assert record.own_date == "2012-09-17" == record.published_date
    assert record.difference is not None and -0.3 < record.difference < 0.0
    assert results["c3s_extent_definition"].status == COMPARED
    # The reference window (5 days, as NSIDC) is among the configured ones.
    assert INDEX.minimum_window_days in analysis.annual_minimum_windows
