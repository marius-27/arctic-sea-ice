"""Tests for the comparison with published values and the NSIDC series.

Own results are a synthetic daily series (1979 to 2025-09-29, like the downloaded
record) with a known seasonal cycle and decline; the reference is the same series
shifted by a known offset, so every difference is known exactly.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import yaml

from arctic_sea_ice.benchmark import (
    DEFAULT_BENCHMARKS_PATH,
    PublishedValue,
    load_benchmarks,
)
from arctic_sea_ice.comparison import (
    BLOCKED,
    COMPARED,
    PRODUCT_WARNING,
    STEP_REFERENCE_YEARS,
    OwnResults,
    compare_annual_minima,
    compare_monthly_series,
    compare_published,
    compare_trends,
    difference_drift,
    discrepancy_by_month,
    main,
    product_changes,
    run_comparison,
    transition_steps,
)
from arctic_sea_ice.metrics import UNITS
from arctic_sea_ice.pipeline import DEFAULT_ANALYSIS_PATH, TOTAL

ROOT = Path(__file__).resolve().parents[1]
INDEX = load_benchmarks(ROOT / DEFAULT_BENCHMARKS_PATH).sea_ice_index
DECLINE = -0.075  # per year
OFFSET = 0.3  # the reference is higher by this much


def _extent(days: np.ndarray) -> np.ndarray:
    year = days.astype("datetime64[Y]").astype(int) + 1970
    day_of_year = (days - days.astype("datetime64[Y]")).astype(int)
    return 11.0 + 4.0 * np.cos(2 * np.pi * (day_of_year + 10) / 365.25) + DECLINE * (year - 1979)


def _daily(last: str = "2025-09-29") -> xr.Dataset:
    days = np.arange(np.datetime64("1979-01-01"), np.datetime64(last) + np.timedelta64(1, "D"))
    extent = _extent(days)
    return xr.Dataset(
        {
            "extent": ("time", extent, {"units": UNITS}),
            "area": ("time", 0.85 * extent, {"units": UNITS}),
        },
        coords={"time": days.astype("datetime64[ns]") + np.timedelta64(12, "h")},
    )


def _own(**changes) -> OwnResults:
    settings: dict[str, Any] = {
        "extent_threshold": 0.15,
        "area_minimum_concentration": 0.0,
        "minimum_windows": (1, 5),
        "minimum_month_coverage": 0.25,
    }
    settings.update(changes)
    return OwnResults(_daily(), **settings)


@pytest.fixture(scope="module")
def own() -> OwnResults:
    return _own()


def _value(**fields) -> PublishedValue:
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


# --- Published values that match -----------------------------------------------------


def test_annual_minimum_with_the_same_window(own: OwnResults) -> None:
    value = _value(statistic="annual_minimum", window_days=5, year=2012, value=3.39)

    (result,) = compare_published((value,), own, INDEX)

    assert result.status == COMPARED
    assert result.own is not None
    # A smooth cycle: the 5-day trailing minimum is within a hair of the daily one.
    days = np.arange("2012-01-01", "2013-01-01", dtype="datetime64[D]")
    assert result.own == pytest.approx(_extent(days).min(), abs=0.01)
    assert result.difference == pytest.approx(result.own - 3.39)
    assert result.percent_difference == pytest.approx(100 * (result.own - 3.39) / 3.39)
    assert result.own_date is not None and result.own_date.startswith("2012-")
    assert result.warnings[0] == PRODUCT_WARNING
    assert "5-day trailing" in result.definition


def test_monthly_mean_of_the_same_month(own: OwnResults) -> None:
    value = _value(statistic="monthly_mean", month=9, year=2012, value=4.0)

    (result,) = compare_published((value,), own, INDEX)

    days = np.arange("2012-09-01", "2012-10-01", dtype="datetime64[D]")
    assert result.status == COMPARED
    assert result.own == pytest.approx(_extent(days).mean())
    assert result.warnings == (PRODUCT_WARNING,)


def test_partial_month_is_compared_with_a_warning(own: OwnResults) -> None:
    value = _value(statistic="monthly_mean", month=9, year=2025, value=4.75)

    (result,) = compare_published((value,), own, INDEX)

    assert result.status == COMPARED
    assert "mean of 29 of 30 days" in result.warnings


def test_trend_over_the_same_period_and_method(own: OwnResults) -> None:
    value = _value(statistic="trend", month=9, method="ols", start=1979, end=2024, value=-0.0741)

    (result,) = compare_published((value,), own, INDEX)

    assert result.status == COMPARED
    assert result.own == pytest.approx(DECLINE, abs=1e-3)
    assert result.own is not None
    assert result.own_low is not None and result.own_high is not None
    assert result.own_low <= result.own <= result.own_high
    assert "1979-2024" in result.definition


def test_matching_definition(own: OwnResults) -> None:
    value = _value(statistic="definition", extent_threshold=0.15)

    (result,) = compare_published((value,), own, INDEX)

    assert (result.status, result.own, result.published, result.difference) == (
        COMPARED,
        0.15,
        0.15,
        0.0,
    )


def test_record_holds_the_comparison(own: OwnResults) -> None:
    value = _value(statistic="annual_minimum", window_days=5, year=2012, value=3.39)

    record = compare_published((value,), own, INDEX)[0].as_record()

    assert record["status"] == COMPARED
    assert record["reasons"] == ""
    assert record["warnings"] == PRODUCT_WARNING
    assert record["verified"] == "2026-11-09"
    assert record["source"] == "test source"


def test_own_results_need_the_total_series() -> None:
    regional = _daily().expand_dims(region=["a"])

    with pytest.raises(ValueError, match="total series"):
        OwnResults(regional, 0.15, 0.0, (1,), 0.25)


# --- Year by year against the reference series ---------------------------------------


def _reference_monthly(own: OwnResults) -> xr.Dataset:
    reference = own.monthly[["extent", "area"]] + OFFSET
    # The reference lacks two months, as NSIDC in December 1987 and January 1988.
    return reference.where(
        ~reference["time"].isin(np.array(["1987-12-01", "1988-01-01"], dtype="datetime64[ns]"))
    )


def test_monthly_series_over_common_years(own: OwnResults) -> None:
    series = compare_monthly_series(own, _reference_monthly(own), 9)

    assert series["year"].values.tolist() == list(range(1979, 2026))
    assert series["difference"].values == pytest.approx(-OFFSET)
    assert series.attrs["month"] == 9


def test_monthly_series_skip_years_missing_on_either_side(own: OwnResults) -> None:
    series = compare_monthly_series(own, _reference_monthly(own), 1)

    assert 1988 not in series["year"].values
    assert 2025 in series["year"].values


def test_trends_over_identical_years(own: OwnResults) -> None:
    series = compare_monthly_series(own, _reference_monthly(own), 9)

    rows = compare_trends(series, 1979, 2024)

    assert [row["method"] for row in rows] == ["ols", "theil_sen"]
    for row in rows:
        # A constant offset changes no trend.
        assert row["difference_per_decade"] == pytest.approx(0.0, abs=1e-9)
        assert row["own_per_decade"] == pytest.approx(10 * DECLINE, abs=1e-2)
        assert row["intervals_overlap"]
        assert (row["first_year"], row["last_year"]) == (1979, 2024)


def test_trends_need_both_series_over_the_period(own: OwnResults) -> None:
    series = compare_monthly_series(own, _reference_monthly(own), 9)

    with pytest.raises(ValueError, match="1979-2026"):
        compare_trends(series, 1979, 2026)


def test_annual_minima_with_the_same_window(own: OwnResults) -> None:
    reference = _daily(last="2026-11-29")
    reference["extent"] = reference["extent"] + OFFSET

    minima = compare_annual_minima(own, reference, 5)

    assert minima["year"].values.tolist() == list(range(1979, 2026))
    assert minima["difference"].values == pytest.approx(-OFFSET)
    assert (minima["days_apart"] == 0).all()
    assert minima.attrs["window_days"] == 5


# --- Command line, on the repository configuration -----------------------------------


@pytest.fixture
def workspace(tmp_path: Path, own: OwnResults) -> dict[str, Path]:
    """A daily table like the pipeline's and an NSIDC copy built from it."""
    out = tmp_path / "processed"
    out.mkdir()
    daily = _daily()
    regional = xr.concat([daily, daily * 0], dim="region").assign_coords(region=[TOTAL, "a"])
    regional.to_netcdf(out / "daily_indicators.nc", engine="h5netcdf")

    analysis = yaml.safe_load((ROOT / DEFAULT_ANALYSIS_PATH).read_text(encoding="utf-8"))
    analysis["output_directory"] = str(out)
    analysis_path = tmp_path / "analysis.yaml"
    analysis_path.write_text(yaml.safe_dump(analysis), encoding="utf-8")

    nsidc = tmp_path / "nsidc"
    benchmarks = yaml.safe_load((ROOT / DEFAULT_BENCHMARKS_PATH).read_text(encoding="utf-8"))
    benchmarks["sea_ice_index"]["data_directory"] = str(nsidc)
    benchmarks_path = tmp_path / "benchmarks.yaml"
    benchmarks_path.write_text(yaml.safe_dump(benchmarks), encoding="utf-8")

    monthly = _reference_monthly(own)

    def fetch(url: str) -> bytes:
        if url.endswith("daily_v4.0.csv"):
            lines = ["Year, Month, Day, Extent, Missing, Source Data", "YYYY, MM, DD, x, x, x"]
            days = np.arange("1979-01-01", "2026-11-30", dtype="datetime64[D]")
            for day, value in zip(days, _extent(days) + OFFSET, strict=True):
                y, m, d = str(day).split("-")
                lines.append(f"{y}, {m}, {d}, {value:.3f}, 0.000, ['x']")
            return ("\n".join(lines) + "\n").encode()
        month = int(url.rsplit("N_", 1)[1][:2])
        lines = ["year, mo,source_dataset, region, extent,   area"]
        for time in monthly["time"].values[monthly["time"].dt.month.values == month]:
            row = monthly.sel(time=time)
            year = str(time)[:4]
            if np.isnan(float(row["extent"])):
                lines.append(f"{year}, {month}, -9999, N, -9999, -9999")
            else:
                lines.append(
                    f"{year}, {month}, NSIDC-0051, N, {float(row['extent']):.2f}, "
                    f"{float(row['area']):.2f}"
                )
        return ("\n".join(lines) + "\n").encode()

    from arctic_sea_ice.benchmark import download

    download(replace(INDEX, data_directory=nsidc), fetch=fetch)
    return {"analysis": analysis_path, "benchmarks": benchmarks_path, "out": out}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_comparison_tables_are_written(workspace: dict[str, Path]) -> None:
    written = run_comparison(workspace["benchmarks"], workspace["analysis"])

    # No product change in the synthetic series: no step table.
    assert sorted(path.name for path in written) == [
        "comparison.csv",
        "comparison_provenance.json",
        "nsidc_discrepancy_by_month.csv",
        "nsidc_discrepancy_drift.csv",
        "nsidc_minima_comparison.csv",
        "nsidc_monthly_comparison.csv",
        "nsidc_trend_comparison.csv",
    ]
    by_month = _rows(workspace["out"] / "nsidc_discrepancy_by_month.csv")
    assert [int(row["month"]) for row in by_month] == list(range(1, 13))
    assert all(abs(float(row["mean_difference"]) + OFFSET) < 0.01 for row in by_month)
    drift = _rows(workspace["out"] / "nsidc_discrepancy_drift.csv")
    assert [int(row["month"]) for row in drift] == [3, 9]
    assert all(abs(float(row["drift_per_decade"])) < 0.01 for row in drift)
    published = {row["id"]: row for row in _rows(workspace["out"] / "comparison.csv")}
    assert published["nsidc_record_minimum_2012"]["status"] == COMPARED
    assert published["nsidc_minimum_2026"]["status"] == BLOCKED
    assert "2026" in published["nsidc_minimum_2026"]["reasons"]

    trends = _rows(workspace["out"] / "nsidc_trend_comparison.csv")
    assert [(row["month"], row["method"]) for row in trends] == [
        ("3", "ols"),
        ("3", "theil_sen"),
        ("9", "ols"),
        ("9", "theil_sen"),
    ]
    assert all(abs(float(row["difference_per_decade"])) < 1e-3 for row in trends)

    monthly = _rows(workspace["out"] / "nsidc_monthly_comparison.csv")
    assert {row["month"] for row in monthly} == {"3", "9"}
    assert float(monthly[0]["difference"]) == pytest.approx(-OFFSET, abs=0.006)

    record = json.loads((workspace["out"] / "comparison_provenance.json").read_text("utf-8"))
    assert record["comparison"]["trend_period"] == [1979, 2024]
    assert record["reference"]["doi"] == INDEX.doi
    assert any(credit.startswith("NSIDC Sea Ice Index: Fetterer") for credit in record["credits"])


def test_command_line_without_the_pipeline_output(
    workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    (workspace["out"] / "daily_indicators.nc").unlink()

    with pytest.raises(SystemExit) as stopped:
        main(
            ["--benchmarks", str(workspace["benchmarks"]), "--analysis", str(workspace["analysis"])]
        )

    assert stopped.value.code == 1
    assert "arctic_sea_ice.pipeline" in capsys.readouterr().err


# --- Discrepancy diagnostics --------------------------------------------------------


def _with_products(gap: float = 1.5) -> OwnResults:
    """Own series from two products (change in 2021) with a constant coastal gap."""
    daily = _daily()
    days = daily["time"].values
    product = np.where(days < np.datetime64("2021-01-01"), "CDR", "ICDR")
    daily = daily.assign_coords(dataset_id=("time", product))
    daily["missing_area_ice_possible"] = xr.full_like(daily["extent"], gap)
    return OwnResults(daily, 0.15, 0.0, (1, 5), 0.25)


def _reference(own: OwnResults, offset, *, source_change: int | None = None) -> xr.Dataset:
    """Reference = own monthly extent minus ``offset(time)`` (a known difference)."""
    reference = own.monthly[["extent"]].copy()
    reference["extent"] = reference["extent"] - offset(reference["time"])
    labels = np.full(reference.sizes["time"], "OLD")
    if source_change is not None:
        labels[reference["time"].dt.year.values >= source_change] = "NEW"
    return reference.assign_coords(source_dataset=("time", labels))


def test_discrepancy_by_month_against_the_coastal_gaps() -> None:
    own = _with_products(gap=1.5)
    # The reference is higher by 1.2 in March, 0.3 in September, 0.6 otherwise.
    month_offset = {3: -1.2, 9: -0.3}

    def offset(time):
        return xr.DataArray(
            [month_offset.get(int(m), -0.6) for m in time.dt.month.values], dims="time"
        )

    result = discrepancy_by_month(own, _reference(own, offset))

    assert result["month"].values.tolist() == list(range(1, 13))
    assert float(result["mean_difference"].sel(month=3)) == pytest.approx(-1.2)
    assert float(result["mean_difference"].sel(month=9)) == pytest.approx(-0.3)
    assert float(result["std_difference"].sel(month=9)) == pytest.approx(0.0, abs=1e-12)
    assert float(result["correlation"].sel(month=9)) == pytest.approx(1.0)
    assert float(result["gap_ice_possible"].sel(month=3)) == pytest.approx(1.5)
    assert float(result["gap_share"].sel(month=3)) == pytest.approx(1.2 / 1.5)
    assert bool(result["within_gaps"].all())
    assert result["n_years"].sel(month=9).item() == 47  # 1979-2025
    assert result["n_years"].sel(month=12).item() == 46  # December 2025 not covered


def test_a_difference_larger_than_the_gaps_is_not_explained_by_them() -> None:
    own = _with_products(gap=0.2)

    result = discrepancy_by_month(own, _reference(own, lambda time: -0.5))

    assert not bool(result["within_gaps"].any())
    assert float(result["gap_share"].sel(month=1)) == pytest.approx(2.5)


def test_without_gap_information_nothing_is_claimed() -> None:
    own = _own()

    result = discrepancy_by_month(own, _reference(own, lambda time: -0.5))

    assert bool(result["gap_share"].isnull().all())
    assert not bool(result["within_gaps"].any())


def test_product_changes_on_both_sides() -> None:
    own = _with_products()

    changes = product_changes(own, _reference(own, lambda time: 0.0, source_change=2025))

    assert changes == [
        {"side": "own", "year": 2021, "from": "CDR", "to": "ICDR"},
        {"side": "reference", "year": 2025, "from": "OLD", "to": "NEW"},
    ]


def test_months_without_a_reference_source_are_not_a_change() -> None:
    own = _own()
    reference = _reference(own, lambda time: 0.0)
    labels = reference["source_dataset"].values.copy()
    labels[100:102] = ""  # like the -9999 rows of December 1987 and January 1988
    reference = reference.assign_coords(source_dataset=("time", labels))

    assert product_changes(own, reference) == []


def test_a_step_at_a_product_change_is_measured() -> None:
    own = _with_products()

    def offset(time):
        # From 2021 the reference falls 0.2 below the own series: a step of +0.2.
        return xr.where(time.dt.year >= 2021, 0.2, 0.0)

    (step,) = transition_steps(own, _reference(own, offset))

    assert (step["side"], step["year"]) == ("own", 2021)
    assert step["step"] == pytest.approx(0.2)
    assert step["months_before"] == 12 * STEP_REFERENCE_YEARS
    assert step["months_after"] == 57  # 2021-01 to 2025-09


def test_no_step_without_a_shift() -> None:
    own = _with_products()
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.05, own.monthly.sizes["time"])

    (step,) = transition_steps(own, _reference(own, lambda time: xr.DataArray(noise, dims="time")))

    assert abs(step["step"]) < 0.03
    assert step["p_value"] > 0.05


def test_each_step_ends_at_the_next_change() -> None:
    own = _with_products()

    steps = transition_steps(own, _reference(own, lambda time: 0.0, source_change=2025))

    assert [(s["side"], s["year"], s["months_after"]) for s in steps] == [
        ("own", 2021, 48),  # 2021-2024, before the reference changes in 2025
        ("reference", 2025, 9),
    ]


def test_drift_of_the_difference_explains_the_trend_difference() -> None:
    own = _own()

    def offset(time):
        # The difference grows by 0.004 per year: trends drift apart by 0.04 per decade.
        return 0.004 * (time.dt.year - 1979)

    series = compare_monthly_series(own, _reference(own, offset), 9)

    drift = difference_drift(series, 1979, 2024)
    (ols, _) = compare_trends(series, 1979, 2024)

    assert drift["drift_per_decade"] == pytest.approx(0.04)
    assert ols["difference_per_decade"] == pytest.approx(drift["drift_per_decade"])
    assert drift["month"] == 9
    assert drift["drift_low_per_decade"] <= 0.04 <= drift["drift_high_per_decade"]
