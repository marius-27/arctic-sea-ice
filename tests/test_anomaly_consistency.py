"""Consistency of the 1991-2020 baseline and the anomalies built on it.

Properties that hold for any series are checked on random monthly data with gaps;
tests marked ``data`` check the tables exported by the pipeline into
``data/processed`` and are skipped when those are absent (as in CI).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.climatology import monthly_anomalies, monthly_climatology
from arctic_sea_ice.metrics import UNITS
from arctic_sea_ice.pipeline import CREDITS, TOTAL

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
CDR = "OSISAF-GLO-SEAICE_CONC_TIMESERIES-NH-LA-OBS"
REGIONS = ["a", "b", "c"]


def _random_monthly(seed: int = 0, gaps: bool = True) -> xr.Dataset:
    """1985-2025, three regions, seasonal cycle + trend + noise, some months empty."""
    rng = np.random.default_rng(seed)
    time = np.arange("1985-01", "2026-01", dtype="datetime64[M]")
    month = time.astype(int) % 12
    year = time.astype("datetime64[Y]").astype(int) + 1970
    base = 8 + 4 * np.cos(2 * np.pi * month / 12) - 0.05 * (year - 1985)
    extent = np.stack(
        [base * share + rng.normal(0, 0.2, time.size) for share in (0.6, 0.3, 0.1)], axis=1
    )
    if gaps:
        # A few empty months, as in 1986 and 1987, but never in every region at once.
        extent[rng.choice(time.size, 12, replace=False), 0] = np.nan
    return xr.Dataset(
        {
            "extent": (("time", "region"), extent, {"units": UNITS}),
            "area": (("time", "region"), 0.85 * extent, {"units": UNITS}),
        },
        coords={"time": time.astype("datetime64[ns]"), "region": REGIONS},
    )


def _baseline(da: xr.DataArray) -> xr.DataArray:
    years = da["time"].dt.year
    return da.sel(time=(years >= 1991) & (years <= 2020))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_baseline_anomalies_average_to_zero(seed: int) -> None:
    monthly = _random_monthly(seed)

    anomalies = monthly_anomalies(monthly, monthly_climatology(monthly))

    mean = _baseline(anomalies["extent_anomaly"]).groupby("time.month").mean()
    assert float(abs(mean).max()) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("seed", [0, 1])
def test_baseline_anomaly_spread_is_the_climatology_std(seed: int) -> None:
    monthly = _random_monthly(seed)
    climatology = monthly_climatology(monthly)

    anomalies = monthly_anomalies(monthly, climatology)

    std = _baseline(anomalies["area_anomaly"]).groupby("time.month").std(ddof=1)
    np.testing.assert_allclose(std.values, climatology["area_std"].values, rtol=1e-12)


def test_regional_anomalies_add_up_to_the_total_anomaly() -> None:
    # With the same months in every region, mean and anomaly are additive.
    regional = _random_monthly(gaps=False)
    total = regional.sum("region").expand_dims(region=[TOTAL])
    total["extent"].attrs["units"] = UNITS
    both = xr.concat([total, regional], dim="region")

    anomalies = monthly_anomalies(both, monthly_climatology(both))["extent_anomaly"]

    np.testing.assert_allclose(
        anomalies.sel(region=REGIONS).sum("region").values,
        anomalies.sel(region=TOTAL).values,
        atol=1e-12,
    )


def test_values_outside_the_baseline_do_not_change_it() -> None:
    monthly = _random_monthly()
    changed = monthly.copy(deep=True)
    years = changed["time"].dt.year
    changed["extent"] = changed["extent"].where((years >= 1991) & (years <= 2020), 99.0)

    original, altered = monthly_climatology(monthly), monthly_climatology(changed)

    xr.testing.assert_identical(original, altered)


def test_a_constant_offset_cancels_and_a_scale_keeps_percentages() -> None:
    monthly = _random_monthly()
    anomalies = monthly_anomalies(monthly, monthly_climatology(monthly))

    shifted = monthly + 1.0
    scaled = monthly * 3.0
    for ds in (shifted, scaled):
        ds["extent"].attrs["units"] = UNITS
        ds["area"].attrs["units"] = UNITS
    shifted_anomalies = monthly_anomalies(shifted, monthly_climatology(shifted))
    scaled_anomalies = monthly_anomalies(scaled, monthly_climatology(scaled))

    np.testing.assert_allclose(
        shifted_anomalies["extent_anomaly"], anomalies["extent_anomaly"], atol=1e-12
    )
    np.testing.assert_allclose(
        scaled_anomalies["extent_percent_anomaly"],
        anomalies["extent_percent_anomaly"],
        rtol=1e-12,
        atol=1e-9,
    )


def test_percent_anomaly_is_relative_to_the_baseline_mean() -> None:
    monthly = _random_monthly()
    climatology = monthly_climatology(monthly)

    anomalies = monthly_anomalies(monthly, climatology)

    mean = climatology["extent_mean"].sel(month=monthly["time"].dt.month).drop_vars("month")
    np.testing.assert_allclose(
        anomalies["extent_percent_anomaly"], 100 * anomalies["extent_anomaly"] / mean, rtol=1e-12
    )


# --- Exported tables ----------------------------------------------------------------


def _processed(name: str) -> Path:
    path = PROCESSED / name
    if not path.is_file():
        pytest.skip(f"{name} not built; run: uv run python -m arctic_sea_ice.pipeline")
    return path


def _rows(name: str) -> list[dict[str, str]]:
    with _processed(name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.data
def test_exported_baseline_anomalies_average_to_zero() -> None:
    sums: dict[tuple[str, int], list[float]] = {}
    for row in _rows("monthly_indicators.csv"):
        if 1991 <= int(row["time"][:4]) <= 2020 and row["extent_anomaly"]:
            key = (row["region"], int(row["time"][5:7]))
            sums.setdefault(key, []).append(float(row["extent_anomaly"]))

    assert len(sums) == 12 * 12  # 11 regions + total, 12 months
    # Six significant digits in the CSV.
    assert max(abs(float(np.mean(values))) for values in sums.values()) < 1e-4


@pytest.mark.data
def test_exported_climatology_matches_the_exported_monthly_means() -> None:
    values: dict[tuple[str, int], list[float]] = {}
    for row in _rows("monthly_indicators.csv"):
        if 1991 <= int(row["time"][:4]) <= 2020 and row["extent"]:
            values.setdefault((row["region"], int(row["time"][5:7])), []).append(
                float(row["extent"])
            )

    for row in _rows("monthly_climatology.csv"):
        sample = values[(row["region"], int(row["month"]))]
        assert int(row["extent_n_years"]) == len(sample) == 30
        assert float(row["extent_mean"]) == pytest.approx(np.mean(sample), rel=1e-4, abs=1e-6)


@pytest.mark.data
def test_exported_baseline_lies_in_the_climate_data_record() -> None:
    with xr.open_dataset(_processed("daily_indicators.nc")) as daily:
        years = daily["time"].dt.year
        sources = set(daily["dataset_id"].sel(time=(years >= 1991) & (years <= 2020)).values)

    assert sources == {CDR}


@pytest.mark.data
def test_exported_regions_add_up_to_the_total() -> None:
    with xr.open_dataset(_processed("daily_indicators.nc")) as daily:
        regions = daily.drop_sel(region=TOTAL).sum("region")
        for name in ("extent", "area", "ocean_area", "missing_area"):
            np.testing.assert_allclose(
                regions[name].values, daily[name].sel(region=TOTAL).values, atol=1e-9
            )


@pytest.mark.data
def test_exported_tables_carry_their_provenance() -> None:
    record = json.loads(_processed("provenance.json").read_text(encoding="utf-8"))

    assert record["credits"] == list(CREDITS)
    assert record["parameters"]["baseline"] == [1991, 2020]
    assert [source["series"] for source in record["sources"]] == ["cdr", "icdr"]
    assert all(source["months"] > 0 for source in record["sources"])
