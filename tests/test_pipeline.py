"""Tests for the pipeline that rebuilds the exported tables from configuration.

A tiny month cache with two series on different grids stands in for the downloads;
a synthetic daily table over 1990-2021 stands in for the slow part where the
climatology needs the whole 1991-2020 baseline.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from arctic_sea_ice.ingest import ChunkCache, SubsetRequest, load_ingest_config, month_chunks
from arctic_sea_ice.metrics import UNITS
from arctic_sea_ice.pipeline import (
    CREDITS,
    DEFAULT_ANALYSIS_PATH,
    TOTAL,
    AnalysisConfig,
    PipelineError,
    build_products,
    compute_daily,
    load_analysis_config,
    main,
    run,
    series_paths,
    write_products,
)

ROOT = Path(__file__).resolve().parents[1]
CDR, ICDR = "CDR-TEST", "ICDR-TEST"
GRIDS = {CDR: [0.0, 10.0, 20.0], ICDR: [0.0, 20.0]}


# --- Configuration ------------------------------------------------------------------


def test_repository_analysis_config() -> None:
    config = load_analysis_config(ROOT / DEFAULT_ANALYSIS_PATH)

    assert config.series == ("cdr", "icdr")
    assert config.extent_threshold == 0.15
    assert config.area_minimum_concentration == 0.0
    assert config.baseline == (1991, 2020)
    assert config.annual_minimum_windows == (1, 5)
    assert (ROOT / config.regions).is_file()
    assert config.output_directory == Path("data/processed")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "blue"}, "unknown fields"),
        ({"baseline": None}, "missing fields"),
        ({"baseline": [1991, 2000, 2020]}, "baseline"),
    ],
)
def test_invalid_analysis_config(tmp_path: Path, change: dict, message: str) -> None:
    raw = yaml.safe_load((ROOT / DEFAULT_ANALYSIS_PATH).read_text(encoding="utf-8"))
    raw.update(change)
    raw = {key: value for key, value in raw.items() if value is not None}
    path = tmp_path / "analysis.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(PipelineError, match=message):
        load_analysis_config(path)


# --- A tiny month cache -------------------------------------------------------------


class GridDownloader:
    """Writes every requested day at 50 % ice on the grid of the dataset."""

    def download(self, request: SubsetRequest, output: Path) -> Path:
        days = np.arange(
            np.datetime64(request.start), np.datetime64(request.end) + np.timedelta64(1, "D")
        )
        longitude = GRIDS[request.dataset_id]
        shape = (days.size, 2, len(longitude))
        dims = ("time", "latitude", "longitude")
        output.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {
                "ice_conc": (dims, np.full(shape, 50.0), {"units": "%"}),
                "status_flag": (dims, np.zeros(shape, dtype=np.float32)),
            },
            coords={
                "time": days.astype("datetime64[ns]") + np.timedelta64(12, "h"),
                "latitude": [60.0, 70.0],
                "longitude": longitude,
            },
        ).to_netcdf(output, engine="h5netcdf")
        return output


def _series(dataset_id: str, start: str, end: str) -> dict:
    return {
        "description": dataset_id,
        "dataset_id": dataset_id,
        "version": "1",
        "part": "default",
        "variables": ["ice_conc", "status_flag"],
        "start": start,
        "end": end,
    }


@pytest.fixture
def setup(tmp_path: Path) -> dict[str, Path]:
    """Ingest and analysis configurations, regions and a filled month cache."""
    ingest_path = tmp_path / "ingest.yaml"
    ingest_path.write_text(
        yaml.safe_dump(
            {
                "data_directory": str(tmp_path / "raw"),
                "series": {
                    "cdr": _series(CDR, "2020-12-30", "2020-12-31"),
                    "icdr": _series(ICDR, "2021-01-01", "2021-01-02"),
                },
            }
        ),
        encoding="utf-8",
    )
    ingest = load_ingest_config(ingest_path)
    cache = ChunkCache(
        ingest.data_directory, GridDownloader(), clock=lambda: "2026-11-30T12:00:00+00:00"
    )
    for series in ingest.series:
        cache.fetch_period(series.request)

    regions_path = tmp_path / "regions.geojson"
    ring = [[-1, 50], [15, 50], [15, 80], [-1, 80], [-1, 50]]
    regions_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"name": "west", "priority": 1},
                        "geometry": {"type": "Polygon", "coordinates": [ring]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    analysis = yaml.safe_load((ROOT / DEFAULT_ANALYSIS_PATH).read_text(encoding="utf-8"))
    analysis.update(regions=str(regions_path), output_directory=str(tmp_path / "out"))
    analysis_path = tmp_path / "analysis.yaml"
    analysis_path.write_text(yaml.safe_dump(analysis), encoding="utf-8")
    return {"ingest": ingest_path, "analysis": analysis_path, "root": tmp_path}


def test_series_paths_lists_every_cached_month(setup: dict[str, Path]) -> None:
    ingest = load_ingest_config(setup["ingest"])

    paths = series_paths(ingest.series[0], ingest.data_directory)

    assert [path.name for path in paths] == [f"{CDR}_2020-12.nc"]


def test_a_month_not_downloaded_stops_the_pipeline(setup: dict[str, Path]) -> None:
    ingest = load_ingest_config(setup["ingest"])
    series = ingest.series[1]
    longer = replace(
        series, request=replace(series.request, end=series.request.end.replace(month=3))
    )

    # January was cached for 1-2 January only: a different request, so not cached either.
    with pytest.raises(PipelineError, match=r"3 month\(s\) not downloaded \(2021-01..2021-03\)"):
        series_paths(longer, ingest.data_directory)


def test_daily_table_joins_series_and_adds_the_total(setup: dict[str, Path]) -> None:
    daily = compute_daily(load_analysis_config(setup["analysis"]), setup["ingest"])

    assert daily["region"].values.tolist() == [TOTAL, "west", "other"]
    assert daily["dataset_id"].values.tolist() == [CDR, CDR, ICDR, ICDR]
    total = daily["extent"].sel(region=TOTAL)
    assert total.values.tolist() == pytest.approx(
        daily["extent"].sel(region=["west", "other"]).sum("region").values.tolist()
    )
    # 2 of 3 columns are west on the first grid, 1 of 2 on the second.
    west_share = (daily["extent"].sel(region="west") / total).values
    assert west_share.tolist() == pytest.approx([2 / 3, 2 / 3, 1 / 2, 1 / 2])
    assert daily["extent"].attrs["units"] == UNITS


def test_overlapping_series_are_rejected(setup: dict[str, Path], tmp_path: Path) -> None:
    raw = yaml.safe_load(setup["ingest"].read_text(encoding="utf-8"))
    raw["series"]["icdr"]["start"] = "2020-12-31"
    raw["series"]["icdr"]["end"] = "2020-12-31"
    path = tmp_path / "overlap.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    ingest = load_ingest_config(path)
    ChunkCache(ingest.data_directory, GridDownloader()).fetch_period(ingest.series[1].request)

    with pytest.raises(PipelineError, match="overlap"):
        compute_daily(load_analysis_config(setup["analysis"]), path)


# --- Products from a synthetic daily table ------------------------------------------


def _synthetic_daily() -> xr.Dataset:
    """1990-2021, two regions: a = 2 + cos(2 pi (month - 1) / 12), b = 1.

    Each month repeats exactly every year, so every anomaly is zero; the total has its
    minimum, 2, all through July.
    """
    days = np.arange("1990-01-01", "2022-01-01", dtype="datetime64[D]")
    month = days.astype("datetime64[M]").astype(int) % 12 + 1
    a = 2.0 + np.cos(2 * np.pi * (month - 1) / 12)
    b = np.ones(days.size)
    extent = np.stack([a + b, a, b], axis=1)
    data = {
        name: (("time", "region"), extent * factor, {"units": UNITS})
        for name, factor in (
            ("extent", 1.0),
            ("area", 0.8),
            ("ocean_area", 10.0),
            ("missing_area", 0.1),
            ("missing_area_ice_possible", 0.05),
        )
    }
    return xr.Dataset(
        data,
        coords={
            "time": days.astype("datetime64[ns]") + np.timedelta64(12, "h"),
            "region": [TOTAL, "a", "b"],
            "dataset_id": ("time", np.full(days.size, CDR)),
        },
    )


@pytest.fixture(scope="module")
def products() -> dict[str, xr.Dataset]:
    config = AnalysisConfig(
        series=("cdr",),
        regions=Path("regions.geojson"),
        output_directory=Path("out"),
        extent_threshold=0.15,
        area_minimum_concentration=0.0,
        minimum_month_coverage=0.25,
        baseline=(1991, 2020),
        annual_minimum_windows=(1, 5),
    )
    return build_products(_synthetic_daily(), config)


def test_monthly_table_holds_means_and_anomalies(products: dict[str, xr.Dataset]) -> None:
    monthly = products["monthly_indicators"]

    assert {"extent", "area", "n_days", "extent_anomaly", "area_percent_anomaly"} <= set(
        monthly.data_vars
    )
    # A repeating year: every anomaly is zero, in every region.
    assert float(abs(monthly["extent_anomaly"]).max()) == pytest.approx(0.0, abs=1e-12)
    assert monthly["extent"].sel(region="b").values == pytest.approx(1.0)


def test_climatology_table_per_month_and_region(products: dict[str, xr.Dataset]) -> None:
    climatology = products["monthly_climatology"]

    assert dict(climatology["extent_mean"].sizes) == {"region": 3, "month": 12}
    assert climatology["extent_n_years"].values.min() == 30
    assert climatology.attrs["baseline"] == "1991-2020"


def test_annual_minima_for_each_indicator_and_window(products: dict[str, xr.Dataset]) -> None:
    minima = products["annual_minima"]

    assert minima["indicator"].values.tolist() == ["extent", "area"]
    assert minima["window_days"].values.tolist() == [1, 5]
    assert minima["year"].values.tolist() == list(range(1990, 2022))
    daily_min = minima["minimum"].sel(indicator="extent", window_days=1)
    assert daily_min.values == pytest.approx(2.0)
    assert (
        minima["date"].sel(indicator="extent", window_days=1).dt.month.values.tolist() == [7] * 32
    )
    assert bool(
        (minima["minimum"].sel(window_days=5) >= minima["minimum"].sel(window_days=1) - 1e-12).all()
    )
    assert bool(minima["covers_whole_year"].all())


def test_partial_year_is_marked(products: dict[str, xr.Dataset]) -> None:
    daily = _synthetic_daily().sel(time=slice(None, "2021-09-29"))
    config = AnalysisConfig(
        series=("cdr",),
        regions=Path("r"),
        output_directory=Path("o"),
        extent_threshold=0.15,
        area_minimum_concentration=0.0,
        minimum_month_coverage=0.25,
        baseline=(1991, 2020),
        annual_minimum_windows=(1,),
    )

    minima = build_products(daily, config)["annual_minima"]

    assert minima["covers_whole_year"].sel(year=2021).item() is False
    assert minima["covers_whole_year"].sel(year=2020).item() is True


# --- Writing and the command line ---------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_written_tables(tmp_path: Path, products: dict[str, xr.Dataset]) -> None:
    daily = _synthetic_daily()

    written = write_products(daily, products, tmp_path, {"credits": list(CREDITS)})

    assert sorted(path.name for path in written) == [
        "annual_minima.csv",
        "daily_indicators.csv",
        "daily_indicators.nc",
        "monthly_climatology.csv",
        "monthly_indicators.csv",
        "provenance.json",
    ]
    daily_rows = _read_csv(tmp_path / "daily_indicators.csv")
    assert list(daily_rows[0])[:5] == ["time", "region", "dataset_id", "extent", "area"]
    assert daily_rows[0]["time"] == "1990-01-01"
    assert len(daily_rows) == daily.sizes["time"] * 3

    monthly_rows = _read_csv(tmp_path / "monthly_indicators.csv")
    assert list(monthly_rows[0])[:2] == ["time", "region"]
    assert monthly_rows[0]["time"] == "1990-01-01"

    minima_rows = _read_csv(tmp_path / "annual_minima.csv")
    assert list(minima_rows[0])[:3] == ["indicator", "window_days", "year"]
    assert minima_rows[0]["date"].startswith("1990-")

    reread = xr.open_dataset(tmp_path / "daily_indicators.nc")
    assert reread["region"].values.tolist() == [TOTAL, "a", "b"]
    reread.close()


def test_run_rebuilds_everything_from_configuration(setup: dict[str, Path]) -> None:
    daily_path = setup["root"] / "daily.nc"
    _synthetic_daily().to_netcdf(daily_path, engine="h5netcdf")

    written = run(setup["analysis"], setup["ingest"], daily_path=daily_path)

    out = setup["root"] / "out"
    assert all(path.parent == out for path in written)
    record = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert [source["dataset_id"] for source in record["sources"]] == [CDR, ICDR]
    assert record["sources"][0]["downloaded_from"] == "2026-11-30T12:00:00+00:00"
    assert record["parameters"]["baseline"] == [1991, 2020]
    assert record["credits"] == list(CREDITS)
    assert set(record["configuration_sha256"]) == {
        setup["analysis"].as_posix(),
        setup["ingest"].as_posix(),
        (setup["root"] / "regions.geojson").as_posix(),
    }
    assert record["daily_indicators_reused_from"] == daily_path.as_posix()


def test_command_line_reports_errors(
    setup: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    for path in (setup["root"] / "raw").rglob("*.json"):
        path.unlink()  # nothing counts as downloaded any more

    with pytest.raises(SystemExit) as stopped:
        main(["--analysis", str(setup["analysis"]), "--config", str(setup["ingest"])])

    assert stopped.value.code == 1
    assert "not downloaded" in capsys.readouterr().err


def test_month_chunks_of_the_tiny_cache() -> None:
    # Guards the fixture: each series is one month.
    assert (
        len(month_chunks(np.datetime64("2020-12-30").item(), np.datetime64("2020-12-31").item()))
        == 1
    )


def test_progress_bars_show_the_months_of_each_series(
    setup: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    config = load_analysis_config(setup["analysis"])

    quiet = compute_daily(config, setup["ingest"])
    assert capsys.readouterr().err == ""

    shown = compute_daily(config, setup["ingest"], progress=True)
    err = capsys.readouterr().err
    assert "cdr" in err
    assert "icdr" in err
    assert "1/1" in err
    assert shown.identical(quiet)
