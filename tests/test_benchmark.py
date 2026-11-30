"""Tests for the published reference values and the NSIDC Sea Ice Index import.

No network: downloads use a fake fetch serving files in the NSIDC formats. Tests marked
``data`` read the copies downloaded into ``data/external/nsidc`` and are skipped when
they are absent (as in CI).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from arctic_sea_ice.benchmark import (
    DEFAULT_BENCHMARKS_PATH,
    USER_AGENT,
    BenchmarkError,
    SeaIceIndex,
    access_record,
    download,
    load_benchmarks,
    main,
    read_daily,
    read_monthly,
    sidecar_path,
)
from arctic_sea_ice.metrics import annual_minima

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / DEFAULT_BENCHMARKS_PATH


# --- Configuration ------------------------------------------------------------------


def test_repository_benchmarks() -> None:
    benchmarks = load_benchmarks(CONFIG)

    assert [value.id for value in benchmarks.published] == [
        "nsidc_minimum_2026",
        "nsidc_september_2026",
        "nsidc_september_trend_1979_2026",
        "nsidc_record_minimum_2012",
        "c3s_extent_definition",
    ]
    record = benchmarks.get("nsidc_record_minimum_2012")
    assert (record.statistic, record.window_days, record.year, record.value) == (
        "annual_minimum",
        5,
        2012,
        3.39,
    )
    assert record.date == date(2012, 9, 17)
    assert record.verified == date(2026, 11, 9)
    trend = benchmarks.get("nsidc_september_trend_1979_2026")
    assert (trend.start, trend.end, trend.reference_period) == (1979, 2026, (1981, 2010))
    assert benchmarks.get("c3s_extent_definition").extent_threshold == 0.15


def test_sea_ice_index_settings() -> None:
    index = load_benchmarks(CONFIG).sea_ice_index

    assert index.doi == "10.7265/a98x-0f50"
    assert index.citation.startswith("Fetterer, F.")
    assert "\n" not in index.citation
    files = index.monthly_files()
    assert sorted(files) == list(range(1, 13))
    assert files[9].endswith("/N_09_extent_v4.0.csv")
    assert index.data_directory == Path("data/external/nsidc")
    assert (index.extent_threshold, index.area_minimum_concentration) == (0.15, 0.15)
    assert index.minimum_window_days == 5


def test_series_comparison_is_fixed_in_advance() -> None:
    comparison = load_benchmarks(CONFIG).comparison

    assert comparison.months == (3, 9)
    assert comparison.trend_period == (1979, 2024)


def test_unknown_value_id() -> None:
    with pytest.raises(BenchmarkError, match="No published value"):
        load_benchmarks(CONFIG).get("nsidc_minimum_1066")


def _write_config(tmp_path: Path, change) -> Path:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    change(raw)
    path = tmp_path / "benchmarks.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw["published"][0].update(statistic="median"), "statistic must be"),
        (lambda raw: raw["published"][0].pop("window_days"), r"missing fields \['window_days'\]"),
        (lambda raw: raw["published"][1].update(colour="blue"), r"unknown fields \['colour'\]"),
        (lambda raw: raw["published"][1].update(id="nsidc_minimum_2026"), "ids must be unique"),
        (lambda raw: raw["published"][0].update(date="12.09.2026"), "expected a date"),
        (lambda raw: raw["sea_ice_index"].pop("doi"), r"missing \['doi'\]"),
        (lambda raw: raw.pop("published"), "expected 'sea_ice_index', 'comparison'"),
        (lambda raw: raw["comparison"].update(months=[13]), "months must be 1-12"),
        (lambda raw: raw["comparison"].update(trend_period=[2024, 1979]), "trend_period"),
    ],
)
def test_invalid_configurations_are_rejected(tmp_path: Path, change, message: str) -> None:
    with pytest.raises(BenchmarkError, match=message):
        load_benchmarks(_write_config(tmp_path, change))


# --- Download and reading, offline ---------------------------------------------------

MONTHLY = """year, mo,source_dataset, region, extent,   area
1987, {m:2d},    NSIDC-0051,      N,   {e1},   {a1}
1988, {m:2d},         -9999,      N,  -9999,  -9999
"""
DAILY = """Year, Month, Day,     Extent,    Missing, Source Data
YYYY,    MM,  DD, 10^6 sq km, 10^6 sq km, Source data product web sites: http://nsidc.org
2012,    09,  13,      3.500,      0.000, ['/a.bin']
2012,    09,  14,      3.450,      0.000, ['/b.bin']
2012,    09,  15,      3.378,      0.000, ['/c.bin']
2012,    09,  16,      3.340,      0.000,"['/c.bin', '/d.bin']"
2012,    09,  17,      3.408,      0.000, ['/e.bin']
"""


class FakeNSIDC:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if url.endswith("daily_v4.0.csv"):
            return DAILY.encode()
        month = int(url.rsplit("N_", 1)[1][:2])
        return MONTHLY.format(m=month, e1=f"{10 + month / 10:.2f}", a1="8.00").encode()


@pytest.fixture
def index(tmp_path: Path) -> SeaIceIndex:
    base = load_benchmarks(CONFIG).sea_ice_index
    return replace(base, data_directory=tmp_path / "nsidc")


@pytest.fixture
def downloaded(index: SeaIceIndex) -> FakeNSIDC:
    fetch = FakeNSIDC()
    download(index, fetch=fetch, clock=lambda: "2026-11-30T12:00:00+00:00")
    return fetch


def test_download_writes_every_file_with_its_record(
    index: SeaIceIndex, downloaded: FakeNSIDC
) -> None:
    assert len(downloaded.urls) == 13
    path = index.data_directory / "N_09_extent_v4.0.csv"
    record = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    assert record["url"] == index.monthly_files()[9]
    assert record["accessed_at"] == "2026-11-30T12:00:00+00:00"
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["doi"] == index.doi
    assert not list(index.data_directory.glob("*.partial"))


def test_access_record(index: SeaIceIndex, downloaded: FakeNSIDC) -> None:
    record = access_record(index)

    assert record["files"] == 13
    assert record["accessed_from"] == record["accessed_to"] == "2026-11-30T12:00:00+00:00"
    assert record["citation"] == index.citation


def test_monthly_series_reads_missing_values_as_missing(
    index: SeaIceIndex, downloaded: FakeNSIDC
) -> None:
    monthly = read_monthly(index)

    assert monthly.sizes["time"] == 24
    assert str(monthly["time"].values[0])[:7] == "1987-01"
    assert float(monthly["extent"].sel(time="1987-09-01")) == pytest.approx(10.9)
    assert bool(monthly["extent"].sel(time=monthly["time"].dt.year == 1988).isnull().all())
    assert str(monthly["source_dataset"].sel(time="1987-03-01").values) == "NSIDC-0051"
    assert str(monthly["source_dataset"].sel(time="1988-03-01").values) == ""
    assert monthly["extent"].attrs["units"] == "1e6 km2"


def test_daily_series_skips_the_units_row(index: SeaIceIndex, downloaded: FakeNSIDC) -> None:
    daily = read_daily(index)

    assert daily.sizes["time"] == 5
    assert daily["extent"].values.tolist() == [3.5, 3.45, 3.378, 3.34, 3.408]
    # A 5-day trailing mean ending on 09-17, as NSIDC reports its minima.
    minimum = annual_minima(daily["extent"], window_days=5)
    assert float(minimum["minimum"][0]) == pytest.approx(np.mean([3.5, 3.45, 3.378, 3.34, 3.408]))


def test_reading_before_downloading_is_an_error(index: SeaIceIndex) -> None:
    with pytest.raises(BenchmarkError, match="not downloaded"):
        read_monthly(index)


def test_a_modified_copy_is_rejected(index: SeaIceIndex, downloaded: FakeNSIDC) -> None:
    path = index.data_directory / "N_seaice_extent_daily_v4.0.csv"
    path.write_text(DAILY.replace("3.408", "9.999"), encoding="utf-8")

    with pytest.raises(BenchmarkError, match="checksum"):
        read_daily(index)


def test_unexpected_columns_are_rejected(index: SeaIceIndex) -> None:
    def fetch(url: str) -> bytes:
        return b"year,month,extent\n2012,9,3.6\n"

    download(index, fetch=fetch)

    with pytest.raises(BenchmarkError, match="Unexpected columns"):
        read_monthly(index)
    with pytest.raises(BenchmarkError, match="Unexpected columns"):
        read_daily(index)


def test_a_row_of_another_month_is_rejected(index: SeaIceIndex) -> None:
    def fetch(url: str) -> bytes:
        return MONTHLY.format(m=3, e1="15.00", a1="12.00").encode()

    download(index, fetch=fetch)

    with pytest.raises(BenchmarkError, match="found in the file of month"):
        read_monthly(index)


def test_command_line_without_a_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(
        tmp_path,
        lambda raw: raw["sea_ice_index"].update(data_directory=str(tmp_path / "empty")),
    )

    with pytest.raises(SystemExit) as stopped:
        main(["--benchmarks", str(config)])

    assert stopped.value.code == 1
    assert "not downloaded" in capsys.readouterr().err


def test_downloads_identify_this_client_without_personal_data() -> None:
    assert USER_AGENT == "arctic-sea-ice-research-client"


# --- Downloaded NSIDC files -------------------------------------------------------


@pytest.fixture
def nsidc() -> SeaIceIndex:
    index = load_benchmarks(CONFIG).sea_ice_index
    index = replace(index, data_directory=ROOT / index.data_directory)
    if not (index.data_directory / "N_seaice_extent_daily_v4.0.csv").is_file():
        pytest.skip("NSIDC Sea Ice Index not downloaded")
    return index


@pytest.mark.data
@pytest.mark.parametrize("identifier", ["nsidc_record_minimum_2012", "nsidc_minimum_2026"])
def test_published_minima_are_reproduced_from_the_nsidc_daily_series(
    nsidc: SeaIceIndex, identifier: str
) -> None:
    published = load_benchmarks(CONFIG).get(identifier)
    assert published.window_days is not None

    minima = annual_minima(read_daily(nsidc)["extent"], window_days=published.window_days)

    assert float(minima["minimum"].sel(year=published.year)) == pytest.approx(
        published.value, abs=0.005
    )
    assert str(minima["date"].sel(year=published.year).values)[:10] == str(published.date)


@pytest.mark.data
def test_published_september_mean_is_in_the_nsidc_monthly_series(nsidc: SeaIceIndex) -> None:
    published = load_benchmarks(CONFIG).get("nsidc_september_2026")

    monthly = read_monthly(nsidc)

    assert float(monthly["extent"].sel(time="2026-09-01")) == published.value
    # NSIDC changed its source product in 2025 (SSMIS NSIDC-0051 to AMSR2 NSIDC-0803).
    assert str(monthly["source_dataset"].sel(time="2024-09-01").values) == "NSIDC-0051"
    assert str(monthly["source_dataset"].sel(time="2026-09-01").values) == "NSIDC-0803"


@pytest.mark.data
def test_nsidc_monthly_gap_of_the_late_1980s(nsidc: SeaIceIndex) -> None:
    missing = read_monthly(nsidc)["extent"].isnull()

    assert [str(t)[:7] for t in missing["time"].values[missing.values]] == ["1987-12", "1988-01"]
