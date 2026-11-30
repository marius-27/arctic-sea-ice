"""Tests for the concentration trend maps and the figure configuration.

Small synthetic grids with known per-cell slopes; the drawn figure is checked for its
title, units, legend and provenance (acceptance: figures with units, legends and
provenance). Tests marked ``data`` read the map cache built from the downloads.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
import yaml

from arctic_sea_ice.figures import (
    DEFAULT_FIGURES_PATH,
    FigureError,
    load_figures_config,
    provenance_lines,
)
from arctic_sea_ice.maps import (
    LAND_COLOR,
    NO_DATA_COLOR,
    MapError,
    concentration_stack,
    concentration_trend,
    monthly_mean_concentration,
    plot_trend_map,
    polar_xy,
    to_grid,
)
from arctic_sea_ice.pipeline import CREDITS
from arctic_sea_ice.qc import StatusFlag

ROOT = Path(__file__).resolve().parents[1]
LAT = np.array([70.0, 70.2, 70.4])
LON = np.array([0.0, 0.2, 0.4, 0.6])


def _month(conc: float | np.ndarray, *, land_column: int | None = 0, days: int = 3) -> xr.Dataset:
    """A month of ``days`` days on a 3 x 4 grid; one column of land."""
    shape = (days, LAT.size, LON.size)
    values = np.broadcast_to(np.asarray(conc, dtype=float), shape).copy()
    flags = np.zeros(shape, dtype=np.float32)
    if land_column is not None:
        values[:, :, land_column] = np.nan
        flags[:, :, land_column] = StatusFlag.LAND
    dims = ("time", "latitude", "longitude")
    time = np.arange(days).astype("timedelta64[D]") + np.datetime64("2012-09-01T12:00", "ns")
    return xr.Dataset(
        {
            "ice_conc": (dims, values, {"units": "%"}),
            "status_flag": (dims, flags),
        },
        coords={"time": time, "latitude": LAT, "longitude": LON},
    )


# --- Monthly means --------------------------------------------------------------------


def test_monthly_mean_and_ocean_mask() -> None:
    ds = _month(60.0)
    ds["ice_conc"][0, :, 1:] = 30.0  # one day lower

    mean, ocean = monthly_mean_concentration(ds)

    assert float(mean.isel(latitude=0, longitude=1)) == pytest.approx(0.5)
    assert ocean.values[:, 0].tolist() == [False] * 3
    assert bool(ocean.values[:, 1:].all())
    assert np.isnan(mean.values[:, 0]).all()


def test_days_of_fill_values_do_not_turn_land_into_ocean() -> None:
    # As in September 2024: a day with no value and no flag at all.
    ds = _month(60.0)
    ds["ice_conc"][1] = np.nan
    ds["status_flag"][1] = np.nan

    mean, ocean = monthly_mean_concentration(ds)

    assert ocean.values[:, 0].tolist() == [False] * 3
    assert float(mean.isel(latitude=0, longitude=1)) == pytest.approx(0.6)


def test_a_month_without_any_observed_day_is_an_error() -> None:
    ds = _month(60.0)
    ds["ice_conc"][:] = np.nan
    ds["status_flag"][:] = np.nan

    with pytest.raises(MapError, match="no observed day"):
        monthly_mean_concentration(ds)


# --- Regridding ---------------------------------------------------------------------


def test_nearest_neighbour_regridding() -> None:
    coarse = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        coords={"latitude": [70.0, 70.5], "longitude": [0.0, 0.3, 0.6]},
        dims=("latitude", "longitude"),
    )

    fine = to_grid(coarse, xr.DataArray(LAT, dims="latitude"), xr.DataArray(LON, dims="longitude"))

    assert fine["latitude"].values.tolist() == LAT.tolist()
    # Row 70.2 is nearest to 70.0, row 70.4 to 70.5; column 0.2 to 0.3, 0.4 to 0.3.
    assert fine.values.tolist() == [[0, 1, 1, 2], [0, 1, 1, 2], [3, 4, 4, 5]]


def test_regridding_leaves_latitudes_beyond_the_source_empty() -> None:
    source = xr.DataArray(
        np.ones((2, 2)),
        coords={"latitude": [40.0, 40.25], "longitude": [0.0, 0.3]},
        dims=("latitude", "longitude"),
    )
    target_latitude = xr.DataArray([39.6, 40.0, 40.2], dims="latitude")

    moved = to_grid(source, target_latitude, xr.DataArray([0.0, 0.2], dims="longitude"))

    assert np.isnan(moved.values[0]).all()
    assert (moved.values[1:] == 1).all()


def test_stack_moves_other_grids_onto_the_first() -> None:
    files = {
        2019: _month(80.0),
        2020: _month(70.0),
        2021: _month(60.0)
        .interp(longitude=[0.0, 0.3, 0.6], method="nearest")
        .assign_coords(longitude=[0.0, 0.3, 0.6]),
    }

    stack, ocean = concentration_stack(
        {year: Path(str(year)) for year in files}, lambda path: files[int(str(path))]
    )

    assert stack["year"].values.tolist() == [2019, 2020, 2021]
    assert stack.sizes == {"year": 3, "latitude": 3, "longitude": 4}
    assert float(stack.sel(year=2021).isel(latitude=0, longitude=1)) == pytest.approx(0.6)
    assert ocean.values[:, 0].tolist() == [False] * 3


def test_no_files_is_an_error() -> None:
    with pytest.raises(MapError, match="No files"):
        concentration_stack({}, lambda path: _month(1.0))


# --- Per-cell trends ----------------------------------------------------------------


def _stack(values: np.ndarray, years: np.ndarray) -> xr.DataArray:
    return xr.DataArray(
        values,
        coords={"year": years, "latitude": LAT[:1], "longitude": LON[:3]},
        dims=("year", "latitude", "longitude"),
    )


def test_trend_in_percentage_points_per_decade() -> None:
    years = np.arange(1979, 2025)
    falling = 0.9 - 0.01 * (years - 1979)  # -1 point a year: -10 points per decade
    steady = np.full(years.size, 0.95)
    rising = 0.2 + 0.002 * (years - 1979)
    values = np.stack([falling, steady, rising], axis=1)[:, None, :]

    trend = concentration_trend(_stack(values, years), 1979, 2024)

    assert trend["trend"].values[0].tolist() == pytest.approx([-10.0, 0.0, 2.0])
    assert trend["trend"].attrs["units"] == "percentage points per decade"
    assert (trend.attrs["first_year"], trend.attrs["last_year"]) == (1979, 2024)
    assert trend["n_years"].values[0].tolist() == [46, 46, 46]


def test_trend_leaves_out_missing_years_and_cells_with_too_few() -> None:
    years = np.arange(2000, 2010)
    line = 0.5 - 0.01 * (years - 2000)
    sparse = line.copy()
    sparse[:4] = np.nan  # 6 of 10 years: below 80 %
    gappy = line.copy()
    gappy[[2, 7]] = np.nan  # 8 of 10 years: enough
    values = np.stack([line, sparse, gappy], axis=1)[:, None, :]

    trend = concentration_trend(_stack(values, years), 2000, 2009)

    result = trend["trend"].values[0]
    assert result[0] == pytest.approx(-10.0)
    assert np.isnan(result[1])
    assert result[2] == pytest.approx(-10.0)


def test_trend_uses_only_the_period() -> None:
    years = np.arange(1979, 2026)
    values = (0.9 - 0.01 * (years - 1979))[:, None, None] * np.ones((1, 1, 3))
    values[-1] = 0.0  # 2025 is outside the period

    trend = concentration_trend(_stack(values, years), 1979, 2024)

    assert trend["trend"].values[0].tolist() == pytest.approx([-10.0] * 3)


@pytest.mark.parametrize(("fraction", "message"), [(0.0, "fraction"), (1.5, "fraction")])
def test_invalid_trend_settings(fraction: float, message: str) -> None:
    years = np.arange(2000, 2010)
    with pytest.raises(MapError, match=message):
        concentration_trend(
            _stack(np.ones((10, 1, 3)), years), 2000, 2009, minimum_fraction=fraction
        )


def test_too_short_a_period_is_an_error() -> None:
    years = np.arange(2000, 2010)
    with pytest.raises(MapError, match="At least 3 years"):
        concentration_trend(_stack(np.ones((10, 1, 3)), years), 2000, 2001)


# --- Drawing ------------------------------------------------------------------------


def test_polar_view_has_45_west_pointing_down() -> None:
    x, y = polar_xy(np.array([90.0, 80.0, 80.0, 80.0]), np.array([0.0, -45.0, 45.0, 135.0]))

    assert x.tolist() == pytest.approx([0.0, 0.0, 10.0, 0.0], abs=1e-12)
    assert y.tolist() == pytest.approx([0.0, -10.0, 0.0, 10.0], abs=1e-12)


def _texts(figure: plt.Figure) -> str:
    texts = [text.get_text() for text in figure.findobj(plt.Text)]
    return " | ".join(texts)


def test_trend_map_carries_units_legend_and_provenance() -> None:
    years = np.arange(2000, 2010)
    values = np.stack([0.9 - 0.01 * (years - 2000)] * 4, axis=1)
    stack = xr.DataArray(
        np.repeat(values[:, None, :], 3, axis=1),
        coords={"year": years, "latitude": LAT, "longitude": LON},
        dims=("year", "latitude", "longitude"),
    )
    stack[:, 0, 2] = np.nan  # a coastal gap
    ocean = xr.DataArray(
        np.array([[False, True, True, True]] * 3),
        coords={"latitude": LAT, "longitude": LON},
        dims=("latitude", "longitude"),
    )
    trend = concentration_trend(stack, 2000, 2009)

    figure = plot_trend_map(
        trend, ocean, title="Test title", provenance=["Data: test", *CREDITS], minimum_latitude=60
    )

    text = _texts(figure)
    assert "Test title" in text
    assert "Percentage points of concentration per decade" in text
    assert "Land" in text and "No data (coastal gaps)" in text
    assert "2000-2009" in text
    assert "Copyright EUMETSAT" in text
    assert "doi.org/10.48670/moi-00136" in text
    plt.close(figure)


def test_land_and_gaps_are_distinct_from_a_zero_trend() -> None:
    from matplotlib.colors import to_rgb

    from arctic_sea_ice.maps import TREND_COLORS

    zero = to_rgb(TREND_COLORS[len(TREND_COLORS) // 2])
    distances = [
        np.linalg.norm(np.subtract(to_rgb(color), zero)) for color in (LAND_COLOR, NO_DATA_COLOR)
    ]
    assert min(distances) > 0.3
    assert np.linalg.norm(np.subtract(to_rgb(LAND_COLOR), to_rgb(NO_DATA_COLOR))) > 0.3


# --- Configuration ------------------------------------------------------------------


def test_repository_figures_config() -> None:
    config = load_figures_config(ROOT / DEFAULT_FIGURES_PATH)

    assert config.months == (3, 9)
    assert config.trend_period == (1979, 2024)
    assert config.minimum_year_fraction == 0.8
    assert config.output_directory == Path("data/processed/figures")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "blue"}, "unknown fields"),
        ({"months": [13]}, "months must be 1-12"),
        ({"trend_period": [2024, 1979]}, "trend_period"),
    ],
)
def test_invalid_figures_config(tmp_path: Path, change: dict, message: str) -> None:
    raw = yaml.safe_load((ROOT / DEFAULT_FIGURES_PATH).read_text(encoding="utf-8"))
    raw.update(change)
    path = tmp_path / "figures.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(FigureError, match=message):
        load_figures_config(path)


def test_provenance_names_the_datasets_and_credits() -> None:
    lines = provenance_lines(ROOT / "configs" / "ingest.yaml", ["a note"])

    assert lines[0].startswith(
        "Data: OSISAF-GLO-SEAICE_CONC_TIMESERIES-NH-LA-OBS v202003 (1979-2020)"
    )
    assert "a note" in lines
    assert lines[-2:] == list(CREDITS)


# --- Downloaded data --------------------------------------------------------------


@pytest.mark.data
def test_real_september_map_shows_the_known_losses() -> None:
    cache = ROOT / "data" / "processed" / "figures" / "concentration_09.nc"
    if not cache.is_file():
        pytest.skip("Map cache not built; run: uv run python -m arctic_sea_ice.figures")
    with xr.open_dataset(cache) as stored:
        stack, ocean = stored["sic"].load(), stored["ocean"].load()

    trend = concentration_trend(stack, 1979, 2024)["trend"]

    # Beaufort/Chukchi and the Laptev Sea lose more than 5 points per decade; land is
    # never ocean (the empty days of September 2024 must not change that).
    for latitude, longitude in ((75.0, -155.0), (77.0, 125.0)):
        assert float(trend.sel(latitude=latitude, longitude=longitude, method="nearest")) < -5
    assert not bool(ocean.sel(latitude=75.0, longitude=-40.0, method="nearest"))  # Greenland
