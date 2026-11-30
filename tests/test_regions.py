"""Tests for the sea ice regions: the GeoJSON definitions and the cell labelling.

Known places are checked against the region they belong to (Parkinson and Cavalieri,
2008). Borders were also inspected on maps of the real ocean mask (2021-03, 2021-09).
"""

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from arctic_sea_ice.regions import (
    DEFAULT_REGIONS_PATH,
    OTHER,
    RegionError,
    load_regions,
    region_map,
    region_names,
)

CONFIG = Path(__file__).resolve().parents[1] / DEFAULT_REGIONS_PATH

EXPECTED_ORDER = [
    "hudson_bay",
    "canadian_archipelago",
    "gulf_of_st_lawrence",
    "baffin_labrador",
    "greenland_sea",
    "kara_barents",
    "baltic_sea",
    "bering_sea",
    "okhotsk_japan",
    "arctic_ocean",
]


@pytest.fixture(scope="module")
def regions():
    return load_regions(CONFIG)


def _label(regions, longitude: float, latitude: float) -> str:
    labels = region_map(
        xr.DataArray([latitude], dims="latitude"),
        xr.DataArray([longitude], dims="longitude"),
        regions,
    )
    return str(labels.values[0, 0])


def test_regions_in_priority_order(regions) -> None:
    assert [region.name for region in regions] == EXPECTED_ORDER
    assert region_names(regions) == [*EXPECTED_ORDER, OTHER]


@pytest.mark.parametrize(
    ("place", "longitude", "latitude", "region"),
    [
        ("Hudson Bay", -85.0, 60.0, "hudson_bay"),
        ("James Bay", -80.5, 53.0, "hudson_bay"),
        ("Foxe Basin", -78.0, 67.0, "hudson_bay"),
        ("Hudson Strait", -70.0, 62.0, "hudson_bay"),
        ("Ungava Bay", -68.0, 59.0, "hudson_bay"),
        ("Lancaster Sound", -85.0, 74.2, "canadian_archipelago"),
        ("M'Clure Strait", -118.0, 74.5, "canadian_archipelago"),
        ("Gulf of Boothia", -90.0, 70.5, "canadian_archipelago"),
        ("Queen Maud Gulf", -100.0, 68.3, "canadian_archipelago"),
        ("Gulf of St. Lawrence", -62.0, 48.0, "gulf_of_st_lawrence"),
        ("St. Lawrence estuary", -68.5, 48.8, "gulf_of_st_lawrence"),
        ("Baffin Bay", -65.0, 73.0, "baffin_labrador"),
        ("Davis Strait", -58.0, 66.0, "baffin_labrador"),
        ("Labrador Sea", -55.0, 57.0, "baffin_labrador"),
        ("Kane Basin", -70.0, 79.5, "baffin_labrador"),
        ("Frobisher Bay", -67.0, 63.0, "baffin_labrador"),
        ("off Newfoundland", -50.0, 48.0, "baffin_labrador"),
        ("Denmark Strait", -27.0, 66.5, "greenland_sea"),
        ("Fram Strait", 0.0, 79.0, "greenland_sea"),
        ("Iceland Sea", -12.0, 69.0, "greenland_sea"),
        ("Norwegian Sea", 5.0, 66.0, "greenland_sea"),
        ("Barents Sea", 40.0, 74.0, "kara_barents"),
        ("White Sea", 38.0, 65.5, "kara_barents"),
        ("Pechora Sea", 55.0, 69.5, "kara_barents"),
        ("Kara Sea", 70.0, 75.0, "kara_barents"),
        ("Gulf of Ob", 73.0, 68.0, "kara_barents"),
        ("Bothnian Bay", 23.0, 65.0, "baltic_sea"),
        ("Gulf of Finland", 27.0, 60.0, "baltic_sea"),
        ("Kattegat", 11.8, 57.0, "baltic_sea"),
        ("Bering Sea, east", -175.0, 60.0, "bering_sea"),
        ("Bering Sea, west", 175.0, 60.0, "bering_sea"),
        ("Norton Sound", -164.0, 64.0, "bering_sea"),
        ("Gulf of Anadyr", -178.0, 64.5, "bering_sea"),
        ("Sea of Okhotsk", 150.0, 55.0, "okhotsk_japan"),
        ("Sea of Japan", 135.0, 42.0, "okhotsk_japan"),
        ("Tatar Strait", 141.0, 50.0, "okhotsk_japan"),
        ("Chukchi Sea", -168.0, 70.0, "arctic_ocean"),
        ("Kotzebue Sound", -163.0, 66.5, "arctic_ocean"),
        ("Beaufort Sea", -145.0, 72.0, "arctic_ocean"),
        ("Laptev Sea", 125.0, 76.0, "arctic_ocean"),
        ("East Siberian Sea", 160.0, 73.0, "arctic_ocean"),
        ("Lincoln Sea", -55.0, 83.5, "arctic_ocean"),
        ("North of Svalbard", 15.0, 82.0, "arctic_ocean"),
        ("Gulf of Alaska", -145.0, 58.0, OTHER),
        ("Pacific east of Kamchatka", 165.0, 53.0, OTHER),
        ("North Atlantic", -30.0, 50.0, OTHER),
        ("Irminger Sea", -35.0, 61.0, OTHER),
        ("North Sea", 3.0, 56.0, OTHER),
        ("Bohai Sea", 121.0, 40.5, OTHER),
        ("Sea of Azov", 36.5, 46.0, OTHER),
    ],
)
def test_known_places(regions, place: str, longitude: float, latitude: float, region: str) -> None:
    assert _label(regions, longitude, latitude) == region, place


@pytest.mark.parametrize("longitude", [-180.0, 179.9, 180.0])
def test_antimeridian_belongs_to_the_bering_sea(regions, longitude: float) -> None:
    assert _label(regions, longitude, 60.0) == "bering_sea"


@pytest.mark.parametrize("longitude", [-180.0, 0.0, 179.7])
def test_the_pole_is_in_the_arctic_ocean(regions, longitude: float) -> None:
    # The interim record has a row of cells centred on 90 N.
    assert _label(regions, longitude, 90.0) == "arctic_ocean"


def test_longitudes_from_0_to_360_are_normalised(regions) -> None:
    assert _label(regions, 360.0 - 175.0, 60.0) == "bering_sea"
    assert _label(regions, 360.0 - 85.0, 60.0) == "hudson_bay"


def test_map_on_a_latitude_longitude_grid(regions) -> None:
    latitude = xr.DataArray([60.0, 85.0], dims="latitude", name="latitude")
    longitude = xr.DataArray([-85.0, 0.0, 40.0], dims="longitude", name="longitude")

    labels = region_map(latitude, longitude, regions)

    assert labels.dims == ("latitude", "longitude")
    assert labels.values.tolist() == [
        ["hudson_bay", OTHER, OTHER],
        ["arctic_ocean"] * 3,
    ]
    assert labels.attrs["regions"] == [*EXPECTED_ORDER, OTHER]


def test_map_on_a_projected_grid_with_2d_coordinates(regions) -> None:
    dims = ("yc", "xc")
    latitude = xr.DataArray([[60.0, 74.0], [85.0, 57.0]], dims=dims)
    longitude = xr.DataArray([[-85.0, 40.0], [0.0, -55.0]], dims=dims)

    labels = region_map(latitude, longitude, regions)

    assert labels.dims == dims
    assert labels.values.tolist() == [
        ["hudson_bay", "kara_barents"],
        ["arctic_ocean", "baffin_labrador"],
    ]


def test_every_cell_gets_exactly_one_label(regions) -> None:
    latitude = xr.DataArray(np.arange(40.1, 90, 0.5), dims="latitude")
    longitude = xr.DataArray(np.arange(-180, 180, 1.0), dims="longitude")

    labels = region_map(latitude, longitude, regions)

    assert set(np.unique(labels.values)) <= set(region_names(regions))
    assert labels.shape == (latitude.size, longitude.size)


# --- Invalid definitions -----------------------------------------------------------


def _write(tmp_path: Path, features: list[dict]) -> Path:
    path = tmp_path / "regions.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def _feature(name="a", priority=1, ring=None, kind="Polygon") -> dict:
    ring = ring or [[0, 60], [10, 60], [10, 70], [0, 70], [0, 60]]
    coordinates = [ring] if kind == "Polygon" else [[ring]]
    return {
        "type": "Feature",
        "properties": {"name": name, "priority": priority},
        "geometry": {"type": kind, "coordinates": coordinates},
    }


def test_a_minimal_definition_loads(tmp_path: Path) -> None:
    regions = load_regions(_write(tmp_path, [_feature("b", 2), _feature("a", 1)]))

    assert [region.name for region in regions] == ["a", "b"]
    assert regions[0].title == "a"


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([], "FeatureCollection"),
        ([_feature("a", 1), _feature("a", 2)], "names must be unique"),
        ([_feature("a", 1), _feature("b", 1)], "priorities must be unique"),
        ([_feature(OTHER)], "name other than"),
        ([_feature(priority="1")], "priority"),
        ([_feature(ring=[[0, 60], [10, 60], [10, 70], [0, 70]])], "first point"),
        ([_feature(ring=[[0, 60], [10, 60], [0, 60]])], "at least 4"),
        ([_feature(ring=[[0, 60], [190, 60], [10, 70], [0, 60]])], "outside"),
    ],
)
def test_invalid_definitions_are_rejected(
    tmp_path: Path, features: list[dict], message: str
) -> None:
    with pytest.raises(RegionError, match=message):
        load_regions(_write(tmp_path, features))


def test_only_polygons_are_accepted(tmp_path: Path) -> None:
    feature = _feature()
    feature["geometry"] = {"type": "Point", "coordinates": [0, 60]}

    with pytest.raises(RegionError, match="Polygon or MultiPolygon"):
        load_regions(_write(tmp_path, [feature]))


def test_holes_are_not_supported(tmp_path: Path) -> None:
    feature = _feature()
    ring = feature["geometry"]["coordinates"][0]
    feature["geometry"]["coordinates"].append(ring)

    with pytest.raises(RegionError, match="holes"):
        load_regions(_write(tmp_path, [feature]))
