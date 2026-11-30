"""Sea ice regions: longitude/latitude polygons read from ``configs/regions.geojson``.

The regions follow Parkinson and Cavalieri (2008): Arctic Ocean, Kara and Barents Seas,
Greenland Sea, Baffin Bay and Labrador Sea, Gulf of St. Lawrence, Hudson Bay, Canadian
Archipelago, Bering Sea, Seas of Okhotsk and Japan, plus a Baltic Sea region. Their
polygons are drawn by hand and approximate: the regional series of other producers use
their own masks, so regional comparisons with them are approximate too.

Each grid cell is given the first region, by ``priority``, whose polygon contains the
cell centre; borders can therefore run over land, and regions never overlap. Cells in no
region are labelled ``other`` (e.g. open Atlantic and Pacific, Bohai Sea). Regions sum
to the whole domain: a regional indicator summed over all labels equals the total.

Point-in-polygon uses the even-odd rule on longitude/latitude taken as plane
coordinates, which is exact for the polygons as drawn. Longitudes are normalised to
[-180, 180); a polygon crossing the antimeridian is given as a MultiPolygon split at it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

DEFAULT_REGIONS_PATH = Path("configs") / "regions.geojson"
OTHER = "other"

_BELOW_POLE = 90.0 - 1e-9


class RegionError(ValueError):
    """The region definitions are invalid."""


@dataclass(frozen=True)
class Region:
    name: str
    title: str
    priority: int
    rings: tuple[np.ndarray, ...]  # exterior rings, each (n, 2): longitude, latitude


def _ring(coordinates: Any, name: str) -> np.ndarray:
    ring = np.asarray(coordinates, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 4:
        raise RegionError(f"{name}: a ring needs at least 4 [longitude, latitude] points")
    if not np.array_equal(ring[0], ring[-1]):
        raise RegionError(f"{name}: a ring must end at its first point")
    if np.any(np.abs(ring[:, 0]) > 180) or np.any(np.abs(ring[:, 1]) > 90):
        raise RegionError(f"{name}: coordinates outside [-180, 180] x [-90, 90]")
    return ring


def _rings(geometry: dict[str, Any], name: str) -> tuple[np.ndarray, ...]:
    kind = geometry.get("type")
    if kind == "Polygon":
        polygons = [geometry["coordinates"]]
    elif kind == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        raise RegionError(f"{name}: geometry must be a Polygon or MultiPolygon, got {kind}")
    rings = []
    for polygon in polygons:
        if len(polygon) != 1:
            raise RegionError(f"{name}: polygons with holes are not supported")
        rings.append(_ring(polygon[0], name))
    return tuple(rings)


def load_regions(path: Path = DEFAULT_REGIONS_PATH) -> tuple[Region, ...]:
    """Regions of a GeoJSON FeatureCollection, in priority order."""
    collection = json.loads(Path(path).read_text(encoding="utf-8"))
    if collection.get("type") != "FeatureCollection" or not collection.get("features"):
        raise RegionError(f"{path}: expected a non-empty GeoJSON FeatureCollection")
    regions = []
    for feature in collection["features"]:
        properties = feature.get("properties", {})
        name = properties.get("name")
        priority = properties.get("priority")
        if not isinstance(name, str) or not name or name == OTHER:
            raise RegionError(f"{path}: every region needs a name other than {OTHER!r}")
        if not isinstance(priority, int):
            raise RegionError(f"{name}: 'priority' must be an integer")
        regions.append(
            Region(name, properties.get("title", name), priority, _rings(feature["geometry"], name))
        )
    for attribute, plural in (("name", "names"), ("priority", "priorities")):
        values = [getattr(region, attribute) for region in regions]
        if len(set(values)) != len(values):
            raise RegionError(f"{path}: region {plural} must be unique")
    return tuple(sorted(regions, key=lambda region: region.priority))


def _inside(longitude: np.ndarray, latitude: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd rule: True where the point lies inside ``ring``."""
    inside = np.zeros(longitude.shape, dtype=bool)
    for (x1, y1), (x2, y2) in pairwise(ring):
        if y1 == y2:
            continue  # a horizontal edge is never crossed by a horizontal ray
        crosses = (y1 > latitude) != (y2 > latitude)
        x_at = x1 + (latitude - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (longitude < x_at)
    return inside


def region_names(regions: tuple[Region, ...]) -> list[str]:
    """Labels in priority order, followed by ``other``."""
    return [region.name for region in regions] + [OTHER]


def region_map(
    latitude: xr.DataArray, longitude: xr.DataArray, regions: tuple[Region, ...]
) -> xr.DataArray:
    """Region label of every grid cell, from its centre coordinates.

    ``latitude`` and ``longitude`` may be 1-D coordinates of a latitude-longitude grid
    or 2-D coordinates of a projected grid; the map has the grid's dimensions.
    """
    lat, lon = xr.broadcast(latitude, longitude)
    # A cell centred on the pole (the interim record has a 90 N row) lies on the top
    # edge of any polygon reaching the pole, where the even-odd rule counts it outside.
    lat_values = np.minimum(np.asarray(lat.values, dtype=np.float64), _BELOW_POLE)
    lon_values = (np.asarray(lon.values, dtype=np.float64) + 180.0) % 360.0 - 180.0

    names = region_names(regions)
    labels = np.full(lat_values.shape, OTHER, dtype=f"<U{max(map(len, names))}")
    unassigned = np.ones(lat_values.shape, dtype=bool)
    for region in regions:
        inside = np.zeros(lat_values.shape, dtype=bool)
        for ring in region.rings:
            inside |= _inside(lon_values, lat_values, ring)
        chosen = inside & unassigned
        labels[chosen] = region.name
        unassigned &= ~chosen

    return xr.DataArray(
        labels,
        coords=lat.coords,
        dims=lat.dims,
        name="region",
        attrs={"long_name": "sea ice region", "regions": names},
    )
