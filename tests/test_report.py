"""Tests for the report exports derived from the monthly indicators."""

import csv
from collections.abc import Sequence
from pathlib import Path

import pytest

from arctic_sea_ice.report import write_gap_attribution

FIELDS = ("time", "region", "extent", "ocean_area", "missing_area", "missing_area_ice_possible")


def _write(path: Path, fields: tuple[str, ...], rows: Sequence[tuple[object, ...]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    return path


def _read(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return {int(row["month"]): row for row in csv.DictReader(source)}


def _discrepancy(path: Path, offsets: dict[int, float]) -> Path:
    rows = [(month, -offset, 9.0) for month, offset in offsets.items()]
    return _write(path, ("month", "mean_difference", "gap_ice_possible"), rows)


def test_gap_cells_take_the_ice_fraction_of_their_region(tmp_path: Path) -> None:
    # Region a: 6 of 10 observed km² are ice -> its 2 gap km² hold 1.2 of ice.
    # Region b: fully covered -> its 1 gap km² holds 1.0. Together 2.2.
    monthly = _write(
        tmp_path / "monthly.csv",
        FIELDS,
        [
            ("2000-03-01", "total", 9.0, 23.0, 3.0, 3.0),
            ("2000-03-01", "a", 6.0, 12.0, 2.0, 2.0),
            ("2000-03-01", "b", 3.0, 4.0, 1.0, 1.0),
            ("2001-03-01", "total", 9.0, 23.0, 3.0, 3.0),
            ("2001-03-01", "a", 6.0, 12.0, 2.0, 2.0),
            ("2001-03-01", "b", 3.0, 4.0, 1.0, 1.0),
        ],
    )
    output = tmp_path / "attribution.csv"
    write_gap_attribution(monthly, _discrepancy(tmp_path / "d.csv", {3: 4.4}), output)

    row = _read(output)[3]
    assert float(row["gap_extent_estimate"]) == pytest.approx(2.2)
    assert float(row["explained_share"]) == pytest.approx(0.5)
    assert float(row["residual"]) == pytest.approx(2.2)
    assert float(row["missing_area_min"]) == float(row["missing_area_max"]) == 3.0


def test_estimate_averages_years_and_only_ice_possible_gaps(tmp_path: Path) -> None:
    # Only half of the gap can hold ice; the ice fraction is 0.5 in 2000 and 1.0 in 2001.
    monthly = _write(
        tmp_path / "monthly.csv",
        FIELDS,
        [
            ("2000-09-01", "total", 4.0, 10.0, 2.0, 1.0),
            ("2000-09-01", "a", 4.0, 10.0, 2.0, 1.0),
            ("2001-09-01", "total", 8.0, 10.0, 2.5, 1.0),
            ("2001-09-01", "a", 7.5, 10.0, 2.5, 1.0),
            ("2002-09-01", "a", "", 10.0, "", ""),
        ],
    )
    output = tmp_path / "attribution.csv"
    write_gap_attribution(monthly, _discrepancy(tmp_path / "d.csv", {9: 0.0}), output)

    row = _read(output)[9]
    assert float(row["gap_extent_estimate"]) == pytest.approx(0.75)
    assert row["explained_share"] == ""
    assert (row["missing_area_min"], row["missing_area_max"]) == ("2", "2.5")


def test_monthly_table_without_regional_coverage_is_rejected(tmp_path: Path) -> None:
    monthly = _write(tmp_path / "monthly.csv", FIELDS, [("2000-03-01", "a", "", 1.0, "", "")])
    with pytest.raises(ValueError, match="no regional observations"):
        write_gap_attribution(
            monthly, _discrepancy(tmp_path / "d.csv", {3: 1.0}), tmp_path / "out.csv"
        )
