"""Export the derived tables and figures used by the research report."""

import argparse
import csv
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

import xarray as xr

from arctic_sea_ice.figures import DEFAULT_FIGURES_PATH, load_figures_config
from arctic_sea_ice.pipeline import DEFAULT_ANALYSIS_PATH, load_analysis_config
from arctic_sea_ice.trends import autocorrelation_sensitivity

TABLES = (
    "monthly_indicators.csv",
    "annual_minima.csv",
    "comparison.csv",
    "nsidc_trend_comparison.csv",
    "nsidc_discrepancy_by_month.csv",
    "nsidc_discrepancy_drift.csv",
    "nsidc_discrepancy_steps.csv",
    "provenance.json",
    "comparison_provenance.json",
)


def figure_names(months: tuple[int, ...]) -> list[str]:
    return [
        f"{kind}_{month:02d}.png" for month in months for kind in ("seasonal_chart", "trend_map")
    ]


def write_trends(
    monthly_csv: Path, output: Path, months: tuple[int, ...], period: tuple[int, int]
) -> None:
    """Export regional and pan-Arctic trends in extent and area, in million km²."""
    groups: dict[tuple[int, str, str], dict[int, float]] = defaultdict(dict)
    first, last = period
    with monthly_csv.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            day = date.fromisoformat(row["time"])
            if day.month in months and first <= day.year <= last:
                for metric in ("extent", "area"):
                    groups[day.month, row["region"], metric][day.year] = float(row[metric] or "nan")
    if not groups:
        raise ValueError(f"{monthly_csv} has no observations for the report")
    rows = []
    for (month, region, metric), values in sorted(groups.items()):
        years = list(range(first, last + 1))
        series = xr.DataArray(
            [values.get(year, float("nan")) for year in years],
            dims="year",
            coords={"year": years},
            attrs={"units": "million km²"},
        )
        for trend in autocorrelation_sensitivity(series, start=first, end=last):
            low, high = trend.interval_per_decade
            rows.append(
                {
                    "month": month,
                    "region": region,
                    "metric": metric,
                    "method": trend.method,
                    "first_year": first,
                    "last_year": last,
                    "n_years": trend.n_years,
                    "slope_million_km2_per_decade": f"{trend.slope_per_decade:.6g}",
                    "low_95_million_km2_per_decade": f"{low:.6g}",
                    "high_95_million_km2_per_decade": f"{high:.6g}",
                }
            )
    with output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def package_report(report: Path, archive: Path, months: tuple[int, ...]) -> None:
    """Package a versioned report with the configuration and linked documentation."""
    reports = [Path(name) for name in (*TABLES, "methods.md", "results.md", "trends.csv")]
    reports.extend(Path("figures") / name for name in figure_names(months))
    files = {Path("reports") / path: report / path for path in reports}
    files.update({path: path for path in sorted(Path("configs").iterdir()) if path.is_file()})
    for name in ("data-provenance.md", "scientific-scope.md"):
        path = Path("docs") / name
        files[path] = path
    for path in files.values():
        if not path.is_file():
            raise ValueError(f"Missing report file: {path}")
        if path.resolve() == archive.resolve():
            raise ValueError(f"Archive path would overwrite a report file: {path}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for relative, path in files.items():
            bundle.write(path, relative)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS_PATH)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES_PATH)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--archive", type=Path, help="Package the existing report as a ZIP.")
    args = parser.parse_args(argv)
    try:
        figures = load_figures_config(args.figures)
        if args.archive:
            package_report(args.output, args.archive, figures.months)
            print(f"Packaged {args.archive}")
            return
        source = load_analysis_config(args.analysis).output_directory
        monthly = source / "monthly_indicators.csv"
        files = {Path(name): source / name for name in TABLES}
        for name in figure_names(figures.months):
            files[Path("figures") / name] = figures.output_directory / name
        for path in files.values():
            if not path.is_file():
                raise ValueError(f"Missing {path}. Run the pipeline, comparison and figures first.")
        (args.output / "figures").mkdir(parents=True, exist_ok=True)
        write_trends(monthly, args.output / "trends.csv", figures.months, figures.trend_period)
        for relative, path in files.items():
            target = args.output / relative
            if path.suffix in {".csv", ".json"}:
                target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
            else:
                copyfile(path, target)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Exported research results to {args.output}")


if __name__ == "__main__":
    main()
