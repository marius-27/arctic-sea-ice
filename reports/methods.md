# Methods and limitations

## Observations and coverage

The analysis uses version 202003 of the OSI SAF Northern Hemisphere climate data
record (CDR, 1979–2020) and interim record (ICDR, 2021–29 September 2025) from
Copernicus Marine. The core trend period is 1979–2024 and the common domain starts
at 40°N. The pipeline processes 561 monthly subsets of sea ice concentration and
status flags. The [run manifest](provenance.json) records dataset IDs, download dates
and configuration hashes. The reference is the daily and monthly Northern Hemisphere
NSIDC Sea Ice Index v4, retrieved on 30 November 2026.
[Copernicus Marine provenance](../docs/data-provenance.md) · [NSIDC Sea Ice Index v4](https://doi.org/10.7265/a98x-0f50)

## Indicators and trends

1. Convert concentration to a fraction. Exclude land, lakes and invalid observations.
   Use the spherical area of each latitude–longitude grid cell and retain missing
   ocean area as a separate coverage diagnostic.
2. For daily **extent**, sum the ocean cell areas where concentration is at least
   15%. For daily **ice area**, sum ocean cell area multiplied by its valid ice
   fraction, including concentrations below 15%. Aggregate on each product's native
   grid and assign cells to approximate basin polygons. The residual region makes
   the regional sums cover the whole study domain.
3. Average daily values into months. The configured coverage rule requires at least
   25% of calendar days with observations and observations in both halves of the
   month. Compute anomalies against the same calendar month in 1991–2020. For the
   NSIDC annual minimum comparison, take the lowest trailing five-day mean and its
   ending date. The window spans calendar days and skips unavailable observations.
   Track minima near gaps and whether the record covers the whole year.
4. Fit one point per year for March and September. The ordinary least squares (OLS)
   intervals use Student's t. The Theil–Sen slope uses pairwise slopes with a Sen
   interval. The trend export includes both methods with and without their
   autocorrelation adjustments. Confidence intervals reflect the fitted series and
   sampling model. [Statistical details and references](../docs/scientific-scope.md)
5. Fit concentration trends per cell from monthly mean concentration after mapping
   the ICDR to the CDR display grid by nearest neighbour. Require valid monthly
   concentration in at least 80% of the core years per cell. This display procedure
   is separate from the native-grid aggregation used for extent and area.
6. To attribute the offset to NSIDC, estimate the extent in the gap cells where ice
   is possible. Each region's gap area takes the ice fraction of that region's
   observed ocean area (extent over observed area) in the same month and year. Average
   the estimate by calendar month and compare it with the mean NSIDC − OSI SAF
   offset. The minimum and maximum missing ocean area by calendar month show whether
   the gaps are a fixed mask or change between years.

## Limitations

- Early satellite sampling is typically every other day. Outages and coastal
  coverage gaps can affect monthly means and daily minima. The September 2024
  five-day minimum is adjacent to a gap and is unbounded in the pipeline's
  diagnostic. The 2025 record lacks the last day of September and the final three
  months of the year.
- The Copernicus and NSIDC products differ in domain, grids, masks and retrieval
  algorithms. Their time series also have different product transitions. The
  coastal coverage diagnostic bounds a possible missing contribution under a
  generous assumption that all eligible missing cells contain threshold-level ice.
  The regional gap estimate is more realistic but assumes gap cells resemble the
  observed cells of their region. Neither can measure how much ice was present in
  those cells.
- The basin boundaries are approximate. Local map trends can reflect differences
  between the climate and interim products, especially near coasts and in cells
  near saturation. Regional confidence intervals are individual intervals without
  a multiple-comparison adjustment.
- This release evaluates estimator choice, autocorrelation and an independent
  reference product at the fixed 15% extent threshold. A 10%/20% threshold
  sensitivity study, an alternative-grid sensitivity study and the separate
  AMSR series remain outside the reported results. The observed trends support
  descriptions of change. Attribution requires a separate analysis.

## Reproduction

Run from the repository root using the locked environment. The Copernicus downloads
require authentication. Reuse the original cached NSIDC files and Copernicus chunks
to reproduce the dated snapshot, since upstream data can be revised. Run the
benchmark download only if the NSIDC cache is missing or you want to refresh it.

```bash
uv sync --locked
uv run python -m arctic_sea_ice.ingest --download --verify
uv run python -m arctic_sea_ice.pipeline
uv run python -m arctic_sea_ice.benchmark --download  # first download or deliberate refresh
uv run python -m arctic_sea_ice.comparison
uv run python -m arctic_sea_ice.figures
uv run python -m arctic_sea_ice.report
```

For a full rebuild into an existing workspace, use a fresh figure output directory
in `configs/figures.yaml` so the trend maps rebuild their monthly concentration
cache. The report exporter copies derived tables and PNGs and computes the
regional trend table from the pipeline's monthly indicators. CI packages the
versioned report, data products, configurations and provenance into a ZIP. To
produce the same bundle locally, run:

```bash
uv run python -m arctic_sea_ice.report --archive dist/arctic-sea-ice-report.zip
```

This study has been conducted using E.U. Copernicus Marine Service Information; https://doi.org/10.48670/moi-00136

Copyright EUMETSAT
