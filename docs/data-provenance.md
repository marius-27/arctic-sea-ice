# Data provenance and licences

Where the data used by this project come from, how each download is recorded, and the
licence terms that apply. Acceptance criterion A of the research plan requires every
result to be traceable to the source, version and access date of the data it was
computed from.

## Sources

The series downloaded by the pipeline are configured in
[`configs/ingest.yaml`](../configs/ingest.yaml). Their identifiers and coverage come from
the data manifest, [`configs/data_manifest.yaml`](../configs/data_manifest.yaml), which is
generated from the Copernicus Marine catalogue.

| Series | Copernicus Marine dataset | Version | Original product | Period used |
|---|---|---|---|---|
| `cdr` | `OSISAF-GLO-SEAICE_CONC_TIMESERIES-NH-LA-OBS` | 202003 | EUMETSAT OSI SAF `osi-450-a`, Sea Ice Concentration Climate Data Record v3 (SMMR, SSM/I, SSMIS) | 1979-01-01 to 2020-12-31 |
| `icdr` | `OSISAF-GLO-SEAICE_CONC_CONT_TIMESERIES-NH-LA-OBS` | 202003 | EUMETSAT OSI SAF `osi-430-a`, Interim Climate Data Record v3 (SSMIS) | 2021-01-01 to 2025-09-29 |

Both datasets belong to the Copernicus Marine product
`SEAICE_GLO_SEAICE_L4_REP_OBSERVATIONS_011_009`, DOI
[10.48670/moi-00136](https://doi.org/10.48670/moi-00136). The original OSI SAF records
have their own DOIs:

- CDR `osi-450-a`: [10.15770/EUM_SAF_OSI_0013](https://doi.org/10.15770/EUM_SAF_OSI_0013)
- ICDR `osi-430-a`: [10.15770/EUM_SAF_OSI_0014](https://doi.org/10.15770/EUM_SAF_OSI_0014)

Both series are downloaded from the `default` part (a regular latitude-longitude grid),
with the variables `ice_conc` (sea ice concentration, %) and `status_flag` (bit flags for
land, lakes, filtering and interpolation).

### External reference: NSIDC Sea Ice Index

The benchmark (research plan, sections 2 and 6) uses the **NSIDC Sea Ice Index,
Version 4** (G02135, DOI [10.7265/a98x-0f50](https://doi.org/10.7265/a98x-0f50)): the
published monthly (`N_MM_extent_v4.0.csv`) and daily (`N_seaice_extent_daily_v4.0.csv`)
Northern Hemisphere extent, public CSV files that need no account. They are configured,
with the published reference values of the research plan (each with its source, URL and
verification date), in [`configs/benchmarks.yaml`](../configs/benchmarks.yaml), and
downloaded into `data/external/nsidc/` (ignored by Git). Each file has a JSON sidecar
with its URL, access time, size and SHA-256 checksum; a file that no longer matches its
checksum is refused. NSIDC revises the index as new data arrive, so a download is a
snapshot dated by its sidecar. NSIDC itself changed source product in 2025 (NSIDC-0051 to
the AMSR2-based NSIDC-0803); the comparison reports the effect of that change.

## How each download is recorded

Data are downloaded month by month into `data/raw/`, which is ignored by Git:

```text
data/raw/<dataset_id>/<version>/<part>/<YYYY>/<dataset_id>_<YYYY-MM>.nc
data/raw/<dataset_id>/<version>/<part>/<YYYY>/<dataset_id>_<YYYY-MM>.json
```

The JSON file next to each month records:

| Field | Meaning |
|---|---|
| `request` | dataset ID, version, part, variables, first and last day, latitude limit |
| `file`, `size_bytes`, `sha256` | the data file and its SHA-256 checksum |
| `downloaded_at` | UTC time of the download, i.e. the access date |
| `copernicusmarine_version` | version of the Copernicus Marine Toolbox used |

The version and part are pinned in every request, so a new catalogue version is never
downloaded silently. Months whose recorded request no longer matches the configuration
are downloaded again. `--verify` recomputes the checksums of cached months.

The NetCDF files keep the global attributes written by the producer (title, DOI, licence,
algorithm, source sensors, product version), so each file also documents itself.

## Reproducing the download

```bash
uv run copernicusmarine login                  # once; credentials stay outside the repository
uv run python -m arctic_sea_ice.ingest --check-login
uv run python -m arctic_sea_ice.ingest --download
```

The complete download is about 10 GB. For a small subset, limit the period, for example
`--start 2012-09-01 --end 2012-09-30`, or the series, for example `--series icdr`.

## Reproducing the results

All exported tables are rebuilt from the downloaded months and the configuration
(`configs/ingest.yaml`, `configs/analysis.yaml`, `configs/regions.geojson`) by one
command, which never downloads anything:

```bash
uv run python -m arctic_sea_ice.pipeline
uv run python -m arctic_sea_ice.pipeline --daily data/processed/daily_indicators.nc
```

The first form recomputes everything (about half an hour for 1979-2025); the second
reuses the daily indicators of an earlier run and rebuilds the other tables in seconds.
The tables are written to `data/processed/` together with `provenance.json`, which
records the datasets and versions used, the first and last download dates of their
months, the toolbox versions, the analysis parameters, the SHA-256 checksums of the
three configuration files and the required credits below.

The comparison with the NSIDC reference is rebuilt the same way:

```bash
uv run python -m arctic_sea_ice.benchmark --download   # the NSIDC files, when refreshed
uv run python -m arctic_sea_ice.comparison
```

It writes `comparison.csv` (published values, compared or blocked with the reason), the
year-by-year NSIDC tables (monthly means, minima, trends), the discrepancy diagnostics
and `comparison_provenance.json`, which records the NSIDC access dates and citation.

## Licences

### Copernicus Marine Service

The products are provided under the
[Copernicus Marine Service licence](https://marine.copernicus.eu/user-corner/service-commitments-and-licence),
free of charge. It allows derived products ("Value Added Products or Derivative Work")
for any purpose and the redistribution of products in their original form. The products
are provided without any warranty as to their quality or accuracy.

Required acknowledgements (licence, article 2.4):

- Figures, tables and other derived products:
  *"Generated using E.U. Copernicus Marine Service Information;
  [https://doi.org/10.48670/moi-00136](https://doi.org/10.48670/moi-00136)"*
- Publications, including the final report of this project:
  *"This study has been conducted using E.U. Copernicus Marine Service Information;
  [https://doi.org/10.48670/moi-00136](https://doi.org/10.48670/moi-00136)"*

### EUMETSAT OSI SAF

The licence attribute of the OSI SAF files states that all intellectual property rights
belong to EUMETSAT, that use is granted to every user free of charge, and that the credit
**"Copyright EUMETSAT"** must be shown under each product shown. EUMETSAT gives no
warranty about the products and does not guarantee their continuity or availability.

### NSIDC Sea Ice Index

The Sea Ice Index is free to use; as a condition of use NSIDC asks that it be cited:

*Fetterer, F., Knowles, K., Meier, W. N., Savoie, M., Windnagel, A. K. & Stafford, T.
(2025). Sea Ice Index. (G02135, Version 4). [Data Set]. Boulder, Colorado USA. National
Snow and Ice Data Center. https://doi.org/10.7265/a98x-0f50*, with the date accessed.

The citation is written into `comparison_provenance.json` and must accompany every
table or figure that shows NSIDC values.

### In this repository

- Raw data are never committed: `data/` is ignored by Git and files over 1 MB are
  rejected by a pre-commit hook.
- Every figure and table derived from these data carries both credits: the Copernicus
  Marine sentence with the DOI, and "Copyright EUMETSAT". The exported CSV tables carry
  them in the `provenance.json` written next to them; reports and figures print them.
- Copernicus Marine credentials are never committed.
