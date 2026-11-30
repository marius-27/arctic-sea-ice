# Arctic sea ice change from 1979 to 2024

Pan-Arctic sea ice extent and ice area declined in both March and September.
The September extent trend was **−0.740 million km² per decade**, more than twice
the March decline of **−0.350 million km² per decade**. The NSIDC Sea Ice Index
shows the same seasonal ordering over the common period.

## Seasonal and regional trends

The table gives OLS slopes and 95% confidence intervals, in million km² per decade.
Both months have 46 observations. The autocorrelation-adjusted intervals for
pan-Arctic extent are [−0.422, −0.278] in March and [−0.861, −0.620] in September.
The [trend table](trends.csv) includes all regions, extent and area, Theil–Sen
estimates and both autocorrelation adjustments.

| Month | Extent | Ice area |
|---|---:|---:|
| March | −0.350 [−0.407, −0.292] | −0.281 [−0.336, −0.227] |
| September | −0.740 [−0.847, −0.633] | −0.680 [−0.773, −0.587] |

In September, the Arctic Ocean region accounted for about 77% of the pan-Arctic
extent slope in the regional partition (−0.567 of −0.740 million km² per decade).
In March, Kara–Barents and the Greenland Sea together accounted for about 45%
of the total extent slope (−0.157 of −0.350). These shares use the same period and
estimator for the total and each region.

![September mean extent and ice area with fitted trends](figures/seasonal_chart_09.png)

![March mean extent and ice area with fitted trends](figures/seasonal_chart_03.png)

The maps show where the concentration trends occur. Their units are percentage
points of concentration per decade, while the tables describe area and extent in
million km² per decade. Small positive patches in March north of Greenland are
sensitive to interpretation because concentration is near saturation there and
the record crosses a product change. [March map](figures/trend_map_03.png) ·
[September map](figures/trend_map_09.png)

## Comparison with the NSIDC Sea Ice Index

The first four rows use the same metric, estimator and interval of years for both
products. Each bracket is a 95% confidence interval. The intervals overlap for
all four paired estimates. The historical benchmark rows give the stated
published values and the outcome of the coverage check. A dash indicates an
unavailable estimate or difference.

| Definition and period | Unit | OSI SAF | NSIDC | OSI SAF − NSIDC |
|---|---|---:|---:|---:|
| March mean extent, OLS, 1979–2024 | Million km²/decade | −0.350 [−0.407, −0.292] | −0.374 [−0.433, −0.316] | +0.025 |
| March mean extent, Theil–Sen, 1979–2024 | Million km²/decade | −0.355 [−0.406, −0.290] | −0.376 [−0.427, −0.307] | +0.022 |
| September mean extent, OLS, 1979–2024 | Million km²/decade | −0.740 [−0.847, −0.633] | −0.779 [−0.895, −0.662] | +0.038 |
| September mean extent, Theil–Sen, 1979–2024 | Million km²/decade | −0.728 [−0.824, −0.628] | −0.760 [−0.869, −0.650] | +0.032 |
| Lowest trailing five-day mean extent, 2012 | Million km² | 3.29, 17 Sep | 3.39, 17 Sep | −0.10 |
| Lowest trailing five-day mean extent, 2026 | Million km² | — | 4.60, 12 Sep | — |
| September mean extent, 2026 | Million km² | — | 4.81 | — |
| September mean extent, OLS, 1979–2026 | Million km²/decade | — | −0.741 | — |

The three 2026 comparisons are blocked because the Copernicus series ends in
September 2025. The published 1979–2026 trend is converted from −0.0741 million
km² per year. The 2012 record minimum is a single observed event, with no reported
confidence interval here. [Published benchmarks and coverage checks](comparison.csv) ·
[Matched-period estimates](nsidc_trend_comparison.csv)

The 2025 partial record reached an observed five-day minimum of 4.52 million km²
on 8 September. The minimum is bounded within the available observations. The
2025 record ends on 29 September and the pipeline flags the year as incomplete.
[Daily-series minima and coverage flags](annual_minima.csv)

Across the overlapping observations, OSI SAF extent averaged 1.63 million km²
below NSIDC in March and 0.24 below in September. The eligible missing ocean area
is large enough to accommodate the mean offsets. The offsets also changed over
time. In 1979–2024 they narrowed by 0.025 million km² per decade in March and
0.038 in September. The estimated step at the 2021 OSI SAF product transition
was +0.016 million km² (p = 0.124), with insufficient evidence to establish a
step. The NSIDC product change in 2025 is assessed using only nine post-change
months. [Monthly offsets](nsidc_discrepancy_by_month.csv) ·
[Difference trends](nsidc_discrepancy_drift.csv) ·
[Transition diagnostics](nsidc_discrepancy_steps.csv)

See the [methods and limitations](methods.md) and the provenance records for the
[Copernicus run](provenance.json) and [NSIDC comparison](comparison_provenance.json).

Generated using E.U. Copernicus Marine Service Information; https://doi.org/10.48670/moi-00136

Copyright EUMETSAT
