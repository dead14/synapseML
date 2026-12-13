# External corrosion inspection sample

Panduan dalam bahasa Indonesia tersedia di [Tutorial pemula](../../../docs/TUTORIAL-ID.md#4-coba-data-korosi-bawaan). Untuk data sendiri, ikuti [latihan mengubah tabel Excel menjadi CSV dan membaca prediksi](../../../docs/TUTORIAL-ID.md#5-olah-data-inspeksi-sendiri).

[Download the original data from Mendeley Data](https://doi.org/10.17632/c2h2jf5c54.1).
Rioshar Yarveisy, Faisal Khan and Rouzbeh Abbassi (2021), *Dataset for: Cross-country Pipeline Inspection Data Analysis and Testing of Probabilistic Degradation Models*, version 1. The source data and derived CSVs are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep this attribution and describe any further changes when sharing them.

## What each reading means

The four workbooks contain 3,198,420 reported external corrosion features. For each girth weld number (`GWNUM`) and inspection, we subtract the maximum reported depth (`MD.mm`) from nominal wall thickness (`WT.mm`). This gives a **proxy for minimum remaining wall thickness per joint**. The deepest feature may differ across runs. Changes in detection, reporting or alignment can also change the estimate. The proxy can increase, and the sample preserves those increases.

We use the same weld number as a tentative match across runs. We require all four runs, one nominal thickness, positive joint lengths with a range of at most 0.15 m, and depths in [0, nominal thickness). The length tolerance is a screening choice. It cannot verify physical identity. Of 19,479 distinct IDs, 15,470 pass these checks. The included [ili.csv](ili.csv) takes the midpoint ID of each of 32 equal-sized intervals in the sorted list of eligible IDs (zero-based index `floor((i + 0.5) * N / 32)`). Thickness values are rounded to four decimal places. The choice of IDs does not depend on the direction of change or prediction error.

## Evaluation

The reported years 1, 3, 5 and 7 become elapsed years 0, 2, 4 and 6. Asset installation dates are unknown. Each joint gets its own model with the first reading as the initial condition. We fit the first three readings and use the fourth timestamp to set the forecast horizon. The fourth thickness is used only for scoring after the cohort has been selected. The constant prior of 0.05 mm/year is an experiment setting. There are no measured fluid conditions or instrument uncertainties in these workbooks, so the feature vector stays fixed and readings have equal relative weights. The solver uses seed 42, 12 collocation points, 150 Adam epochs and up to 35 L-BFGS iterations.

Run from the workspace root with a new output filename.

```powershell
cargo run --release -p synapse-cli -- corrosion-eval --export forecasts.csv
cargo run --release -p synapse-cli -- corrosion-eval --input crates/synapse-corrosion/data/ili.csv --joint-id 260 --prior-rate 0.05
```

Custom CSV requires a header with `joint_id` (unsigned integer), `time_years` (nonnegative), `source` (`ILI` or `UT`) and `thickness_mm` (positive). Optionally supply positive `std_dev_mm` values for inverse-variance weighting within each modality. Provide at least three distinct times per joint and one reading per time. The evaluator sorts each series and holds out its latest observation. The export gives the last training value, hybrid prediction, observed value and signed error (predicted minus observed) in mm.

| Method on the bundled sample | MAE (mm) | RMSE (mm) |
| --- | ---: | ---: |
| Hybrid model | 0.43442 | 0.55610 |
| Carry forward the last reading | 0.24125 | 0.34001 |

The simpler forecast has lower errors here. This temporal comparison covers one pipeline and a limited set of complete histories. It cannot establish accuracy on other pipelines, a failure probability or a safe remaining life.

## Rebuild the CSVs

Training and evaluation run entirely in Rust. Optional regeneration uses Node.js 20+, curl and bsdtar (Windows ships it as tar.exe). From the workspace root, run

```powershell
node crates/synapse-corrosion/data/prepare.mjs
```

The script downloads about 269 MB to `target/year{1,3,5,7}.xlsx`, checks the published SHA-256 digests, reads the fixed worksheet columns and rewrites `ili.csv` and `target/ili-all.csv`. The latter contains all 61,880 eligible readings. Use `--input target/ili-all.csv --joint-id 260` to evaluate a selected joint. Omitting the filter trains 15,470 separate models and may take a long time. The Studio **Corrosion integrity** view uses the bundled sample and caches its first evaluation until the server restarts.
