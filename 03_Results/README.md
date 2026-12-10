# Results index

## Final holdout (2026–27)

The November 24 snapshot yielded 31,836 eligible shots across 384 games. Use the **all shots** cohort for the main results table and **hockeyR matched** for comparisons that require a hockeyR prediction on every shot.

| File | Use |
| --- | --- |
| [Holdout summary](metrics/final_holdout/summary.csv) | Log loss, ROC AUC, Brier score, and calibration by model and cohort |
| [Paired comparisons](metrics/final_holdout/paired_comparisons.csv) | Per-shot log-loss differences and whole-game bootstrap intervals. Positive values favor the reference. |
| [Holdout segments](metrics/final_holdout/segments.csv) | Observed performance by shot distance, rink area, manpower, rebound, shot type, and other contexts |
| [Holdout manifest](metrics/final_holdout/manifest.json) | Snapshot date, input checksums, and matched-shot coverage |

## Stack selection and contributions (2025–26)

| File | Use |
| --- | --- |
| [Validation summary](metrics/stack_lightgbm_coarse_v2/validation_summary.csv) | Compare eight base models, averaging, and fitted stack variants on 111,054 shots |
| [Context-aware stack versus LightGBM](metrics/stack_lightgbm_coarse_v2/vs_best_standalone.csv) | Paired comparison against the strongest standalone model |
| [Leave-one-model-out analysis](metrics/stack_lightgbm_coarse_v2/leave_one_out.csv) | Change in log loss when a base input is removed and the stack is refit |
| [Stack weights](metrics/stack_lightgbm_coarse_v2/weights.csv) | Learned coefficients by shot context |
| [Contribution figure](figures/stack_lightgbm_coarse_v2_stack_context_contributions.png) | Visual summary of model contributions |
| [External-layer validation](metrics/external_blend_v2/validation_summary.csv) | Compare the hockeyR layer with recalibration alone on 2025–26 |

Use 2025–26 omission estimates to discuss model contributions. The 2026–27 segment tables show how the finished models performed in those situations.

## Data audits

- [Dataset audit](metrics/data_audit.csv) for eligibility filters and goal rates on development and validation.
- [State audit](metrics/state_audit.csv) for shot counts and goal rates by game state.
- [Numeric audit](metrics/numeric_audit.csv) for feature ranges and quantiles.

## Earlier experiments

The [metrics directory](metrics/) also contains development cross-validation output (`cv_*`), original baseline and SVM trials, and earlier stacking runs. The [project checklist](../04_Documentation/PROJECT_CHECKLIST.md) links to the relevant files by model. The [figures directory](figures/) contains the earlier validation and tuning plots, and [search plans](search_plans/) stores the recorded XGBoost candidate grids.
