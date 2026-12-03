# Validation and overfitting plan

We will develop models on 2023–24 and 2024–25, report comparisons on 2025–26, and reserve 2026–27 for the final locked comparison. The existing single-split runs are exploratory and remain reproducible. We have already used 2025–26 for model choices, so the final holdout is the independent check.

## One protocol for model development

| Stage | Rule |
| --- | --- |
| Shared preparation | Start with the same historical archive, regular-season filters, unblocked attempts, and empty-net exclusion. Use the common feature allowlist. Keep `shotID`, `game_id`, and `season` for joins and splitting only. |
| Development CV | Use five fixed, stratified game-grouped folds on 2023–24 and 2024–25. Every candidate scores the same held-out games. Each shot gets exactly one out-of-fold prediction in this protocol. |
| Feature fitting | Fit categorical levels, scaling, and any data-driven feature selection inside each fold using its estimator fitting rows. Map unseen categories to `UNKNOWN`. |
| Calibration and early stopping | Give them separate games within the fold's training portion. The outer fold is for evaluation. SVMs use a distinct Platt calibration pool. For trees and the MLP, decide any game-held early-stopping procedure when we implement those models. |
| Chronological check | Use the forward option to fit on 2023–24 and score 2024–25. This is one forward check with the available development seasons. Grouped CV tests unseen games, and the forward check tests transfer to a later season. |
| Final comparison | Fix the feature set, model settings, calibration, and evaluation before scoring the 2026–27 snapshot. Keep the 2025–26 results as a common development comparison and report any reuse for tuning. |

Whole-game folds reflect the prediction task. Shots in a game share matchups, score and manpower trajectories, and sequences such as rebounds. Shots from the same game across folds can make assessment optimistic through those shared conditions, even when game ID is absent from the predictors. Game groups use both season and game ID. The later-season evaluation accounts for changes across seasons. [Roberts et al. on blocked cross-validation](https://doi.org/10.1111/ecog.02881) · [Stratified group folds](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

## Check what is available at shot time

- Score difference and skater counts describe the shot being evaluated. We use the period number and the elapsed time **since the previous event**. Elapsed time in the period and the time **until the next event** are outside the feature list. [MoneyPuck shot dictionary](https://peter-tanner.com/moneypuck/downloads/MoneyPuck_Shot_Data_Dictionary.csv)
- The next shot's timing, score, or skater counts could reveal whether the current shot was a goal. The preparation script compares adjacent score records only to audit the recorded pre-shot score. The next event and the audit flags stay outside the model matrix.
- The label, external MoneyPuck xG, event and team identifiers, and other post-shot fields stay outside the model matrix. The fold tests check that identifiers and future fields are excluded, and that categories seen only on held-out shots map to `UNKNOWN`.
- To test reliance on period, compare otherwise identical runs with and without `--drop-feature period`, using the same grouped folds. Period is known at shot time. This ablation measures whether it helps.

## Respond to an overfitting signal

1. Compare fitting and held-out log loss, Brier score, and ROC AUC. For an SVM, compare raw-margin AUC across the fitting, calibration, and outer evaluation games. Then compare raw and calibrated AUC within each cohort. Calibration-split probability scores are descriptive because the calibrator used those labels.
2. Choose one change before running it. For linear SVM, try a larger fitting sample alongside logistic on the same fitting games. For RBF, possible changes are a more regularized setting, a larger fitting sample, or scaling numeric measures while keeping indicators at 0/1. Compare a feature-treatment change on matched samples and account for the way it changes the scale of kernel distances.
3. Keep candidate grids small. Select by pooled out-of-fold log loss and inspect performance by fold, Brier score, AUC, and the fitting-to-assessment gap. Agree on a meaningful change before expanding a grid. Five folds give five fits per setting, and repeatedly choosing from a large grid can itself overfit the assessment. [Cawley and Talbot on model-selection bias](https://www.jmlr.org/papers/v11/cawley10a.html)
4. Introduce later model families one at a time. Use the same folds and feature rules for the tree ensembles and MLP. Choose model-specific controls such as tree depth or regularization and fit stopping decisions within the training portion. Keep the earlier scripts and outputs for reproduction.

## Prepared training budgets

Use **full fitting data wherever practical**. The 20,000- and 50,000-shot tiers are for faster experiments and learning-curve checks. Within each stage and calibration setup, the 20,000 fitting shots are the first 20,000 of the 50,000-shot sample. Both draw from the same eligible full pool and preserve its approximate goal rate. All tiers assess the same games.

```powershell
python 01_Code/01_data_prep/prepare_training_budgets.py --plan-id v1
```

The plan covers `grouped_1` through `grouped_5`, `forward_2024`, and `season_validation`. A full grouped run uses every outer-training shot, about 180,000 per fold. The full season-validation fitting pool has 225,258 shots, with 111,054 different shots for assessment. The plan uses historical data only.

Use `load_budget(stage, budget, policy="oof", plan_id="v1")` from [`xg_utils.training_budgets`](xg_utils/training_budgets.py). It returns keyed `fit`, `calibration`, and `assessment` tables. Join the keys to the shared shot data and fit preprocessing within the chosen fitting cohort.

- **`oof`** uses all eligible fitting games at the full tier. Its separate calibration table is empty. A probability calibrator can use game-grouped out-of-fold scores from the fitting pool before refitting the model on that pool.
- **`holdout`** reserves separate games for calibration, with a fixed 5,000-shot calibration sample. Full fitting uses all eligible shots in the remaining games. Use this for a quicker calibrated kernel experiment when cross-fitting would be too costly.

The compressed membership files are local under `02_Data/processed/training_budgets/v1/`. The [audit](03_Results/metrics/training_budgets_v1_audit.csv) records shot, goal, and game counts for each stage and tier. The [manifest](03_Results/metrics/training_budgets_v1_manifest.json) records source and membership checksums. After preparing historical data on another machine, run the same command to regenerate missing local membership files. The command checks the committed plan before restoring them. Use a new ID when changing a plan.

## Run one named experiment

Prepare the historical data using the existing README commands first. From the repository root:

```powershell
python 01_Code/02_models/cross_validate.py --model logistic --run-id logistic_cv
python 01_Code/02_models/cross_validate.py --model linear_svm --run-id linear_cv
python 01_Code/02_models/cross_validate.py --model logistic --protocol forward --run-id logistic_forward
```

Run with `--help` for the registered baselines and SVMs. Repeat `--candidate C=0.01 --candidate C=0.1` to compare settings within one model. For a numeric feature ablation, use `--drop-feature period`. Use `--scaling continuous` to keep binary flags and one-hot indicators unscaled. A matched sampled comparison uses `logistic_matched` and an SVM with the same `--fit-shots` value and protocol.

Each run writes aggregate and fold metrics plus a manifest under `03_Results/metrics/`. The manifest records the data checksum, seed, candidate settings, software versions, and hashes of fold membership. Per-shot scores go under the Git-ignored predictions directory. SVM runs also save raw margins and calibrated xG for fitting and calibration shots. Run IDs are unique so earlier runs remain available. Use [`cross_validation.py`](xg_utils/cross_validation.py) for new model implementations instead of making family-specific evaluation folds.

## Reference checks

The first grouped runs replayed fixed logistic and linear SVM settings to verify the protocol. All three assessed the same 225,258 development shots. The sampled logistic and linear SVM also used the same fitting shots within each fold. Their pooled log loss was 0.21857 and 0.21923, respectively. Full-cohort logistic reached 0.21746 with a larger training budget per fold. These checks use development folds while the older tables use the separate 2025–26 season. [Matched logistic](03_Results/metrics/cv_logistic_matched_reference_summary.csv) · [Linear SVM](03_Results/metrics/cv_linear_reference_summary.csv) · [Full-cohort logistic](03_Results/metrics/cv_logistic_reference_summary.csv)

The full-data linear SVM reference at `C=1` used the exact fitting and assessment shot IDs from full-cohort logistic in all five folds. Its Platt calibration used five inner game-grouped folds per outer fold, giving each fitting shot one held-out score. The final SVM in each outer fold fit all eligible shots. It scored 0.21803 pooled log loss and 0.75976 ROC AUC, and the run took 101 seconds. Reproduce it with `python 01_Code/02_models/cross_validate_linear_full.py --run-id linear_full_replay`. [Full-data linear SVM results](03_Results/metrics/cv_linear_full_reference_summary.csv) · [Run manifest](03_Results/metrics/cv_linear_full_reference_manifest.json)

The follow-up tested `C=0.001, 0.01, 0.1` on the same outer fitting and assessment shots and inner calibration folds. The sweep took 310 seconds. We selected the saved `C=1` setting, which had the lowest log loss in all five folds. `C=0.1` was about 0.000003 higher per shot, and full-cohort logistic retained the lower pooled log loss of 0.21746. Reproduce the sweep with `python 01_Code/02_models/cross_validate_linear_grid.py --run-id linear_full_c_grid_replay --c 0.001 0.01 0.1`. [Linear grid results](03_Results/metrics/cv_linear_full_c_grid_summary.csv) · [Fold metrics](03_Results/metrics/cv_linear_full_c_grid_folds.csv) · [Run manifest](03_Results/metrics/cv_linear_full_c_grid_manifest.json)


## Tracking where models succeed and fail

Every new `cross_validate.py` run also writes `cv_<run-id>_tracking.csv` and `cv_<run-id>_segments.csv`, and its fold metrics gain extra columns. The original summary, fold and score columns are unchanged. All tracking uses predicted probabilities; nothing is converted to a goal/no-goal call.

| Output | What it shows |
| --- | --- |
| Skill vs. a constant model | `log_loss_skill` and `brier_skill` compare with predicting the outer-training goal rate for every shot. Raw log loss depends on the goal rate, so skill is the fairer comparison with published models. |
| Calibration | `calibration_slope` and `calibration_intercept` come from refitting the goal on logit(xG). A slope below 1 means predictions are too extreme, which is typical of overfitting. `calibration_error_10bin` is the shot-weighted gap over ten equal-count bins. |
| Spread and ranking | xG percentiles (1st–99th) and the share of goals in the top 10% of xG. |
| Overfitting | Fold-mean gaps between fitting-shot and held-out AUC and log loss. |
| Runtime | Fit, calibration and scoring seconds per fold and candidate. |
| SVM internals | Platt slope and intercept, the share of shots with a positive margin, support vectors, and goal support vectors at the C bound. |
| Segments | AUC, log loss, Brier, xG per goal and calibration slope by manpower, score, period, rebound, rush, shot type and distance band. AUC and slope need at least 20 goals and 20 non-goals. |
| Review flags | Named warnings such as a reversed ranking, a narrow xG range, a calibration slope outside 0.8–1.25, total xG more than 10% off, a fitting AUC gap above 0.05, or no improvement over the constant model. Run `track_models.py --list-flags` for the definitions. The thresholds are heuristics for review, not pass/fail rules. |

To track runs saved before these outputs existed, or the 2025–26 validation predictions, run `python 01_Code/04_analysis/track_models.py --validation --cv-run <run-id>`. It reads saved scores, never refits, and never overwrites existing CV tracking files. Validation tracking writes `validation_tracking.csv` and `validation_by_segment.csv` and leaves `validation_comparison.csv` and `validation_by_state.csv` untouched.
