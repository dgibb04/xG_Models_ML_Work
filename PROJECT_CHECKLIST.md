# xG project checklist

**Tuning protocol agreed; SVM Stage 1 next.** The three baselines and the initial RBF SVM are in the active comparison. Every model now follows the shared [tuning protocol](VALIDATION_PLAN.md#tuning-protocol-for-every-model). SVM runs made before it are exploratory. Next, run the kernel SVM setup screen.

## Completed

- [x] Prepare one historical MoneyPuck dataset and audit the shot filters, goal labels, geometry, and game states. Training contains **225,258 shots** from 2023–24 and 2024–25. Validation contains **111,054 shots** from 2025–26. [Data audit](03_Results/metrics/data_audit.csv)
- [x] Fit the distance-and-angle and full-feature logistic baselines and Gaussian Naive Bayes. Test L1 versus L2 for geometry logistic and keep L2 at `C=0.001`. Full-feature logistic is the main reference at **0.2260 log loss** and **0.7438 ROC AUC**. [Baseline tuning decisions](README.md#baseline-tuning-decisions)
- [x] Run the nine equally weighted RBF SVM trials with Platt calibration and document the research and choices. The best initial setting, `C=4` and `gamma=0.125`, reached **0.2453 log loss** and **0.6110 ROC AUC**. [SVM methods and results](README.md#rbf-svm-with-platt-calibration)
- [x] Compare the models on the same validation shots. Save the overall and per-state metrics, ROC curves, and calibration curves. [Validation comparison](03_Results/metrics/validation_comparison.csv) · [State results](03_Results/metrics/validation_by_state.csv) · [ROC curves](03_Results/figures/validation_roc.png) · [Calibration curves](03_Results/figures/validation_calibration.png)

## Shared data and EDA for every model

- [x] Use [`prepare_data.py`](01_Code/01_data_prep/prepare_data.py) as the single entry point for raw historical data. The shared rules keep regular-season unblocked attempts (`SHOT`, `MISS`, `GOAL`) and exclude empty-net shots. The prep script checks shot keys and target labels, derives shooter-relative score and skater counts, and fits the categorical vocabulary on training only. Missing or unseen categories map to `UNKNOWN`. [Feature definitions](xg_utils/features.py)
- [x] Use the same EDA from that run to describe each model's input population. The data audit records counts before and after filtering, missing values, and feature checks. The state audit describes shot counts and goal rates by game state. The numeric audit summarizes retained feature distributions. [Data audit](03_Results/metrics/data_audit.csv) · [State audit](03_Results/metrics/state_audit.csv) · [Numeric audit](03_Results/metrics/numeric_audit.csv)
- [x] Use the shared split loader in the active trainers and comparison script. The two-feature logistic baseline selects distance and angle from the same cohort. Full-feature logistic, Gaussian Naive Bayes, and the SVM use the same feature manifest. The SVM takes fitting and calibration samples only after the shared filtering, and all four models score the same validation shot keys. [Shared data loader](xg_utils/data.py)
- [ ] For each new model, load the prepared splits, fit any additional transforms on its training rows, and record any feature ablation or training subsample. Save one prediction per validation shot using `shotID, game_id, season, pred`. If the shared filters change, rerun preparation and every affected model before comparing results.
- [x] Set up a shared development CV runner with whole-game folds, fold-local encoding and scaling, and game-disjoint SVM calibration. Use it for new tuning decisions and keep the 2026–27 holdout for the final comparison. [Validation plan](VALIDATION_PLAN.md)
- [x] Prepare nested 20,000- and 50,000-shot training options and the full fitting pool for each validation stage. Reuse the saved shot keys to compare data budgets. [Training budget audit](03_Results/metrics/training_budgets_v1_audit.csv)
- [x] Track where models succeed and fail. CV runs and `track_models.py` save log-loss skill against a constant model, calibration slope, xG spread, top-decile goal share, fitting gaps, runtime, segment results and review flags. [Tracking outputs](VALIDATION_PLAN.md#tracking-where-models-succeed-and-fail) · [Validation tracking](03_Results/metrics/validation_tracking.csv) · [Validation segments](03_Results/metrics/validation_by_segment.csv)
- [ ] Agree on the [tuning protocol](VALIDATION_PLAN.md#tuning-protocol-for-every-model). Each owner confirms the search ranges in their model's row before the first run.
- [x] Add a paired comparison between two CV runs: per-fold wins, a game-resampling interval and the improvement verdict. Use `track_models.py --compare`. The matched linear SVM trails matched logistic by 0.00066 (interval 0.00051 to 0.00080). [Comparison](03_Results/metrics/cv_compare_linear_reference-candidate_1_vs_logistic_matched_reference-candidate_1.csv)
- [ ] Add the distance-only logistic baseline from the literature: `cross_validate.py --model logistic_geometry --drop-feature shotAngleAbs --run-id logistic_distance_only`.
- [ ] Check the `shotRush` flag against the raw MoneyPuck file. Only 64 of 111,054 validation shots are marked as rushes. If the flag is wrong, it affects every model's features.

## Remaining work and owners

Model leads follow the project guide. Agree on the order of the later models and split the shared tasks when we reach them.

- [x] **Push this portion · David** — Pushed in `fc3c34c`. Raw and processed data, per-shot predictions, and the local archive are Git-ignored.
- [ ] **SVM follow-up · David**
    - Items in this first group are exploratory under the tuning protocol. They inform setup choices but do not select final settings.
    - [x] Preserve the first grid's entry point, settings, metrics, figures, and local predictions. Give each follow-up its own runnable entry point and output filenames. Record the command, code revision, dependency versions, source checksum, split or sample IDs, seed, and model settings so the run can be reproduced after later edits.
    - [x] Fit full-feature logistic regression on the original 20,000 shots. It still led the initial RBF on validation log loss and AUC. [Follow-up results](03_Results/metrics/svm_higher_gamma_trials.csv)
    - [x] Test `C=4, gamma=0.25` with the original fitting and calibration samples. It had higher log loss than `gamma=0.125`. Save the code, results, and sample provenance separately. [Run manifest](03_Results/metrics/svm_higher_gamma_manifest.json)
    - [x] Run one linear SVM at `C=1` on the same 20,000 fitting shots and 5,000 calibration shots. It beat the initial RBF and was close to matched logistic. [Linear SVM results](03_Results/metrics/svm_linear_probe_trials.csv)
    - [x] Run one degree-2 polynomial SVM on the same fitting and calibration shots. Its calibrated predictions clustered near 6.77% and it trailed the linear SVM and matched logistic. [Polynomial results](03_Results/metrics/svm_polynomial_probe_trials.csv)
    - [x] Replay the original RBF to recover its raw scores. AUC dropped from 0.9847 on fitting shots to 0.6127 on unseen calibration games and 0.6110 on validation. [RBF split metrics](03_Results/metrics/svm_rbf_generalization_metrics.csv)
    - [ ] Compare log loss, ROC AUC, calibration, and runtime. Score every candidate on the same 111,054 validation shots.
    - [x] For future SVM runs, save raw decision scores and calibrated xG on the fitting, calibration, and validation shots. `cross_validate.py` saves them for fitting, calibration and held-out games. Compare raw AUC across the splits and compare raw versus calibrated AUC within each split. [Shared scoring helper](xg_utils/svm_diagnostics.py)
    - [x] Run linear SVM at `C=1` on the same full outer-training folds as logistic. Calibrate on game-grouped inner out-of-fold scores. [Full-data linear SVM result](03_Results/metrics/cv_linear_full_reference_summary.csv)
    - [x] Compare full-data linear SVM at `C=0.001, 0.01, 0.1, 1` with the same outer and inner folds. Keep `C=1`, which had the lowest pooled log loss. [Linear tuning results](03_Results/metrics/cv_linear_full_c_grid_summary.csv)
    - [x] Diagnose the original kernel fits. The polynomial SVM put 1,328 of 1,329 goals at the C bound and classified almost no shot as a goal. Its Platt sigmoid then reversed the ranking. Standardized one-hot columns reached z = 141. [Kernel diagnostics](03_Results/metrics/svm_kernel_diagnostics_models.csv) · [Split metrics](03_Results/metrics/svm_kernel_diagnostics_splits.csv) · [Scaling audit](03_Results/metrics/svm_kernel_diagnostics_scaling.csv)
    - Protocol stages for the RBF and polynomial kernels:
    - [ ] Stage 1 setup screen: scaling `all` vs `continuous` × class weight none vs `balanced`. Run IDs `rbf_screen_all`, `rbf_screen_continuous`, `poly_screen_all` and `poly_screen_continuous`.
    - [ ] Stage 2 coarse search with the chosen setup: 9 RBF and 8 polynomial candidates. Time the largest-`C` candidate first.
    - [ ] Stage 3 refinement, only if Stage 2 beats the matched linear SVM under the improvement rule. Otherwise report the linear SVM as the SVM entry and stop.
    - [ ] Optional data-budget check: the best kernel setting and matched logistic at 50,000 fitting shots.
- [ ] **Random forest · Diya**
    - Initial tuning: about 12 random draws over min samples per leaf, max features and max depth, with about 500 trees (not tuned). See the [protocol row](VALIDATION_PLAN.md#search-plan-by-model).
    - Second run: narrow the search around the best settings.
    - Other considerations: no class weights unless recalibrated, feature importance plot, calibration check.
- [ ] **Gradient boosting · David**
    - Initial tuning: about 12 random draws over learning rate, max depth, min child weight and subsample. Choose the number of trees by early stopping on held-out games within each fold. See the [protocol row](VALIDATION_PLAN.md#search-plan-by-model).
    - Second run: refine around the best settings.
    - Other considerations: subsampling rate, feature importance, calibration check.
- [ ] **MLP · Diya**
    - Initial setup: continuous-only scaling and early stopping on held-out games. See the [protocol row](VALIDATION_PLAN.md#search-plan-by-model).
    - Hyperparameter tuning: about 12 draws over architecture, learning rate and L2 strength.
    - Second run: refine around the best settings.
    - Other considerations: feature scaling, training/validation loss curves, calibration check.
- [ ] **Final holdout and MoneyPuck comparison · Shared**
    - Confirm the 2026–27 snapshot date and freeze the file.
    - Once all model choices are locked, score every model and MoneyPuck `xGoal` once on the same test shots.
- [ ] **Stacking and disagreement analysis · Shared**
    - Setup: decide which predictions train the stacker (validation-season predictions).
    - Runs: simple average → weighted logistic stacker → context-aware stacker; compare each against the best single model.
    - Analysis: identify and document the shot types where models disagree, and which side is more often right.
- [ ] **Report and presentation · Shared**
    - Assign sections to each person.
    - Build from the final tables, plots, research sources, and limitations.
