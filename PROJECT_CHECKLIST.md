# xG project checklist

**Ready for review before the push.** The three baselines and the initial RBF SVM are in the active comparison. The next modeling task is to agree on the SVM follow-up and review its results before starting another model.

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

## Remaining work and owners

Model leads follow the project guide. Agree on the order of the later models and split the shared tasks when we reach them.

- [ ] **Push this portion · David** — Review the staged files and push the current code, Markdown, aggregate metrics, and figures. Raw and processed data, per-shot predictions, and the local archive are Git-ignored.
- [ ] **SVM follow-up · David**
    - [ ] Preserve the first grid's entry point, settings, metrics, figures, and local predictions. Give each follow-up its own runnable entry point and output filenames. Record the command, code revision, dependency versions, source checksum, split or sample IDs, seed, and model settings so the run can be reproduced after later edits.
    - [x] Fit full-feature logistic regression on the original 20,000 shots. It still led the initial RBF on validation log loss and AUC. [Follow-up results](03_Results/metrics/svm_higher_gamma_trials.csv)
    - [x] Test `C=4, gamma=0.25` with the original fitting and calibration samples. It had higher log loss than `gamma=0.125`. Save the code, results, and sample provenance separately. [Run manifest](03_Results/metrics/svm_higher_gamma_manifest.json)
    - [x] Run one linear SVM at `C=1` on the same 20,000 fitting shots and 5,000 calibration shots. It beat the initial RBF and was close to matched logistic. [Linear SVM results](03_Results/metrics/svm_linear_probe_trials.csv)
    - [x] Run one degree-2 polynomial SVM on the same fitting and calibration shots. Its calibrated predictions clustered near 6.77% and it trailed the linear SVM and matched logistic. [Polynomial results](03_Results/metrics/svm_polynomial_probe_trials.csv)
    - [x] Replay the original RBF to recover its raw scores. AUC dropped from 0.9847 on fitting shots to 0.6127 on unseen calibration games and 0.6110 on validation. [RBF split metrics](03_Results/metrics/svm_rbf_generalization_metrics.csv)
    - [ ] Compare log loss, ROC AUC, calibration, and runtime. Score every candidate on the same 111,054 validation shots.
    - [ ] For future SVM runs, save raw decision scores and calibrated xG on the fitting, calibration, and validation shots. Compare raw AUC across the splits and compare raw versus calibrated AUC within each split. [Shared scoring helper](xg_utils/svm_diagnostics.py)
    - [x] Run linear SVM at `C=1` on the same full outer-training folds as logistic. Calibrate on game-grouped inner out-of-fold scores. [Full-data linear SVM result](03_Results/metrics/cv_linear_full_reference_summary.csv)
    - [x] Compare full-data linear SVM at `C=0.001, 0.01, 0.1, 1` with the same outer and inner folds. Keep `C=1`, which had the lowest pooled log loss. [Linear tuning results](03_Results/metrics/cv_linear_full_c_grid_summary.csv)
    - [ ] Review the matched results before deciding whether to expand the RBF `C` / gamma grid, test balanced class weights, or move on.
- [ ] **Random forest · Diya**
    - Initial tuning: first grid over number of trees, max depth, and min samples per leaf.
    - Second run: narrow the grid around the best settings.
    - Other considerations: class weights, feature importance plot, calibration check.
- [ ] **Gradient boosting · David**
    - Initial tuning: first grid over learning rate, number of trees, and max depth.
    - Second run: refine around the best settings; add early stopping on validation loss.
    - Other considerations: subsampling rate, feature importance, calibration check.
- [ ] **MLP · Diya**
    - Initial setup: choose architecture (layers, units), activation, and early-stopping rule.
    - Hyperparameter tuning: learning rate, L2 / dropout strength, batch size.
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
