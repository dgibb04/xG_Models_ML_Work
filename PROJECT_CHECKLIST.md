# xG project checklist

**SVM Stage 2 done; Stage 3 running.** Every model follows the shared [tuning protocol](VALIDATION_PLAN.md#tuning-protocol-for-every-model). SVM runs made before it are exploratory. The RBF SVM at `C=16, gamma=2^-9` is the first kernel setting to beat both matched references. Running: the polynomial low-`C` edge check (`poly_edge_lowc`), the distance-only baseline (`logistic_distance_only`) and RBF refinement (`rbf_refine`). Next: Stage 4 scale-up.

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
- [x] Check the `shotRush` flag against the raw MoneyPuck file. The fault is in MoneyPuck's source data, not our pipeline: processed counts match the raw file exactly. The flag marks 0.06–0.19% of shots in every season (64 of 111,054 in validation) and does not follow MoneyPuck's own definition (last event in another zone within 4 seconds). Rebuilding that rule finds about 1,900 rush shots in 2024–25 against 68 flagged, but even rebuilt rushes score no more often than other shots, because play-by-play data does not record zone entries. Decision: keep `shotRush` as is (it is nearly constant, so no model has been relying on it), treat the rush segment as too small to interpret, and report this as a data limitation. It applies to every model.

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
    - [x] Stage 1 setup screen: scaling `all` vs `continuous` × class weight none vs `balanced`. **Both kernels use `continuous` scaling with `balanced` weights.** Unweighted fits collapse to near-constant xG (polynomial AUC 0.53, reversed Platt slope). For the RBF, `continuous` beat `all` in 5 of 5 folds. `poly_screen_all` was stopped after fold 3 ran 44+ minutes against 9 minutes per earlier fold. It started before the iteration cap, so it wrote no results and was not rerun. [RBF screen](03_Results/metrics/cv_rbf_screen_continuous_tracking.csv) · [Polynomial screen](03_Results/metrics/cv_poly_screen_continuous_tracking.csv)
    - [x] Stage 2 coarse search with the chosen setup: 9 RBF and 8 polynomial candidates.
        - [x] RBF `C=256` (`rbf_coarse_c256`): best `gamma=2^-9` at 0.21916 log loss, tied with the matched linear SVM. Larger gamma overfit (fitting-gap AUC 0.13 and 0.29). [Results](03_Results/metrics/cv_rbf_coarse_c256_tracking.csv)
        - [x] RBF `C=16` (`rbf_coarse_c16`): **best `gamma=2^-9` at 0.21777 log loss and 0.758 AUC, calibration slope 1.00.** It beats the matched linear SVM (−0.00145, 5 of 5 folds) and matched logistic (−0.00080, 5 of 5 folds) under the improvement rule. It trails full-data logistic by 0.00031. [Results](03_Results/metrics/cv_rbf_coarse_c16_tracking.csv) · [vs. matched logistic](03_Results/metrics/cv_compare_rbf_coarse_c16-candidate_1_vs_logistic_matched_reference-candidate_1.csv)
        - [x] RBF `C=1` (`rbf_coarse_c1`): best `gamma=2^-7` at 0.21815, behind `C=16, gamma=2^-9`. `gamma=2^-9` underfits at this `C` (fitting-gap AUC 0.007), and `gamma=2^-5` overfits. The best region is near `C=16` with small gamma. [Results](03_Results/metrics/cv_rbf_coarse_c1_tracking.csv)
        - [x] Polynomial degree {2, 3} × `C` {0.1, 1, 10, 100}, `gamma=2^-5` (`poly_coarse`): best degree 2, `C=0.1` at 0.21875. It is better than the matched linear SVM on average but in only 3 of 5 folds, so it does not meet the rule. It ties matched logistic. Both `C=100` fits hit the 2M-iteration cap in every fold and are flagged. Overfitting grows with `C` and degree. [Results](03_Results/metrics/cv_poly_coarse_tracking.csv)
        - [ ] Both kernels' best settings sit at the edge of their grids (smallest gamma, smallest `C`). Before Stage 3, check one step past each edge.
    - [ ] Stage 3 refinement, only if Stage 2 beats the matched linear SVM under the improvement rule. The RBF qualifies. The polynomial does not so far. Otherwise report the linear SVM as the SVM entry and stop.
    - [ ] Stage 4 scale-up for each kernel's best setting: an exact fit at 50,000 shots, plus a full-data approximation (Nyström features for the RBF, explicit degree-2 features for the polynomial, each with a balanced linear SVM and Platt calibration). Compare with full-data logistic.
    - [ ] Stage 5: lock the SVM settings, score the 2025–26 validation season once, and write up the SVM section.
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
