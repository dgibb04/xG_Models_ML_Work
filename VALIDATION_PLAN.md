# Validation and overfitting plan

We will develop models on 2023–24 and 2024–25, report comparisons on 2025–26, and reserve 2026–27 for the final locked comparison. The existing single-split runs are exploratory and remain reproducible. We have already used 2025–26 for model choices, so the final holdout is the independent check.

## One protocol for model development

| Stage | Rule |
| --- | --- |
| Shared preparation | Start with the same historical archive, regular-season filters, unblocked attempts, and empty-net exclusion. Use the common feature allowlist. Keep `shotID`, `game_id`, and `season` for joins and splitting only. |
| Development CV | Use five fixed, stratified game-grouped folds on 2023–24 and 2024–25. Every candidate scores the same held-out games. Each shot gets exactly one out-of-fold prediction in this protocol. |
| Feature fitting | Fit categorical levels, scaling, and any data-driven feature selection inside each fold using its estimator fitting rows. Map unseen categories to `UNKNOWN`. |
| Calibration and early stopping | Give them separate games within the fold's training portion. The outer fold is for evaluation. SVMs use a distinct Platt calibration pool. Gradient boosting stops early on the same 20% of games, held out from fitting. Decide the MLP's early-stopping procedure when we implement it. |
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

## Tuning protocol for every model

We write each search down before running it. The procedure is fixed in advance; the selected values come from the data. Research identifies which hyperparameters matter for each model family and what ranges are reasonable, but the best values depend on the dataset. [Probst, Boulesteix and Bischl on tunability](https://www.jmlr.org/papers/v20/18-444.html)

Runs made before this section are **exploratory**: the first RBF grid, the single-split SVM follow-ups and the kernel diagnostics. They remain reproducible and inform the setup choices below, but they do not select final settings.

### Shared rules

1. **Setup decisions first.** Settle preprocessing and loss-level choices (scaling, class weights, early-stopping rule, training budget) with a small screen at one fixed setting before tuning numeric hyperparameters.
2. **One coarse search with a stated budget, then at most one refinement** around the best setting. A fixed budget of grid or random candidates is usually enough when only a few hyperparameters matter. [Bergstra and Bengio on random search](https://www.jmlr.org/papers/v13/bergstra12a.html)
3. **Select by pooled out-of-fold log loss** on the five grouped folds. Log loss is primary because an xG model's main job is calibrated probabilities; AUC measures ranking only and can look good for a poorly calibrated model. [Robberechts and Davis on xG calibration](https://dtai.cs.kuleuven.be/sports/blog/how-data-availability-affects-the-ability-to-learn-good-xg-models)
4. **Require a real improvement.** A more complex or costlier setting replaces a simpler one only if it lowers log loss in at least four of five folds and a paired game-resampling interval for the difference excludes zero. Repeatedly choosing among many candidates can overfit the assessment folds. [Cawley and Talbot on model-selection bias](https://www.jmlr.org/papers/v11/cawley10a.html)
5. **Check the tracking outputs before accepting a setting**: review flags, the fitting-to-held-out gap, the calibration slope and the strength-state segments.
6. **Compare with the right reference.** Full-data models are compared with full-cohort logistic. Sampled models are compared with matched logistic on the same fitting shots. If the coarse search does not beat the reference, report the negative result and stop.
7. **Score the 2025–26 season once per locked model**, and the 2026–27 holdout once at the end.

### Stages for every model

Every model moves through the same stages. A stage starts only when the previous one has passed its gate. Each model's stage checklist, with run IDs and results, is in the [project checklist](PROJECT_CHECKLIST.md#remaining-work-and-owners).

| Stage | Purpose | Gate to the next stage |
| --- | --- | --- |
| 0. Smoke test | One run at library defaults to check the code path, run time, convergence and calibration slope | Runs cleanly and finishes in the expected time |
| 1. Setup screen | Settle preprocessing and loss-level choices at one fixed setting (rule 1) | Each choice is kept only if it meets the improvement rule or is needed for a valid fit |
| 2. Coarse search | The search written in the model's row below: a grid for two or three hyperparameters, random draws with a fixed seed for more | The best candidate beats the model's reference under rule 4. If not, report the negative result and stop. |
| 3. Refinement | At most one small search around the Stage 2 winner, including one step past any edge of the range | Keep the refined setting only if it meets rule 4 against the Stage 2 winner |
| 4. Scale-up or variant | One planned change at the locked setting: more training data for sampled models, or a structural variant | Keep the change only if it meets rule 4 |
| 5. Lock | Fix the settings and score the 2025–26 season once, together with the other locked models (rule 7) | — |

Search methods differ by model. With two or three hyperparameters, a grid is small enough. With four or more, a grid grows too fast: the gradient boosting space below has 648 combinations. A fixed budget of random draws covers the few hyperparameters that matter more efficiently. [Bergstra and Bengio on random search](https://www.jmlr.org/papers/v13/bergstra12a.html) The draws are generated from a recorded seed and saved before the run.

### Baseline ladder

Published hockey xG evaluations compare against a distance-only logistic model and a richer logistic model. They report AUC and log loss by strength state. AUC on future seasons ranges from about 0.73 for distance only to 0.77 for logistic with shot context and about 0.78 for gradient boosting with prior-event features. Those figures are 5v5 only, so compare log-loss skill rather than raw log loss. [Younggren and Younggren, xG review](https://docs.google.com/presentation/d/1lT3Iafa2QWpf0JwdzG8voc0BgVVjHFFf/htmlpresent) · [Evolving-Hockey xG by strength state](https://evolving-hockey.com/?p=394) · [Macdonald, Lennon and Sturdivant](https://arxiv.org/abs/1205.1746)

Our ladder is the constant goal rate, then distance-only logistic, distance-and-angle logistic and full-feature logistic. MoneyPuck `xGoal` joins the ladder on the final holdout.

### Search plan by model

The model owner confirms the ranges in their row before the first run.

| Model | Setup decisions | Coarse search | Refinement | Research basis |
| --- | --- | --- | --- | --- |
| Logistic (geometry, full) | Done: L2 penalty | Done: `C` | — | Distance-only run still to add as the literature baseline |
| Gaussian NB | Done | Done: `var_smoothing` | — | Review its validation flags before the final report |
| Linear SVM | Done: full data, inner-fold Platt | Done: `C = 0.001–1`, kept `C=1` | — | [Hsu, Chang and Lin](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf) |
| RBF SVM | Scaling `all` vs `continuous` × class weight none vs `balanced`, at `C=16, gamma=2^-7` | `C ∈ {1, 16, 256}` × `gamma ∈ {2^-9, 2^-7, 2^-5}` | 3 half-step log2 points around the best | [Hsu, Chang and Lin](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf); small gamma with large C approaches a linear SVM [Keerthi and Lin](https://doi.org/10.1162/089976603321891855) |
| Polynomial SVM | Same screen at `C=10, gamma=1/32, coef0=1` | `degree ∈ {2, 3}` × `C ∈ {0.1, 1, 10, 100}` | 3 points around the best | [Hsu, Chang and Lin](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf) |
| Random forest | About 500 trees, not tuned; no class weights; check calibration | About 12 random draws: `min_samples_leaf ∈ {1, 5, 20, 50, 100}`, `max_features ∈ {sqrt, 0.33, 0.5}`, `max_depth ∈ {None, 10, 20}` | Narrow around the best | More trees rarely hurt; features per split and node size matter most [Probst, Wright and Boulesteix](https://doi.org/10.1002/widm.1301) |
| Gradient boosting (XGBoost) | All fitting shots, no scaling, no class weights. Early stopping on the held-out 20% of games in each fold's training portion: up to 2,000 trees, stopping after 50 rounds without improvement. Screen `max_delta_step ∈ {0, 1}` at `learning_rate=0.1, max_depth=6`. | 40 random draws: `learning_rate ∈ {0.02, 0.05, 0.1}`, `max_depth ∈ {3, 4, 6}`, `min_child_weight ∈ {1, 10, 50}`, `subsample ∈ {0.7, 1.0}`, `colsample_bytree ∈ {0.7, 1.0}`, `gamma ∈ {0, 1, 5}`, `reg_lambda ∈ {1, 10}`. `reg_alpha` stays at 0. Gamma and lambda were added after the smoke test showed a fitting-to-held-out AUC gap of 0.041, before any Stage 2 run. | Around Stage 2's best draw: a grid over the hyperparameters that mattered or sat at an edge, plus one point each for the rest. For `draw_27`: `learning_rate ∈ {0.01, 0.02}` × `subsample ∈ {0.5, 0.7}` × `gamma ∈ {0.5, 1, 2}` (12, including `draw_27` itself as a reproducibility check), plus `max_depth=5` and `min_child_weight=5` (14 in all). `learning_rate=0.01` gets a 4,000-tree limit. A grid rather than one change at a time, because learning rate, subsampling and gamma can interact. Stage 4 variant: separate even-strength, power-play and short-handed models at the locked setting. | Smaller learning rates with more trees generalize better [Friedman](https://doi.org/10.1214/aos/1013203451); [tunability](https://www.jmlr.org/papers/v20/18-444.html). Do not reweight classes when probabilities matter; use `max_delta_step` instead [XGBoost tuning notes](https://xgboost.readthedocs.io/en/stable/tutorials/param_tuning.html). Public hockey models use random or Bayesian search with early stopping and fit separate models by strength state [Evolving-Hockey](https://evolving-hockey.com/?p=394); [HockeyStats](https://hockeystats.com/methodology/expected-goals); [Säfvenberger](https://safvenberger.github.io/expected-goals-in-ice-hockey) |
| MLP | Continuous-only scaling; early stopping on held-out games; Adam | About 12 draws: hidden layers `(32)`, `(64, 32)` or `(128, 64)` × learning rate `{1e-3, 3e-4}` × L2 `{1e-5, 1e-4, 1e-3}` | Narrow around the best | Learning rate matters most [Bengio](https://arxiv.org/abs/1206.5533); early stopping [Prechelt](https://doi.org/10.1007/3-540-49430-8_3) |

Apply rule 4 with `python 01_Code/04_analysis/track_models.py --compare <run>:<candidate> <run>:<candidate>`. It requires the same out-of-fold shots and folds, and it writes per-fold differences, a 95% paired game-resampling interval and the verdict to `cv_compare_<challenger>_vs_<reference>.csv`.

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
| Calibration | `calibration_slope` and `calibration_intercept` come from refitting the goal on logit(xG). A slope below 1 means predictions are too extreme, which is typical of overfitting. `calibration_error_10bin` is the shot-weighted gap over ten equal-count bins. `max_season_xg_error` is the largest gap between total xG and goals in any one season, flagged above 3% following [HockeyStats](https://hockeystats.com/methodology/expected-goals). |
| Spread and ranking | xG percentiles (1st–99th) and the share of goals in the top 10% of xG. |
| Overfitting | Fold-mean gaps between fitting-shot and held-out AUC and log loss. |
| Runtime | Fit, calibration and scoring seconds per fold and candidate. |
| Convergence | Whether each fit converged, and the solver iterations used. Kernel SVMs stop at 2,000,000 iterations (`KERNEL_MAX_ITER` in `cross_validate.py`) instead of running without limit. A fit that hits the limit is recorded and flagged `did_not_converge`, because scikit-learn otherwise returns a partly trained model with only a warning. Override the limit per candidate with `--candidate max_iter=...`. For gradient boosting, the number of trees kept by early stopping in each fold. A fold that reaches the 2,000-tree limit is flagged `trees_at_limit`. |
| SVM internals | Platt slope and intercept, the share of shots with a positive margin, support vectors, and goal support vectors at the C bound. |
| Segments | AUC, log loss, Brier, xG per goal and calibration slope by manpower, score, period, rebound, rush, shot type and distance band. AUC and slope need at least 20 goals and 20 non-goals. The rush segment is too small to interpret: MoneyPuck's `shotRush` flags under 0.2% of shots and does not match its documented definition (see the [checklist](PROJECT_CHECKLIST.md#shared-data-and-eda-for-every-model)). |
| Review flags | Named warnings such as a reversed ranking, a narrow xG range, a calibration slope outside 0.8–1.25, total xG more than 10% off, a fitting AUC gap above 0.05, or no improvement over the constant model. Run `track_models.py --list-flags` for the definitions. The thresholds are heuristics for review, not pass/fail rules. |

To track runs saved before these outputs existed, or the 2025–26 validation predictions, run `python 01_Code/04_analysis/track_models.py --validation --cv-run <run-id>`. It reads saved scores, never refits, and never overwrites existing CV tracking files. Validation tracking writes `validation_tracking.csv` and `validation_by_segment.csv` and leaves `validation_comparison.csv` and `validation_by_state.csv` untouched.
