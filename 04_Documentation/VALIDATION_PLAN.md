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

Use `load_budget(stage, budget, policy="oof", plan_id="v1")` from [`xg_utils.training_budgets`](../xg_utils/training_budgets.py). It returns keyed `fit`, `calibration`, and `assessment` tables. Join the keys to the shared shot data and fit preprocessing within the chosen fitting cohort.

- **`oof`** uses all eligible fitting games at the full tier. Its separate calibration table is empty. A probability calibrator can use game-grouped out-of-fold scores from the fitting pool before refitting the model on that pool.
- **`holdout`** reserves separate games for calibration, with a fixed 5,000-shot calibration sample. Full fitting uses all eligible shots in the remaining games. Use this for a quicker calibrated kernel experiment when cross-fitting would be too costly.

The compressed membership files are local under `02_Data/processed/training_budgets/v1/`. The [audit](../03_Results/metrics/training_budgets_v1_audit.csv) records shot, goal, and game counts for each stage and tier. The [manifest](../03_Results/metrics/training_budgets_v1_manifest.json) records source and membership checksums. After preparing historical data on another machine, run the same command to regenerate missing local membership files. The command checks the committed plan before restoring them. Use a new ID when changing a plan.

## Run one named experiment

Prepare the historical data using the existing README commands first. From the repository root:

```powershell
python 01_Code/02_models/development/cross_validate.py --model logistic --run-id logistic_cv
python 01_Code/02_models/development/cross_validate.py --model linear_svm --run-id linear_cv
python 01_Code/02_models/development/cross_validate.py --model logistic --protocol forward --run-id logistic_forward
```

Run with `--help` for the registered baselines and SVMs. Repeat `--candidate C=0.01 --candidate C=0.1` to compare settings within one model. For a numeric feature ablation, use `--drop-feature period`. Use `--scaling continuous` to keep binary flags and one-hot indicators unscaled. A matched sampled comparison uses `logistic_matched` and an SVM with the same `--fit-shots` value and protocol.

Each run writes aggregate and fold metrics plus a manifest under `03_Results/metrics/`. The manifest records the data checksum, seed, candidate settings, software versions, and hashes of fold membership. Per-shot scores go under the Git-ignored predictions directory. SVM runs also save raw margins and calibrated xG for fitting and calibration shots. Run IDs are unique so earlier runs remain available. Use [`cross_validation.py`](../xg_utils/cross_validation.py) for new model implementations instead of making family-specific evaluation folds.

## Reference checks

The first grouped runs replayed fixed logistic and linear SVM settings to verify the protocol. All three assessed the same 225,258 development shots. The sampled logistic and linear SVM also used the same fitting shots within each fold. Their pooled log loss was 0.21857 and 0.21923, respectively. Full-cohort logistic reached 0.21746 with a larger training budget per fold. These checks use development folds while the older tables use the separate 2025–26 season. [Matched logistic](../03_Results/metrics/cv_logistic_matched_reference_summary.csv) · [Linear SVM](../03_Results/metrics/cv_linear_reference_summary.csv) · [Full-cohort logistic](../03_Results/metrics/cv_logistic_reference_summary.csv)

The full-data linear SVM reference at `C=1` used the exact fitting and assessment shot IDs from full-cohort logistic in all five folds. Its Platt calibration used five inner game-grouped folds per outer fold, giving each fitting shot one held-out score. The final SVM in each outer fold fit all eligible shots. It scored 0.21803 pooled log loss and 0.75976 ROC AUC, and the run took 101 seconds. Reproduce it with `python 01_Code/02_models/development/cross_validate_linear_full.py --run-id linear_full_replay`. [Full-data linear SVM results](../03_Results/metrics/cv_linear_full_reference_summary.csv) · [Run manifest](../03_Results/metrics/cv_linear_full_reference_manifest.json)

The follow-up tested `C=0.001, 0.01, 0.1` on the same outer fitting and assessment shots and inner calibration folds. The sweep took 310 seconds. We selected the saved `C=1` setting, which had the lowest log loss in all five folds. `C=0.1` was about 0.000003 higher per shot, and full-cohort logistic retained the lower pooled log loss of 0.21746. Reproduce the sweep with `python 01_Code/02_models/development/cross_validate_linear_grid.py --run-id linear_full_c_grid_replay --c 0.001 0.01 0.1`. [Linear grid results](../03_Results/metrics/cv_linear_full_c_grid_summary.csv) · [Fold metrics](../03_Results/metrics/cv_linear_full_c_grid_folds.csv) · [Run manifest](../03_Results/metrics/cv_linear_full_c_grid_manifest.json)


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

## Stacked xG model

| Data | Role |
| --- | --- |
| **2023–24 and 2024–25** | Fit the stacker on the locked base models' predictions for the same five game-grouped assessment folds, covering 225,258 shots. Fit each base estimator, its preprocessing, calibration, and stopping decisions using only games outside its assessment fold. |
| **2025–26** | Compare the predeclared stack candidates and standalone models on the same 111,054 shots and select the final configuration. Fit the base models on the two development seasons using their locked recipes. Keep both base-model and stacker fitting on the development seasons. |
| **Frozen 2026–27 snapshot from November 24** | Score the selected stack, locked standalone models, and eligible external benchmarks once. Use the same fitted-model recipes and stack weights used for 2025–26. Freeze the feature list, base roster, preprocessing, calibration, and evaluation before calculating test metrics. |

### Prediction inputs and candidates

1. Start with seven base models: full-feature logistic, XGBoost `draw_27`, random forest `random_forest_refine:candidate_1`, MLP `mlp_refine:candidate_4`, and the three locked SVMs. Reuse the saved OOF predictions for XGBoost, logistic, and the SVMs when the manifests match the lock. Regenerate the locked forest and MLP OOF and 2025–26 prediction files where they are missing locally. If the small logistic regularization check changes its lock, regenerate both its OOF and 2025–26 predictions before fitting the stack. [Locked settings](PROJECT_CHECKLIST.md#locked-svm-and-xgboost-settings)
2. Join on `season, game_id, shotID`. Require exactly one finite probability per eligible shot and base model, the same assessment-fold assignment across development files, and identical goal labels and shot coverage. Use only the `oof` prediction rows for the development matrix. Keep game identifiers and labels separate from the predictor columns.
3. Compare the standalone models, one-input logistic recalibration for XGBoost and LightGBM, equal-weight averages, and L2 logistic stacks on clipped probability logits. Fit all coefficients and intercepts on development OOF predictions with clipping at `1e-6` and `C=1`. Evaluate the original seven inputs and the roster with LightGBM. The context-aware candidate lets weights shift with manpower, rebound status, distance band, shot type, and rink area. Apply stronger L2 shrinkage to these adjustments than to the shared weights.
4. Inspect the training fit for diagnostics only. The 2025–26 season is the out-of-time check for every fitted stack candidate. If a separate stacked CV estimate becomes necessary, regenerate base-level predictions within each outer training split before fitting its meta-model.

### Evaluation and selection

Use pooled shot-level log loss as the primary metric. Calculate paired 95% intervals for the difference from frozen XGBoost by resampling entire games. Also report Brier score, ROC AUC, calibration intercept and slope, a reliability plot, and total xG per goal. Show results by strength state, rebounds, shot type, and distance, with counts. Compare with both raw and recalibrated XGBoost so a gain from calibration alone is identifiable.

Use the 2025–26 comparison to decide whether a stack improves over standalone LightGBM, its recalibrated version, and the simpler stack candidates. Prefer the simpler model when the paired interval includes zero for the difference. Check calibration and segment results before locking. Treat the intervals on this selection season as descriptive and use the frozen 2026–27 result for the final claim. Save the model manifest, coefficient values, input order, and shot-key and source checksums with the comparison.

Report learned logit coefficients alongside performance. For the context-aware fit, average the effective model coefficient across the shots in each reported category. Refit the stack from development OOF data after removing each input and after removing the three SVMs together. Report the resulting change in 2025–26 log loss overall and by segment. Positive change means the removed input helped the full fit. Coefficients reflect how correlated predictions are combined, while removal tests whether the other models can make up for the missing input. Flag small segments and use whole-game bootstrap intervals for comparisons with at least 20 games, 20 goals, and 20 non-goals.

### External shot-level benchmarks

- **MoneyPuck.** Use the published `xGoal` column in the raw snapshot for the final benchmark and fixed-weight blends. The current published model was trained on shots from 2023–24 through 2025–26. A local `shots_2026.csv` contains 32,107 raw rows, which matches the expected snapshot count. Confirm its provenance against the shared November 24 copy before recording the date and SHA-256 under the [final holdout instructions](#reproduce-the-final-holdout). Credit MoneyPuck when reporting results. [Downloads and attribution terms](https://moneypuck.com/data.htm) · [Model methodology](https://www.moneypuck.com/about.htm)
- **SportsDataverse's hockeyR retrain.** The public 5v5 and special-teams JSON boosters use a documented training window of 2010–11 through 2023–24. Use hockeyR's play-by-play feature preparation and pin the artifact revision. Use the scores as a standalone benchmark and as an input to the separate layer fit on 2025–26. [Training window and scoring code](https://github.com/sportsdataverse/fastRhockey-nhl-data#model-retrain) · [JSON boosters](https://github.com/sportsdataverse/fastRhockey-nhl-data/tree/main/hockeyR/inst/extdata)
- **Current fastRhockey.** Its public play-by-play includes `xg` and supports downloads in Python or R. The November 13, 2026 model trained on a corpus that already includes part of 2026–27. A pinned version trained before the evaluation window would be needed for an independent benchmark on our frozen snapshot. [Training window](https://fastrhockey.sportsdataverse.org/articles/nhl-expected-goals-xg-model.html) · [Python play-by-play loader](https://py.sportsdataverse.org/docs/nhl/reference/loaders/pbp)

For external data, normalize the season convention and NHL game IDs. Check whether MoneyPuck's in-game event number `id` matches the provider's event ID on a development sample. Cross-check period, elapsed game time, event type, and shooter before accepting the mapping. Where event IDs differ, use unique matches on audited event fields and reject ambiguous rows. Publish coverage by strength and shot type. Compare every model on the same matched shots in each external table and report the full-cohort internal scores separately.

### External blend

The locked context-aware stack supplies one input to a separate second layer. Fit the hockeyR layer on matched 2025–26 shots, using the weight-adjusted probability from the pinned public boosters. Those boosters were trained through 2023–24. Five game-grouped folds compare the hockeyR blend with recalibration of the internal stack alone. The internal stack was selected on 2025–26, so the comparison remains a development diagnostic. Fit one final set of coefficients on all matched 2025–26 shots. Unmatched shots use the internal stack probability.

MoneyPuck trained its current model on a sample that includes 2025–26. Use its published `xGoal` at a fixed 50% weight in the external and full stacks. Recalibrate hockeyR on matched 2025–26 shots before combining it with MoneyPuck. [MoneyPuck methodology](https://moneypuck.com/about.htm)

| Stack | Frozen prediction | Fallback if hockeyR does not match |
| --- | --- | --- |
| Internal | Eight-model context stack | Same internal prediction |
| External | Mean of calibrated hockeyR and MoneyPuck | MoneyPuck |
| Full | Mean of the fitted internal + hockeyR layer and MoneyPuck | Mean of the internal stack and MoneyPuck |

The primary table includes all three stacks, their standalone inputs, and controls for internal recalibration and internal + MoneyPuck. Report the full cohort and the hockeyR-matched cohort separately. Positive paired log-loss differences favor the reference. Use the segment tables for comparisons by distance, rink area, manpower, shot type, and rebounds.

#### Reproduce the final holdout

1. Prepare the historical data to recover the shared feature vocabulary. See the [historical setup commands](BASELINE_EXPERIMENTS.md#reproduce-the-validation-run).
2. Verify the November 24 snapshot against the [holdout manifest](../03_Results/metrics/final_holdout/manifest.json). Place the snapshot at `02_Data/raw/moneypuck/shots_2026.csv` and write `2026-11-24` in `02_Data/raw/moneypuck/SNAPSHOT_DATE.txt`.
3. Place the two hockeyR boosters under `02_Data/external/hockeyR/`. Match the booster hashes in the [external blend manifest](../03_Results/metrics/external_blend_v2/manifest.json). Obtain the SportsDataverse `play_by_play_lite_2027.csv` matching the play-by-play SHA-256 in the holdout manifest. [SportsDataverse release](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite)
4. From the repo root, run the commands below. The separate output directory keeps the recorded final tables available.

```powershell
python 01_Code/01_data_prep/prepare_data.py --test
python 01_Code/03_stacking/run_final_holdout.py --hockeyr-pbp 02_Data/external/hockeyR/play_by_play_lite_2027.csv --output 03_Results/metrics/final_holdout_replay
```

The external blend manifest stores the fitted hockeyR coefficients and predeclared weights. The runner records the source hashes, saves the aligned standalone predictions locally, and produces overall, segment, and paired comparison tables. [Final runner](../01_Code/03_stacking/run_final_holdout.py) · [Blend script](../01_Code/03_stacking/blend_external.py)

### First merged prediction set

The local `02_Data/processed/stacking/merged_v1/` build contains `development_oof.csv` and `validation.csv` with eight internal predictions per shot. The seven original base models have full coverage. The eighth is a CPU LightGBM candidate inspired by xg-puck-benchmark. It uses MoneyPuck's pre-shot geometry, movement, and fatigue fields, selects its tree count on separate games, and refits on its development fitting pool. It reached 0.20667 development OOF log loss and 0.21281 on 2025–26. Its validation difference from XGBoost was −0.00463 (paired 95% interval −0.00534 to −0.00391). Compare any augmented stack with standalone LightGBM as well as XGBoost, and keep the original seven-model comparison available. [Feature reference](https://github.com/adambloebaum/xg-puck-benchmark) · [LightGBM scorer](../01_Code/03_stacking/score_money_lightgbm.py)

The same directory has `validation_benchmarks.csv` with the two hockeyR benchmark columns. MoneyPuck event numbers differed from NHL event IDs in the join check. Matching normalized game ID, period, elapsed clock, event type, team, and shooter uniquely joined 108,238 of 111,054 shots. The public boosters use class weights of 16.59 for 5v5 and 9.40 otherwise. The benchmark table preserves the raw scores and a weight-adjusted version that subtracts the log class weight from the margin before applying the sigmoid. No season outcomes are used in that adjustment. On the same matched shots, raw and weight-adjusted hockeyR log loss was 0.67435 and 0.23758, compared with 0.21733 for XGBoost and 0.21264 for LightGBM. The hockeyR scores come from the Python translation on the modern NHL feed. [Benchmark scorer](../01_Code/03_stacking/score_hockeyr_benchmark.py)

To rebuild the matrix, the `--candidate` option takes a model name, OOF CSV, CV candidate ID, and validation CSV. The `--benchmark` option takes a benchmark name and already matched validation CSV. Use a fresh run ID to preserve a previous merge. The merge checks keys, labels, and game-fold assignments and writes input and output checksums. [Merge script](../01_Code/03_stacking/build_prediction_matrix.py)

### First stack and where models help

The context-aware stack reached **0.212560 log loss** on 2025–26, compared with **0.212808** for LightGBM and **0.212783** for the global stack. The context-aware difference from LightGBM was −0.000248 with a paired 95% interval from −0.000404 to −0.000095. LightGBM remained the strongest standalone model within each distance and manpower band and on rebounds. Removing RBF SVM from the stack increased log loss by 0.000253 on rebounds and 0.000230 within 10 ft. Removing the MLP increased log loss by 0.000309 at 20–30 ft and 0.000584 on short-handed shots. The full stack improved on LightGBM on the power play by 0.000616 and trailed it on rebounds by 0.000615. [Overall results](../03_Results/metrics/stack_v1/validation_summary.csv) · [Per-model breakdown](../03_Results/metrics/stack_v1/base_models_by_category.csv) · [Removal tests](../03_Results/metrics/stack_v1/leave_one_out.csv)

The category summary gives each group's best standalone model, the model with the largest stack coefficient, the largest removal cost, and the group's contribution to the overall validation gain. A category's contribution is its share of validation shots multiplied by its log-loss improvement. Sum contributions within one dimension because categories from different dimensions overlap. Rink areas use shooter-oriented adjusted coordinates and fixed cuts at x = 25, 54, 69, and 89 ft and at |y| = 22 ft. Quick follow-ups are shots within two seconds of a previous shot or miss. The source has no explicit one-timer label. [Category summary](../03_Results/metrics/stack_v1/category_summary.csv) · [Contribution chart](../03_Results/figures/stack_v1_stack_context_contributions.png)

### Staged LightGBM tuning

1. **Stage 0 and setup.** Replay the first baseline fold to check reproducibility and time it. Keep the feature set, CPU training, learning rate of 0.04, and stopping rule fixed. Choose the tree count on a separate 20% of games with 50 rounds of patience and a 1,600-tree limit, then refit each fold's model on its full fitting pool.
2. **Stage 2.** Cross the depth and leaf-count pairs `(4, 15)`, `(6, 31)`, and `(8, 63)` with minimum leaf sizes of 25 and 75. Reuse the existing `(6, 31, 25)` baseline after the replay check. The best new setting must beat the baseline in four or more of five folds and have a paired 95% interval for the change in log loss entirely below zero.
3. **Stage 3.** If the coarse winner passes, test the adjacent depths with their corresponding leaf counts and two nearby minimum leaf sizes. Use 10 and 40 around 25, or 50 and 100 around 75. Adopt the refinement only if its best candidate passes the same rule against both the coarse winner and the original baseline. Review calibration and the fitting-to-assessment AUC gap.
4. **Stages 4 and 5.** Keep the data budget fixed. Score a selected replacement on 2025–26, substitute its OOF and validation predictions in the LightGBM column of a new merge, and refit the eight-model stack. Compare the rebuilt stack with tuned standalone LightGBM and the original stack. Keep the independent 2026–27 test for the final locked comparison. [Tuning runner](../01_Code/03_stacking/tune_money_lightgbm.py)

**Result.** The baseline fold replay matched saved predictions to within `1.11e-16`. The five new coarse settings took 140 seconds of fold time across 25 fits (4.2–6.7 seconds per fold). The best new setting, depth 4 with at most 15 leaves and a minimum of 25 shots per leaf, reached 0.206631 development OOF log loss versus 0.206668 for the current model. It improved four folds, with a paired 95% interval of −0.000166 to +0.000093. The search stopped at the coarse gate. Keep the original LightGBM recipe (depth 6, 31 leaves, minimum 25) as the standalone baseline and as the LightGBM input in `stack_v1`. [Coarse results](../03_Results/metrics/lightgbm_tuning_v1/coarse_summary.csv) · [Fold timings](../03_Results/metrics/lightgbm_tuning_v1/coarse_folds.csv) · [Selection manifest](../03_Results/metrics/lightgbm_tuning_v1/manifest.json)

**Continued coarse search.** Use the depth-4 winner as the starting recipe for a new stack at the user's direction and preserve the original stack for comparison. Replay the winner on all five development folds. Test six more settings: depths 3 and 5 with 7 and 23 maximum leaves respectively, each at minimum leaf sizes of 25 and 75, plus depth 4 and 15 maximum leaves at minimum leaf sizes of 10 and 40. Keep the learning rate, features, and stopping procedure fixed. Replace the depth-4 starting recipe only if the best of the six improves at least four folds and has a paired 95% log-loss interval below zero against depth 4. Then score the selected recipe once on 2025–26 and build the new stack with that LightGBM input.

The continued coarse search selected depth 5, 23 maximum leaves, and 25 minimum shots per leaf. Development CV log loss was 0.206474, beating depth 4 in all five folds (paired 95% interval for the change −0.000266 to −0.000048) and the original depth-6 model in all five folds (−0.000312 to −0.000079). Standalone 2025–26 log loss was 0.212818 versus 0.212808 for depth 6, with a paired 95% interval that includes zero. [Continued coarse results](../03_Results/metrics/lightgbm_coarse_v2/continued_coarse_summary.csv) · [Standalone validation metrics](../03_Results/metrics/lightgbm_coarse_v2/validation_metrics.json)

The new merge replaces only the LightGBM prediction column. The other seven inputs and shot keys match the original merge on both splits. The rebuilt context-aware stack reached **0.212535** log loss on 2025–26. It improved on standalone depth-5 LightGBM by 0.000283 (paired 95% interval for the change −0.000437 to −0.000132). Its difference from the depth-6 stack was −0.000025 (paired 95% interval −0.000184 to +0.000134). Use the rebuilt depth-5 stack as the current version and retain the original stack as a paired comparison. [Paired stack comparison](../03_Results/metrics/stack_lightgbm_coarse_v2/paired_vs_stack_v1.csv) · [Category results](../03_Results/metrics/stack_lightgbm_coarse_v2/category_summary.csv)
