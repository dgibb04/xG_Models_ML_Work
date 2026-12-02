# Comparing NHL expected goals models

CS4451/9548 Foundations of Machine Learning, Western University. David Gibb and Diya Patel.

Expected goals (xG) is the probability that an unblocked shot attempt becomes a goal. We compare five course model families on the same eligible shots, then plan to combine their predictions and study where they disagree.

## Current stage

The active validation comparison covers the three baselines and the initial RBF SVM. We’ll review the SVM before starting the next model. The project checklist tracks completed work, owners, and the shared data and EDA checks. [Project checklist](PROJECT_CHECKLIST.md)

## Reproduce the validation run

Run these commands from the repository root with Python 3.11 or newer in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 01_Code/download_data.py
.\.venv\Scripts\python.exe 01_Code/01_data_prep/prepare_data.py
.\.venv\Scripts\python.exe 01_Code/02_models/train_models.py
.\.venv\Scripts\python.exe 01_Code/02_models/tune_svm.py
.\.venv\Scripts\python.exe 01_Code/04_analysis/compare_models.py
```

On macOS or Linux, use .venv/bin/python in place of the Windows venv interpreter. If the download fails, get **Recent Seasons (2021–2025)** from the source page and place shots_2021-2025.zip or the extracted shots_2021-2025.csv in 02_Data/raw/moneypuck/. The preparation script records the input filename and SHA-256 in 02_Data/processed/feature_manifest.json. The reported run used shots_2021-2025.zip with SHA-256 a0f0a3c1b313b21a346731ae4b794bdd8582248fb3b9412e17b8d5f299744711.

Shot data is provided by MoneyPuck.com for non-commercial use with attribution. Keep raw shots, processed shots, and per-shot predictions out of Git. [MoneyPuck downloads](https://moneypuck.com/data.htm) · [Shot data dictionary](https://peter-tanner.com/moneypuck/downloads/MoneyPuck_Shot_Data_Dictionary.csv)

## Seasons and eligible shots

| Split | NHL seasons | Usage | Eligible shots | Goal rate |
| --- | --- | --- | ---: | ---: |
| Train | 2023–24 and 2024–25 | Fit models and preprocessing | 225,258 | 6.67% |
| Validation | 2025–26 | Select hyperparameters and compare candidate models | 111,054 | 6.85% |
| Final holdout | Frozen 2026–27 snapshot from November 24, 2026 | Final evaluation | Pending | Pending |
| Spare | 2021–22 and 2022–23 | Optional season-shift or training experiment | — | — |

MoneyPuck uses the start year as the season label. We keep regular-season SHOT, MISS, and GOAL rows with a goalie in the defending net. Any eligible 3-on-3 overtime shots stay in the sample.

## Features and checks

- **Geometry** uses distance in feet and absolute shot angle from the center line. The full feature set also uses signed lateral position and the adjusted x-coordinate. Distance and angle agree with the coordinates relative to the net at (89, 0) on all 336,312 retained shots.
- **Game state** uses pre-shot goal differential and both skater counts from the shooting team’s perspective, plus period. The audit groups skater counts into even, advantage, and disadvantage and crosses them with tied, leading, and trailing score bands. Skater advantage can include an extra attacker. Validation had 18,492 advantage attempts with a 9.51% goal rate, compared with 90,074 even-strength attempts at 6.30%.
- **Shot context** uses shot type, previous event type, time, distance and speed since the previous event, rebound, rush, off-wing, and shooter shift time. The preparation code fits one-hot categories on training only and maps missing or unseen values to UNKNOWN. It maps 1,982 training and 1,163 validation shot types to UNKNOWN because the source had no shot type recorded.
- **Audit exceptions** include 27 score transitions after non-goal rows across train and validation. Every recorded goal with a following shot reconciled with its next pre-shot score. The training sample retains two rows with seven skaters on one side. The numeric audit also reports long shift times. We keep the delivered state values for these rows.
- **Leakage control** uses an explicit feature list. Shot and game identifiers, the goal label, and MoneyPuck’s xGoal travel as metadata. The current outcome, post-shot fields, and external predictions stay outside the base-model feature matrix. MoneyPuck trained its published xG model on 2023–24 through 2025–26, so we reserve the external comparison for the final holdout. [MoneyPuck model methodology](https://moneypuck.com/about.htm)

## Browse the results

| File | What to look for |
| --- | --- |
| [data_audit.csv](03_Results/metrics/data_audit.csv) | Filter counts, goal rates, and feature checks |
| [state_audit.csv](03_Results/metrics/state_audit.csv) | Shot counts and goal rates by score, skaters, period, rebound, rush, and combined manpower and score |
| [numeric_audit.csv](03_Results/metrics/numeric_audit.csv) | Minimum, median, 99th percentile, and maximum for each numeric feature |
| [validation_comparison.csv](03_Results/metrics/validation_comparison.csv) | ROC AUC, log loss, Brier score, and predicted-to-observed goals for the active models |
| [validation_by_state.csv](03_Results/metrics/validation_by_state.csv) | The same metrics within the validation state groups |
| [ROC curves](03_Results/figures/validation_roc.png) | How well each model ranks goals above non-goals across thresholds |
| [Calibration curves](03_Results/figures/validation_calibration.png) and [location heatmaps](03_Results/figures/validation_location.png) | Reliability across probability bins and observed versus predicted rates by shot location |

Validation log loss selects each baseline’s settings. The comparison covers L2 logistic regression with two geometry features, L2 logistic regression with all features, and Gaussian Naive Bayes. Validation scores reflect model selection on that season.

### Baseline tuning decisions

Both logistic models used the same four decade-spaced `C` values, from strong shrinkage at `0.001` through the library default of `1`. We held L2 and train-fitted scaling fixed so the comparison isolates the change in feature set under the same tuning protocol. The geometry model finished at the strongest tested setting. The full model had virtually identical log loss at `0.1` and `1`, a difference of about 0.000003. We kept the best tested settings under the agreed baseline tuning scope. [Logistic regression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

The Gaussian Naive Bayes grid varied the variance floor over several orders of magnitude to see how sensitive its probabilities were to small estimated variances, which can occur for one-hot indicators. We used empirical training priors and raw probabilities to keep it a baseline for the Gaussian conditional-independence model. The best tried value, `10`, was the upper edge of the grid and far above the library default of `1e-9`. Treat it as the strongest tested smoothing setting, with the range chosen for this exploratory run. [Gaussian Naive Bayes documentation](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html) · [Niculescu-Mizil and Caruana on probability calibration](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)

| Baseline | Values tested | Selected | ROC AUC | Log loss | Brier | xG per goal |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Distance and angle logistic | `C = 0.001, 0.01, 0.1, 1` | `C = 0.001` | 0.7090 | 0.2325 | 0.06181 | 1.027 |
| Full-feature logistic | `C = 0.001, 0.01, 0.1, 1` | `C = 0.1` | 0.7438 | 0.2260 | 0.06097 | 1.084 |
| Gaussian Naive Bayes | `var_smoothing = 0.0001, 0.01, 0.1, 1, 10` | `var_smoothing = 10` | 0.6870 | 0.2582 | 0.06453 | 0.492 |

All rows use the same 111,054 validation shots. The full-feature logistic model lowered log loss by 0.00649 relative to geometry alone and serves as the benchmark for models using all features. Gaussian Naive Bayes predicted about half the observed goals and had higher log loss than a constant prediction at the training goal rate (0.2498). These are validation results. Final holdout scoring is pending.

The [baseline tuning plots](03_Results/figures/baseline_tuning.png) show validation log loss at each tested setting. Rebuild the figure from the trial CSVs with `python 01_Code/04_analysis/plot_baseline_tuning.py`.

See the trial summaries for [geometry logistic](03_Results/metrics/logistic_geometry_val_trials.csv), [full-feature logistic](03_Results/metrics/logistic_val_trials.csv), and [Gaussian Naive Bayes](03_Results/metrics/gaussian_nb_val_trials.csv). To regenerate their per-shot validation predictions, pass `--models logistic_geometry logistic gaussian_nb` to `train_models.py`.

#### Geometry logistic follow-up

We compared L1 and L2 at `C = 0.0005, 0.00075, 0.001, 0.0015` because the original L2 winner sat at the edge of its grid. All eight candidates used the same two features, training split, scaler, and SAGA solver. The comparison uses 5,000 paired bootstrap samples of whole validation games to estimate 95% intervals for the change in per-shot log loss relative to L2 at `C=0.001`.

L2 at `C=0.001` again had the lowest log loss (0.232488). The neighboring L2 values had nearly identical scores. The best L1 candidate was `C=0.0015`, with log loss of 0.232531 and an estimated difference of +0.000042 (95% interval −0.000003 to +0.000085). This experiment supports keeping the existing geometry baseline for validation. Its results apply to the values tested.

Run `python 01_Code/02_models/tune_geometry_regularization.py` to regenerate the [trial metrics](03_Results/metrics/geometry_regularization_trials.csv), the [regularization plots](03_Results/figures/geometry_regularization.png), and the git-ignored `03_Results/predictions/geometry_regularization_trials.csv` with all eight per-shot prediction columns.

### RBF SVM with Platt calibration

The RBF kernel lets the SVM learn nonlinear combinations of the same inputs used by full-feature logistic regression. We cross `C = 0.25, 1, 4` with gamma multipliers of `0.25, 1, 4` around the library's training-derived `scale` setting. Smaller `C` allows more margin violations. Larger gamma makes the kernel more local. The multiplicative grid and standardization follow the approach of Hsu, Chang, and Lin. We chose the specific values for this initial search and select by validation log loss. [Cortes and Vapnik, Support-Vector Networks](https://doi.org/10.1007/BF00994018) · [Hsu, Chang, and Lin, A Practical Guide to Support Vector Classification](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf)

All nine candidates share 20,000 equally weighted fitting shots and 5,000 calibration shots from disjoint training games. Sampling is stratified within each pool, and standardization uses the fitting sample only. Platt calibration fits a sigmoid to the SVM scores from the calibration sample. The evaluation uses the full 2025–26 validation season. The benchmark uses all available training shots, so the comparison also reflects the SVM's computational training limit. [Platt, Probabilistic Outputs for Support Vector Machines](https://home.cs.colorado.edu/~mozer/Teaching/syllabi/6622/papers/Platt1999.pdf) · [Scikit-learn SVC computational notes](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) · [Macdonald, Lennon, and Sturdivant, Evaluating NHL Goalies, Skaters, and Teams Using Weighted Shots](https://arxiv.org/abs/1205.1746)

The best tested candidate used `C=4` and `gamma=0.125` (four times the training-derived scale). It scored 0.2453 log loss and 0.6110 ROC AUC, compared with 0.2260 and 0.7438 for full-feature logistic. The log-loss gap was +0.0193 per shot (paired 95% interval +0.0180 to +0.0206). The selected SVM predicted 1.007 goals per observed goal in aggregate. Its AUC shows that it ranked individual shots less effectively than the logistic benchmark. The selected settings sit at the upper edge of both tested ranges.

Run `python 01_Code/02_models/tune_svm.py` after training the baselines to regenerate the [nine trial metrics](03_Results/metrics/svm_val_trials.csv), the [tuning heatmap](03_Results/figures/svm_tuning.png), and the local per-shot predictions. Then run `python 01_Code/04_analysis/compare_models.py` to include the selected SVM in the comparison. The trial CSV reports the log-loss gap against full-feature logistic and an exploratory 95% interval from 5,000 paired resamples of whole validation games.

The planned follow-up compares matched-sample logistic, linear SVM, and degree-2 polynomial SVM against the existing RBF result. A larger linear SVM run is an option if the matched results justify it. [SVM follow-up checklist](PROJECT_CHECKLIST.md#remaining-work-and-owners)

## Work independently

- David owns the logistic baselines, SVM follow-up, and planned MLP. Diya owns Gaussian Naive Bayes and the planned tree ensembles. Run `train_models.py --help` to see the active baseline names.
- Use `load_model_split` and `load_feature_columns` in `xg_utils/data.py` to read the prepared splits and full feature list. The model families share the filters and EDA from `prepare_data.py`. Fit any model-specific scaler or transformer on the training rows it receives.
- Write 03_Results/predictions/<model>_val.csv with shotID, game_id, season, pred. Emit one probability per validation shot. Use a distinct model name for an experiment. The comparison script checks exact key coverage and includes all local *_val.csv files, so both teammates can regenerate the aggregate after combining their work.
- Share code, per-model trial summaries, and agreed comparison figures. Record feature or split changes in this README and rerun affected models before comparing scores. Clear notebook outputs before committing any notebooks.

## Final holdout and stacking

When the team is ready for final evaluation, obtain the same November 24 snapshot described in the guide, which lists 32,107 raw shots. Put shots_2026.csv or shots_2026.zip in 02_Data/raw/moneypuck/ and record 2026-11-24 in SNAPSHOT_DATE.txt. Run prepare_data.py --test to apply the training vocabulary and record the snapshot checksum. The ordinary preparation and model commands use historical data only. Final scoring and stacking are pending. Save per-shot test predictions with the same join keys used on validation.

For stacking, use out-of-fold base predictions or a dedicated training split for the stacker where practical. Report any validation reuse for model selection and stacker fitting. Start with average and logistic stacks, compare against MoneyPuck on the final holdout, and use disagreement analysis to identify shot types where models differ.

The lecture references are L4–L5 for validation and logistic regression, L6 for Naive Bayes, L7–L8 for SVM and kernels, L9 for ensembles, L12–L14 for the MLP and regularization, and L10–L11 for planned disagreement analysis. See [literature sources](04_Literature/sources.md) for the xG background.
