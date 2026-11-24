# Comparing and Combining Machine Learning Models for NHL Expected Goals (xG)

CS4451/9548 Foundations of Machine Learning, Western University. David Gibb, Diya Patel.

An expected goals (xG) model estimates the probability that a shot becomes a goal. We
(1) compare five model families from the course on identical features and splits, and
(2) stack them with public models (MoneyPuck, nhlscraper) into a meta-model and analyze
where the models disagree.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python 01_Code/download_data.py    # downloads MoneyPuck data into 02_Data/raw/moneypuck/
```

In VS Code, select the `.venv` kernel for notebooks.

## Data

Shot data from [MoneyPuck.com](https://moneypuck.com/data.htm), free for non-commercial
use with credit. Data is not committed to Git; run the download script instead.

| Split | Seasons | Use |
| --- | --- | --- |
| Train | 2023-24, 2024-25 | Fit models |
| Validate | 2025-26 | Tune hyperparameters, fit the stacking meta-model |
| Test | 2026-27 to date (frozen snapshot) | Final results only, touched once |
| Spare | 2021-22, 2022-23 | Optional extra training data / season-shift experiment |

MoneyPuck labels seasons by start year (`season == 2025` is 2025-26). The 2026-27 file
updates nightly, so we freeze one snapshot; its date is in `02_Data/raw/moneypuck/SNAPSHOT_DATE.txt`.

## Repo layout

```
01_Code/
  download_data.py   # fetch MoneyPuck data
  01_data_prep/      # load, filter, feature selection, splits
  02_models/         # one notebook per model family
  03_stacking/       # meta-model
  04_analysis/       # disagreement clustering, calibration plots
xg_utils/            # shared code: paths, splits, metrics
02_Data/             # (git-ignored) raw/ and processed/
03_Results/          # predictions/ (git-ignored CSVs), metrics/, figures/
04_Literature/       # sources list
05_Report/           # IEEE report + presentation
```

## Conventions

- Every model saves per-shot predictions to `03_Results/predictions/<model>_<split>.csv`
  with columns `shotID, game_id, season, pred` so the stacking step can join them.
- Evaluate every model with `xg_utils.metrics.evaluate` (AUC, log-loss, Brier).
- Clear notebook outputs before committing.
- In notebooks, make the shared code importable with:
  ```python
  import sys; sys.path.append("../..")   # repo root, from 01_Code/<subfolder>/
  from xg_utils import config, metrics
  ```
