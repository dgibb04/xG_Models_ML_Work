# Comparing NHL expected goals models

CS4451/9548 Foundations of Machine Learning, Western University · David Gibb and Diya Patel

We trained eight models to predict whether an eligible NHL shot attempt becomes a goal. We compared standalone models, global and context-aware stacks, and blends with public benchmarks. The final 2026–27 holdout is complete.

**Start with the [report writing guide](05_Report/README.md).** It maps each report section to the methods, tables, figures, and sources that support it. The [results index](03_Results/README.md) lists the main comparison files.

## Repository map

| Location | Contents |
| --- | --- |
| [01_Code](01_Code/) | Data preparation, [standalone model scripts](01_Code/02_models/README.md), stacking, and analysis |
| `02_Data/` | Local raw and processed data, public benchmark inputs, and run logs |
| [03_Results](03_Results/README.md) | Holdout and validation tables, figures, and experiment records |
| [04_Documentation](04_Documentation/README.md) | Data and features, validation protocol, project checklist, and references |
| [05_Report](05_Report/README.md) | IEEE LaTeX report and evidence by section |
| [xg_utils](xg_utils/) and [tests](tests/) | Shared model and evaluation code, with unit tests |

## Study design

| Split | Purpose | Eligible shots |
| --- | --- | ---: |
| 2023–24 and 2024–25 | Fit preprocessing and base models. Generate out-of-fold predictions for stacking with five game-grouped folds. | 225,258 |
| 2025–26 | Compare candidates, choose the stack, and fit the hockeyR adjustment. | 111,054 |
| 2026–27, November 24 snapshot | Evaluate the locked recipes. | 31,836 |

The context-aware internal stack had the lowest holdout log loss of the three named stacks (**0.218525**). The external and full stacks scored **0.226476** and **0.219118**. The hockeyR-only addition had the lowest observed log loss among all evaluated variants, and its gain over recalibrating the internal stack alone was inconclusive. [Holdout results](03_Results/metrics/final_holdout/summary.csv) · [Paired comparisons](03_Results/metrics/final_holdout/paired_comparisons.csv)

## Reproduce the work

Install [requirements.txt](requirements.txt) in a Python environment and run commands from the repository root. See the [early experiment commands](04_Documentation/BASELINE_EXPERIMENTS.md#reproduce-the-validation-run) for downloading and preparing the historical data, and the [holdout instructions](04_Documentation/VALIDATION_PLAN.md#reproduce-the-final-holdout) for the frozen snapshot and final scorer.

Shot data is provided by MoneyPuck.com for non-commercial use with attribution. Raw and prepared data, per-shot predictions, and checkpoints are local and Git-ignored. [MoneyPuck downloads](https://moneypuck.com/data.htm)
