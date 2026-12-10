# Model scripts

For report writing, start with the [results index](../../03_Results/README.md). To trace how a result was produced, use the folders below.

| Folder | Use |
| --- | --- |
| [scoring](scoring/) | Fit and score the locked models on 2025–26. [Stage 5](scoring/score_stage5.py) covers XGBoost and the three SVMs. The MLP and random forest have their own scorers. |
| [development](development/) | Run [game-grouped cross-validation](development/cross_validate.py), replay the full-data linear SVM checks, or generate search plans. |
| [baselines](baselines/) | Fit the logistic and Gaussian Naive Bayes baselines and reproduce the geometry regularization study. The final holdout runner also uses the logistic fitting function here. |
| [svm_experiments](svm_experiments/) | Reproduce the initial SVM grid, follow-up probes, and generalization diagnostics. |

The final 2026–27 comparison is run from [run_final_holdout.py](../03_stacking/run_final_holdout.py). It uses the locked model recipes from this folder and applies the frozen stacks. See the [validation plan](../../04_Documentation/VALIDATION_PLAN.md#reproduce-the-final-holdout) for the inputs and command.
