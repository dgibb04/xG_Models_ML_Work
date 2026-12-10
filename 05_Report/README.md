# Report writing guide

Use this folder for the written report and its drafts. The table below identifies the evidence for each section.

| Section | Starting point |
| --- | --- |
| Introduction and related work | [Literature and data sources](../04_Documentation/sources.md) |
| Dataset and features | [Data and features](../04_Documentation/DATA_AND_FEATURES.md), [study splits](../README.md#study-design), and [data audits](../03_Results/README.md#data-audits) |
| Methods | [Validation protocol](../04_Documentation/VALIDATION_PLAN.md#one-protocol-for-model-development) and [stacking design](../04_Documentation/VALIDATION_PLAN.md#stacked-xg-model) |
| Model selection | [2025–26 validation summary](../03_Results/metrics/stack_lightgbm_coarse_v2/validation_summary.csv) and [experiment checklist](../04_Documentation/PROJECT_CHECKLIST.md) |
| Final results | [2026–27 holdout summary](../03_Results/metrics/final_holdout/summary.csv), [paired comparisons](../03_Results/metrics/final_holdout/paired_comparisons.csv), and [shot categories](../03_Results/metrics/final_holdout/segments.csv) |
| Model contributions | [Validation omission results](../03_Results/metrics/stack_lightgbm_coarse_v2/leave_one_out.csv) and [contribution figure](../03_Results/figures/stack_lightgbm_coarse_v2_stack_context_contributions.png) |
| Limitations and next steps | [Data audit findings](../04_Documentation/DATA_AND_FEATURES.md) and [tracking references](../04_Documentation/sources.md#shot-level-tracking-and-pre-shot-context) |

Describe the global stack first, then explain how the context-aware stack varies the model weights with the shot situation. Use 2025–26 to discuss model selection and omission experiments. Use the 2026–27 holdout for final performance claims. Treat subgroup findings as exploratory and give the sample sizes when discussing a specific shot category.

For future work, propose testing what richer pre-shot tracking adds on a new holdout. Examples include cross-slot pass timing, goalie positioning and lateral movement, screens, and defensive pressure. Use the same eligible shot definition and compare with the existing context-aware stack.
