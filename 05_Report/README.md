# IEEE project report

The report is written in LaTeX with the IEEE `IEEEtran` conference class. Keep
the source modular so contributors can work on separate sections and review
each other's changes through GitHub pull requests.

## Build

Install a LaTeX distribution that includes `IEEEtran`, the `cite` package,
`latexmk`, and BibTeX. From the repository root, build the PDF with:

```sh
cd 05_Report
latexmk -pdf -outdir=build main.tex
```

The generated PDF and auxiliary files go in `05_Report/build/`, which is
git-ignored. To remove local build output, run:

```sh
cd 05_Report
latexmk -C -outdir=build main.tex
```

## Collaborating

- Write in the matching file under `sections/`; avoid editing another
  contributor's section at the same time.
- Add citations to `references.bib` and cite them with `\cite{key}`.
- Put report-specific figures in `figures/`. Existing project figures under
  `03_Results/figures/` are also available to `\includegraphics`.
- Commit source files, not generated build output. Use a branch and pull
  request so changes to sections can be reviewed and merged independently.

## Section outline and evidence

| Report section | Source file | Starting point |
| --- | --- | --- |
| Introduction | [sections/01_introduction.tex](sections/01_introduction.tex) | [Study design](../README.md#study-design); [literature and data sources](../04_Documentation/sources.md) |
| Background and related work | [sections/02_background.tex](sections/02_background.tex) | [Literature and data sources](../04_Documentation/sources.md) |
| Data and methods | [sections/03_methods.tex](sections/03_methods.tex) | [Data and features](../04_Documentation/DATA_AND_FEATURES.md); [validation protocol](../04_Documentation/VALIDATION_PLAN.md#one-protocol-for-model-development); [stacking design](../04_Documentation/VALIDATION_PLAN.md#stacked-xg-model) |
| Results | [sections/04_results.tex](sections/04_results.tex) | [2025–26 model-selection results](../03_Results/metrics/stack_lightgbm_coarse_v2/validation_summary.csv); [2026–27 holdout summary](../03_Results/metrics/final_holdout/summary.csv); [paired comparisons](../03_Results/metrics/final_holdout/paired_comparisons.csv); [shot categories](../03_Results/metrics/final_holdout/segments.csv) |
| Discussion and limitations | [sections/05_discussion.tex](sections/05_discussion.tex) | [Data audits](../03_Results/README.md#data-audits); [validation omission results](../03_Results/metrics/stack_lightgbm_coarse_v2/leave_one_out.csv) |
| Conclusion and future work | [sections/06_conclusion.tex](sections/06_conclusion.tex) | [Tracking references](../04_Documentation/sources.md#shot-level-tracking-and-pre-shot-context) |

Describe the global stack first, then explain how the context-aware stack
varies model weights with the shot situation. Use 2025–26 for model selection
and omission experiments; use the 2026–27 holdout for final performance
claims. Treat subgroup findings as exploratory and report sample sizes for
specific shot categories.

Discuss richer pre-shot tracking as future work (for example, cross-slot pass
timing, goalie positioning and lateral movement, screens, and defensive
pressure). Compare on a new holdout with the same eligible-shot definition and
the existing context-aware stack.
