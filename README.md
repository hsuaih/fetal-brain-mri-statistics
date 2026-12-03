# Fetal Brain MRI Statistics

Python scripts for four analyses of fetal brain MRI structural features at 24–38 completed gestational weeks.

| Script | Analysis and outputs |
| --- | --- |
| run_table9_main_effect.py | Group main effects from nested ANCOVA models with linear and quadratic gestational age and sex. Outputs adjusted means, partial eta squared, BH-adjusted p-values, and violin plots with sex-adjusted LOWESS curves. |
| run_table9_interaction_effect.py | Joint group-by-gestational-age interaction test with sex adjustment. Outputs BH-adjusted p-values and fitted curves with pointwise 95% confidence bands. |
| run_table9_two_week_windows.py | Within-window ANCOVA with age and sex adjustment, Holm-adjusted pairwise contrasts, sample counts, and the earliest qualifying window. The final window spans weeks 36–38. |
| run_table9_window_roc_youden.py | Exploratory single-feature ROC analyses by window. Outputs AUC, Youden cutoffs, peak windows, and ROC plots. Direction, window, and cutoff are selected within the same cohort. |
| plot_table9_trajectories.py | Shared plotting functions used by the four entry points. |

## Run the analyses

Use Python 3.12 and install the dependencies with:

```sh
python -m pip install -r requirements.txt
```

Supply an authorised analysis CSV with the original feature headers and column order. Required fields include a unique pseudonymous subject key (subject), gestational age in completed weeks (GA_weeks), sex (男 or 女), and group (label, one of SGA, AGA, or LGA). The expected schema contains 112 segmentation fields, 21 cortical features, three gyrification indices, and the folding-index field fi_derived. The scripts read these fields and do not need source-image paths or patient identifiers.

Put your input CSV and the outputs in directories of your choice. Replace the example input filename below with your local CSV. Run the window analysis before the ROC analysis.

```sh
python run_table9_main_effect.py --input cohort.csv --output results/main_effect.csv
python run_table9_interaction_effect.py --input cohort.csv --output results/interaction_effect.csv
python run_table9_two_week_windows.py --input cohort.csv --outdir results/two_week_windows
python run_table9_window_roc_youden.py --input cohort.csv --outdir results/window_roc_youden --earliest results/two_week_windows/earliest_significant_windows.csv
```

## Scope

This release contains the four statistical analyses and their plots. Study data, generated results, image-processing workflows, and manuscript-specific normative models are outside its scope. Birth-weight z-scores and centiles were obtained with the INTERGROWTH-21st tool before these scripts were run. The scripts use the group labels already present in the input. See [the INTERGROWTH-21st newborn standards](https://pubmed.ncbi.nlm.nih.gov/25209487/) for the reference standard.
