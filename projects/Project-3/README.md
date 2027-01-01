# DNA methylation and survival in IDH-wildtype glioblastoma

**Question:** in newly diagnosed IDH-wildtype glioblastoma, does genome-wide tumor DNA methylation predict overall survival better than age, performance status and MGMT status?

**Answer: no, not in this cohort.** Neither methylation model beat the clinical baseline, and neither could be told apart from chance. With 106 patients, a modest effect could have been missed.

## Results

Out-of-fold performance from 5-fold cross-validation repeated 5 times. Brackets show corrected 95% confidence intervals.

| Model | C-index | SD across folds | Integrated Brier score | AUC at 1 year | AUC at 2 years |
|---|---|---|---|---|---|
| DeepSurv, methylation | 0.509 (0.414 to 0.604) | 0.085 | 0.214 (0.181 to 0.247) | 0.460 (0.269 to 0.650) | 0.547 (0.316 to 0.777) |
| Elastic-net Cox, methylation | 0.530 (0.449 to 0.610) | 0.073 | 0.200 (0.181 to 0.219) | 0.514 (0.323 to 0.704) | 0.604 (0.447 to 0.761) |
| Cox, clinical covariates | 0.617 (0.475 to 0.760) | 0.128 | 0.193 (0.151 to 0.235) | 0.700 (0.489 to 0.910) | 0.619 (0.375 to 0.862) |
| Kaplan-Meier, no covariates | n/a | n/a | 0.197 (0.176 to 0.218) | n/a | n/a |

A C-index or AUC of 0.5 is a coin flip. Lower Brier scores are better.

| Comparison with the clinical model | C-index difference | Corrected 95% CI | Bootstrap 95% CI |
|---|---|---|---|
| DeepSurv | -0.109 | -0.272 to 0.055 | -0.201 to -0.007 |
| Elastic-net Cox | -0.088 | -0.273 to 0.098 | -0.182 to 0.012 |

- No model clearly predicted survival better than a Kaplan-Meier curve that ignores every covariate.
- The clinical model scored highest, but its own interval also includes 0.5.

**Which interval to use.** The notebook reports two. The bootstrap over pooled out-of-fold predictions is too narrow: in simulated cohorts with no signal it missed the truth 14% to 16% of the time instead of 5%. The Nadeau-Bengio corrected interval missed 4% to 5% of the time, so conclusions rest on it. The corrected C-index intervals are 0.16 to 0.29 wide, so differences smaller than that cannot be resolved here.

## Cohort

| | |
|---|---|
| Patients | 106 |
| Deaths | 70 |
| Median overall survival (Kaplan-Meier) | 523 days |
| Median follow-up (reverse Kaplan-Meier) | 1,224 days |
| Median age (interquartile range) | 64 years (55 to 70) |
| Median Karnofsky performance status (range) | 90 (40 to 100) |
| MGMT methylated / partial / unmethylated / unknown | 31 / 8 / 65 / 2 |
| Treated with PD-1 blockade, yes / no | 24 / 82 |

Of 109 arrays (Illumina EPIC v1), two were dropped because the clinical sheet holds no survival or clinical data for them, and one for poor detection. No two arrays shared a genotype. Filtering reduced 866,238 probes to 665,532; `qc_summary.csv` lists every step.

## Methods in brief

- Each outer test fold is scored once and never used for a fitting decision. Folds are stratified on death.
- Within each training fold, 20% of patients are set aside for DeepSurv's early stopping. All three models are fitted on the other 80%.
- The variance filter (20,000 most variable probes), scaling and PCA (95% of variance) are fitted on that 80% only.
- The elastic-net penalty is chosen by cross-validation inside the same 80%.
- DeepSurv keeps the original settings. No hyperparameter was tuned.

## What changed from the first version

The first version reported a C-index of 0.716. That number should not be used.

| Problem | Effect |
|---|---|
| Early stopping used the test patients | The C-index was optimistic |
| One 70/30 split with no random seed | 0.716 was one lucky draw. Over 20 seeds the same analysis averages 0.603, ranging from 0.419 to 0.742, and 20% of seeds reach 0.716 |
| Survival times were z-scored but evaluated in days | The Brier scores were meaningless: 0.916 at 180 days, against 0.006 once fixed. The C-index did not change, because it depends only on the order of survival times |
| No baseline model | There was no way to see that clinical covariates did at least as well |

The variational autoencoder section was removed. Its reconstruction error was 1.03 on standardized input, so it had learned nothing beyond the mean.

## How to run

The IDAT files and clinical sheet are patient-level data held under institutional agreement and are not in this repository. Keep them, and everything the preprocessing writes except `qc_summary.csv`, out of git.

**1. Preprocessing (R).** Needs `minfi`, `tidyverse`, `data.table`, `rmarkdown`, `IlluminaHumanMethylationEPICmanifest` and `IlluminaHumanMethylationEPICanno.ilm10b4.hg19`. Tested with R 4.3.0 and minfi 1.48.0. Download the cross-reactive probe list, Additional file 1 of [Pidsley et al. 2016](https://doi.org/10.1186/s13059-016-1066-1), then run:

```r
rmarkdown::render(
  "DNA_methylation_analysis_for_Bvalues_extraction.Rmd",
  params = list(
    idat_dir           = "/path/to/idats",
    clinical_csv       = "/path/to/inputSheet_new_dx_GBM.csv",
    cross_reactive_csv = "/path/to/13059_2016_1066_MOESM1_ESM.csv",
    output_dir         = "/path/to/output"
  ),
  output_dir = "/path/to/output"
)
```

**2. Survival models (Python 3.12).**

```bash
pip install -r requirements.txt
PROJECT3_DATA=/path/to/output python -m nbconvert --to notebook --execute --inplace Neural_networks_DeepSurv.ipynb
```

## Limitations

- **Prognostic only.** These models ask who lives longer, not who benefits from a treatment. Showing that a methylation score predicts benefit from treatment would require treated and untreated groups, ideally randomized, and a test of the treatment-by-score interaction.
- **Not a treatment comparison.** The cohort has no randomized control group. It includes 24 patients treated with PD-1 blockade and 82 who were not, and all 106 were analyzed together. Treatment was not used in any model, and no treatment effect or treatment-by-score interaction was tested.
- **Small sample.** With 70 deaths, the intervals are wide. The result does not show that methylation carries no prognostic information.
- **No external validation.** All estimates come from internal cross-validation.
- **Sample quality.** 124,016 probes (14%) failed detection in more than 5% of samples.
- **Shared filtering step.** The detection filter used all 106 samples before cross-validation. It did not use survival.
- **Unmodeled factors.** Extent of resection, treatment, tumor purity and array batch were not modeled.
- **Clinical coding.** Partial MGMT methylation was counted as methylated, and two unknown values were filled with the training fold's most common value.

## Where each number comes from

All runs were on 31 December 2026.

| Numbers | Source |
|---|---|
| Results, comparisons and cohort tables | Saved outputs of `Neural_networks_DeepSurv.ipynb`, run top to bottom. A second run gave identical output |
| Array and probe counts | `qc_summary.csv`, written by the Rmd run that produced the notebook's input |
| 0.603, 0.419 to 0.742, 20%, and both Brier scores | `reproduce_original_analysis.py`, on data rebuilt with the original Rmd (commit `0bf9481`) |
| Interval error rates | `check_interval_calibration.py`, on simulated data |
| 0.716 and the 1.03 reconstruction error | Saved outputs of the first version of the notebook (commit `0bf9481`) |
