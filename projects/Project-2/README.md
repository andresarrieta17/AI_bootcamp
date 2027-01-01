# Predicting HIV progression in the ACTG 175 trial

**Question:** can machine learning predict who will progress, and when, better than a simple Cox regression?

**Answer: no, not in this dataset.** None of the seven other models beat Cox regression, either with baseline information alone or after adding the week-20 CD4 count. Two other linear models matched it. The tree-based models and nearest neighbors scored lower, though not always by a clear margin.

## Results

Out-of-fold performance from 5-fold cross-validation repeated 5 times. Brackets show corrected 95% confidence intervals. A C-index of 0.5 is a coin flip. A lower Brier score is better.

**Primary analysis:** eight baseline predictors, time counted from day 0 (2,139 patients, 521 events).

| Model | C-index | Difference from Cox | Integrated Brier score |
|---|---|---|---|
| **Cox regression** | **0.690 (0.666 to 0.715)** | reference | 0.091 |
| Linear survival SVM | 0.691 (0.666 to 0.716) | 0.001 (-0.002 to 0.004) | n/a |
| Discrete-time logistic | 0.691 (0.666 to 0.715) | 0.000 (-0.000 to 0.001) | 0.091 |
| Gradient boosting | 0.679 (0.656 to 0.703) | -0.011 (-0.021 to -0.000) | 0.091 |
| XGBoost Cox | 0.671 (0.648 to 0.694) | -0.019 (-0.030 to -0.008) | 0.092 |
| Extra survival trees | 0.671 (0.645 to 0.698) | -0.019 (-0.035 to -0.004) | 0.093 |
| Random survival forest | 0.667 (0.641 to 0.693) | -0.023 (-0.034 to -0.013) | 0.093 |
| Nearest neighbors | 0.653 (0.630 to 0.676) | -0.037 (-0.050 to -0.024) | 0.095 |
| Kaplan-Meier, no predictors | n/a | n/a | 0.100 |

**Secondary analysis:** patients still event-free and followed after day 175, time counted from that day, with the week-20 CD4 count added (2,090 patients, 490 events).

| Model | C-index | Difference from Cox | Integrated Brier score |
|---|---|---|---|
| **Cox regression** | **0.744 (0.719 to 0.770)** | reference | 0.090 |
| Discrete-time logistic | 0.744 (0.719 to 0.770) | -0.000 (-0.001 to 0.001) | 0.090 |
| Linear survival SVM | 0.744 (0.718 to 0.769) | -0.001 (-0.004 to 0.003) | n/a |
| Gradient boosting | 0.738 (0.710 to 0.765) | -0.007 (-0.019 to 0.006) | 0.092 |
| Extra survival trees | 0.730 (0.705 to 0.755) | -0.014 (-0.030 to 0.001) | 0.093 |
| XGBoost Cox | 0.729 (0.703 to 0.755) | -0.016 (-0.026 to -0.005) | 0.092 |
| Random survival forest | 0.727 (0.702 to 0.753) | -0.017 (-0.030 to -0.004) | 0.091 |
| Nearest neighbors | 0.697 (0.667 to 0.728) | -0.047 (-0.070 to -0.025) | 0.098 |
| Kaplan-Meier, no predictors | n/a | n/a | 0.106 |

- **The week-20 CD4 count helps.** In the same patients and folds, it raised the Cox C-index by 0.062 (0.037 to 0.087).
- **The models add a modest amount.** All seven that give event-free survival curves had a lower Brier score than a Kaplan-Meier curve that ignores every predictor, but by 0.017 at most.

## Endpoint

An event is the first of a CD4 decline of at least 50%, progression to AIDS, or death. The outcome is therefore **event-free survival**, not overall survival. This is the trial's primary endpoint (Hammer et al. 1996) and matches the [R documentation of the same data](https://search.r-project.org/CRAN/refmans/speff2trial/html/ACTG175.html). The UCI page describes the outcome as death, which is not correct.

## What changed from the first version

| Problem | Effect |
|---|---|
| Predictors measured after day 0: CD4 count at 20 ± 5 weeks, and stopping treatment before 96 ± 5 weeks | Inflated scores. With these predictors, Cox scores 0.764 instead of 0.690 |
| Reversed sign for gradient boosting | Reported 0.2524; the correct value for that model was 0.7476 |
| XGBoost treated censored patients as events and stopped early on the test fold | Reported 0.685. The same model scores 0.720 with both fixed |
| Discrete-time model split by row, not by patient | 99.8% of test patients were also in training. Its 97.3% accuracy came from never predicting an event |
| Unscaled predictors in the kernel SVM and nearest neighbors | The SVM saw almost every pair of patients as unrelated, so its 0.517 was a failed fit |
| Nearest neighbors ranked patients by a median that was never reached for 81% of them | Most patients had the same score |
| Table typed by hand, mixing a ROC AUC with C-indices, single splits with five folds, and six predictors with nine | The models could not be compared |
| No Cox baseline and no confidence intervals | There was no way to see that the simplest model did as well |
| Patient clusters built partly from week-20 counts, then compared from day 0 | Clusters now use baseline variables only. They overlap heavily (silhouette 0.18) and their curves are shown as description only |

## Methods in brief

- **Predictors:** baseline CD4 and CD8 counts, treatment group (zidovudine only or other), age, days of prior antiretroviral therapy, symptoms, history of injection drug use, and Karnofsky score.
- **Validation:** every model uses the same 25 folds, split by patient and stratified on the event. Scaling is fitted on the training fold only.
- **Settings:** nothing was tuned. Both forests and gradient boosting keep the first version's settings. The SVM is now linear, nearest neighbors uses 41 neighbors and a cumulative-hazard score, and the discrete-time model has a term for each 100-day interval. XGBoost uses the gradient boosting settings, because its original settings overfit: they give 0.644 in the primary analysis and 0.704 in the secondary one. Both versions had been seen in a single five-fold run before this choice was made.
- **Intervals:** Nadeau-Bengio corrected, as in [Project-3](../Project-3/). They are not adjusted for comparing seven models.

## Limitations

- **Prognostic only.** The models rank patients by risk. Treatment group is one of the predictors, but nothing here estimates a treatment effect, and the models are not meant for clinical use.
- **Untuned models.** The tree-based models might do better with tuning. The result is that they did not beat Cox at these settings.
- **Predictors were not fully chosen in advance.** The eight come from the first version's list, which was picked after looking at all patients. The effect looks small: Cox scores 0.684 with 16 baseline variables.
- **The week-20 CD4 count overlaps with the endpoint**, even in the secondary analysis. In 33 of those patients it was already at most half the baseline value. Without them, Cox scores 0.740 and still no model beats it.
- **Missing patients.** The trial randomized 2,467 patients and the dataset holds 2,139. Neither source explains the difference. Every patient in the dataset has a week-20 CD4 count, so patients without one may have been left out.
- **No external validation.** All estimates come from internal cross-validation.
- **Older treatments.** The trial was published in 1996 and tested one or two drugs at a time. The results may not apply to people on current therapy.

## How to run

The data file is included. Tested with Python 3.12 on macOS, where XGBoost may also need `brew install libomp`.

```bash
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace ML_model_AIDS.ipynb
python -m nbconvert --to notebook --execute --inplace AIDS_dataset.ipynb
python check_first_version.py
```

The main notebook takes about two minutes on a 10-core laptop.

## Where each number comes from

All runs were on 1 January 2027.

| Numbers | Source |
|---|---|
| Results, patient counts, 0.764, 0.644, 0.704, 0.684 and 0.740 | Saved outputs of `ML_model_AIDS.ipynb`, run top to bottom. A second run gave identical output |
| Silhouette | Saved outputs of `AIDS_dataset.ipynb` |
| 0.2524, 0.7476, 0.685, 0.720, 99.8%, 97.3% and 81% | `check_first_version_output.txt`, written by `check_first_version.py` |
| 0.517 | Saved output of the first version of the notebook (commit `95965d0`) |
| 2,467 patients randomized | Abstract of Hammer et al. 1996 |

## References

- **Trial:** Hammer SM, Katzenstein DA, Hughes MD, et al. A trial comparing nucleoside monotherapy with combination therapy in HIV-infected adults with CD4 cell counts from 200 to 500 per cubic millimeter. *N Engl J Med* 1996;335:1081-1090. [doi:10.1056/NEJM199610103351501](https://doi.org/10.1056/NEJM199610103351501)
- **Dataset:** Hammer S, Katzenstein D, Hughes M, et al. AIDS Clinical Trials Group Study 175. UCI Machine Learning Repository, 1996. [doi:10.24432/C5ZG8F](https://doi.org/10.24432/C5ZG8F)
- **Corrected interval:** Nadeau C, Bengio Y. Inference for the generalization error. *Machine Learning* 2003;52:239-281.
