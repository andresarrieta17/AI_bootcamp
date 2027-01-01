"""How often do the notebook's 95% confidence intervals miss the truth?

Simulates cohorts of 107 patients whose covariates have no effect on survival, so the true C-index
is 0.5 and the true difference between models is 0. Each cohort goes through the notebook's design
(5 x 5 folds, 68 patients fitted per fold). A sound 95% interval misses the truth about 5% of the time.
No patient data is used.

Usage: python check_interval_calibration.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import t as student_t
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

N, N_FIT, N_COHORTS, N_BOOTSTRAP = 107, 68, 600, 400
NAMES = ["Cox, 3 covariates", "Ridge Cox, 40 features", "Difference between them"]


def one_cohort(seed):
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    death, censored = rng.exponential(700, N), rng.uniform(300, 2500, N)
    E, T = death <= censored, np.minimum(death, censored)
    designs = [(rng.normal(size=(N, 3)), 0.0),
               (rng.normal(size=(N, 40)) * np.linspace(3, 0.5, 40), 60.0)]
    W = np.vstack([np.ones(N), rng.multinomial(N, np.full(N, 1 / N), size=N_BOOTSTRAP)])
    later = E[:, None] & (T[:, None] < T[None])
    boot, folds = [[], []], [[], []]
    for repeat in range(5):
        fold, risk = np.zeros(N, int), np.zeros((2, N))
        splitter = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9)))
        for f, (train, test) in enumerate(splitter.split(risk.T, E)):
            fit = rng.permutation(train)[:N_FIT]
            fold[test] = f
            for k, (X, alpha) in enumerate(designs):
                model = CoxPHSurvivalAnalysis(alpha=alpha).fit(X[fit], Surv.from_arrays(E[fit], T[fit]))
                risk[k, test] = model.predict(X[test])
        pairs = ((fold[:, None] == fold[None]) & later).astype(float)
        for k in (0, 1):
            good = pairs * (risk[k][:, None] > risk[k][None])
            boot[k].append(((W @ good) * W).sum(1) / ((W @ pairs) * W).sum(1))
            folds[k] += [good[fold == f].sum() / pairs[fold == f].sum() for f in range(5)]
    boot, folds = np.mean(boot, axis=1), np.array(folds)
    out = []
    for b, c, truth in [(boot[0], folds[0], 0.5), (boot[1], folds[1], 0.5), (boot[1] - boot[0], folds[1] - folds[0], 0.0)]:
        low, high = np.percentile(b[1:], [2.5, 97.5])
        half = student_t.ppf(0.975, 24) * c.std(ddof=1) * np.sqrt(1 / 25 + 0.25)
        out.append([not low <= truth <= high, high - low, abs(c.mean() - truth) > half, 2 * half])
    return out


if __name__ == "__main__":
    with Pool(4) as pool:
        result = np.array(pool.map(one_cohort, range(N_COHORTS), chunksize=10), dtype=float)
    print(f"{N_COHORTS} simulated cohorts with no signal; a 95% interval should miss the truth 5% of the time")
    for name, (boot_miss, boot_width, corr_miss, corr_width) in zip(NAMES, result.mean(axis=0)):
        print(f"{name}: bootstrap misses {boot_miss:.1%} (width {boot_width:.2f}), "
              f"corrected misses {corr_miss:.1%} (width {corr_width:.2f})")
