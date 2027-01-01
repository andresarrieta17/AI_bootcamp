"""Measure the errors in the first version of ML_model_AIDS.ipynb (commit 95965d0).

Each block repeats what the first version did, on the same splits, and prints how large the problem was.
Nothing here is used by the corrected analysis. The saved output is check_first_version_output.txt.
"""
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, pairwise_distances, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

NINE = ["cd420", "treat", "age", "cd80", "preanti", "symptom", "drugs", "karnof", "offtrt"]
SIX = NINE[:6]

data = pd.read_csv("aids_clinical_trials.csv")
t, e = data.time.to_numpy(float), data.cid.to_numpy()
y = Surv.from_arrays(e == 1, t)
folds = list(KFold(5, shuffle=True, random_state=42).split(data))


def c_index(test, risk):
    return concordance_index_censored(e[test] == 1, t[test], risk)[0]


print("1. Gradient boosting: reversed sign (mean of 5 folds)")
X = data[SIX].to_numpy(float)
risks = [(b, GradientBoostingSurvivalAnalysis(random_state=42).fit(X[a], y[a]).predict(X[b])) for a, b in folds]
print(f"   as written {np.mean([c_index(b, -r) for b, r in risks]):.4f}, sign corrected {np.mean([c_index(b, r) for b, r in risks]):.4f}")

print("2. XGBoost: censored patients coded as events, early stopping on the test fold (mean of 5 folds)")
X = data[NINE].to_numpy(float)
params = {"objective": "survival:cox", "eval_metric": "cox-nloglik", "seed": 42, "nthread": 1}
signed = np.where(e == 1, t, -t)


def boost(fit, stop, label, weight=None):
    matrix = lambda i: xgb.DMatrix(X[i], label=label[i], weight=None if weight is None else weight[i])
    return xgb.train(params, matrix(fit), 100, evals=[(matrix(stop), "stop")], early_stopping_rounds=10, verbose_eval=False)


written, labels, inner = [], [], []
for a, b in folds:
    test = xgb.DMatrix(X[b])
    written.append(c_index(b, boost(a, b, t, e.astype(float)).predict(test)))
    labels.append(c_index(b, boost(a, b, signed).predict(test)))
    fit, stop = train_test_split(a, test_size=0.2, stratify=e[a], random_state=42)
    model = boost(fit, stop, signed)
    inner.append(c_index(b, model.predict(test, iteration_range=(0, model.best_iteration + 1))))
print(f"   as written {np.mean(written):.3f}, labels corrected {np.mean(labels):.3f}, early stopping also moved off the test fold {np.mean(inner):.3f}")

print("3. Discrete-time logistic regression: person-period rows split at random")
starts = np.arange(0, t.max() + 100, 100)
n_rows = np.array([(starts < time).sum() for time in t])
patient = np.repeat(np.arange(len(t)), n_rows)
interval = np.concatenate([np.arange(n) for n in n_rows])
event = ((e[patient] == 1) & (interval == n_rows[patient] - 1)).astype(int)
train, test = train_test_split(np.arange(len(patient)), test_size=0.2, random_state=42)
in_train, in_test = set(patient[train]), set(patient[test])
print(f"   {len(in_test & in_train):,} of {len(in_test):,} test patients ({len(in_test & in_train) / len(in_test):.1%}) are also in the training data")
continuous = [NINE.index(c) for c in ("cd420", "age", "cd80", "preanti")]
Z = X[patient].copy()
scaler = StandardScaler().fit(Z[train][:, continuous])
Z[:, continuous] = scaler.transform(Z[:, continuous])
model = LogisticRegression(solver="liblinear", max_iter=1000).fit(Z[train], event[train])
predicted = model.predict(Z[test])
print(f"   events predicted {predicted.sum()} of {event[test].sum()}, accuracy {accuracy_score(event[test], predicted):.1%}, "
      f"person-period ROC AUC {roc_auc_score(event[test], model.predict_proba(Z[test])[:, 1]):.4f}")

print("4. Kernel SVM: unscaled predictors")
K = rbf_kernel(X, gamma=1 / X.shape[1])
similarity = K[~np.eye(len(K), dtype=bool)]
print(f"   {np.mean(similarity < 1e-6):.3%} of patient pairs have a similarity below 0.000001 (1 means identical)")

print("5. Nearest neighbors (k = 5): median event-free time as the risk score")
undefined, scores = [], []
for a, b in folds:
    nearest = np.argsort(pairwise_distances(X[b], X[a]), axis=1)[:, :5]
    medians = np.array([KaplanMeierFitter().fit(t[a][i], e[a][i]).median_survival_time_ for i in nearest])
    undefined.append(np.isinf(medians).mean())
    scores.append(c_index(b, np.clip(-medians, -1e6, 1e6)))
print(f"   median never reached for {np.mean(undefined):.0%} of test patients, who all get the same score; C-index {np.mean(scores):.4f}")
