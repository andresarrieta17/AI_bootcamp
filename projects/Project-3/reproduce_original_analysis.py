"""Rerun the original single-split DeepSurv analysis to document the "before" result.

This keeps the original flaws on purpose: one 70/30 split, and early stopping on the test
patients. The original never set a random seed, so its C-index of 0.716 was one random draw.
Here the same analysis is repeated over 20 seeds, once with the original z-scored survival
times and once with times in days.

Usage: PROJECT3_ORIGINAL_DATA=/path/to/original/csvs python reproduce_original_analysis.py
The folder must hold the beta_values_filtered.csv and beta_metadata_filtered.csv written by the
original Rmd (commit 0bf9481), not by the corrected one.
"""
import os
import tempfile
from pathlib import Path

# pycox's concordance crashes on macOS when numba and torch share an OpenMP runtime
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from lifelines import KaplanMeierFitter
from pycox.evaluation import EvalSurv
from pycox.models import CoxPH
from pycox.preprocessing.label_transforms import LabTransCoxTime
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

N_SEEDS = 20
data = Path(os.environ.get("PROJECT3_ORIGINAL_DATA", ".")).expanduser().resolve()
betas = pd.read_csv(data / "beta_values_filtered.csv", index_col=0)
meta = pd.read_csv(data / "beta_metadata_filtered.csv")
assert list(betas.columns) == meta["sample_id"].astype(str).tolist()

X = betas.T.values
del betas
T, E = meta["Days"].values, meta["Status"].values
print(f"Samples: {X.shape[0]}, probes: {X.shape[1]}, deaths: {int(E.sum())}", flush=True)

X_train, X_test, T_train, T_test, E_train, E_test = train_test_split(
    X, T, E, test_size=0.30, random_state=42)
del X
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
pca = PCA(n_components=0.95, svd_solver="full").fit(X_train)
Z_train = pca.transform(X_train).astype("float32")
Z_test = pca.transform(X_test).astype("float32")
assert np.isfinite(Z_train).all() and np.isfinite(Z_test).all()
print(f"Train: {len(T_train)} ({int(E_train.sum())} deaths), "
      f"test: {len(T_test)} ({int(E_test.sum())} deaths), components: {Z_train.shape[1]}")

labtrans = LabTransCoxTime()
targets = {
    "z-scored time (original)": (labtrans.fit_transform(T_train, E_train),
                                 labtrans.transform(T_test, E_test)),
    "time in days": ((T_train.astype("float32"), E_train.astype("float32")),
                     (T_test.astype("float32"), E_test.astype("float32"))),
}
times = np.arange(180, 731, 90)
os.chdir(tempfile.mkdtemp())  # torchtuples writes its checkpoints to the working folder

c_index, brier = {}, {}
for name, (y_train, y_test) in targets.items():
    c_index[name], brier[name] = [], []
    for seed in range(N_SEEDS):
        np.random.seed(seed)
        torch.manual_seed(seed)
        net = tt.practical.MLPVanilla(Z_train.shape[1], [64, 32], 1, dropout=0.1, output_bias=False)
        model = CoxPH(net, tt.optim.Adam)
        model.optimizer.set_lr(5e-4)
        model.fit(Z_train, y_train, batch_size=16, epochs=100, verbose=False,
                  callbacks=[tt.callbacks.EarlyStopping()], val_data=(Z_test, y_test))
        model.compute_baseline_hazards()
        ev = EvalSurv(model.predict_surv_df(Z_test), T_test, E_test, censor_surv="km")
        c_index[name].append(ev.concordance_td("antolini"))
        brier[name].append(ev.brier_score(times).values)

for name in targets:
    c = np.array(c_index[name])
    print(f"\n{name}: test C-index over {N_SEEDS} seeds: mean {c.mean():.3f}, SD {c.std(ddof=1):.3f}, "
          f"range {c.min():.3f} to {c.max():.3f}; {np.mean(c >= 0.716):.0%} of seeds reach 0.716")
    print("  Brier score by day: " + ", ".join(
        f"{t}: {b:.3f}" for t, b in zip(times, np.mean(brier[name], axis=0))))

a, b = (np.array(c_index[k]) for k in targets)
print(f"\nLargest C-index difference between the two time scales, same seed: {np.abs(a - b).max():.3g}")
km = KaplanMeierFitter().fit(T_train, E_train).survival_function_at_times(times).values
ev = EvalSurv(pd.DataFrame(np.repeat(km[:, None], len(T_test), 1), index=times), T_test, E_test, censor_surv="km")
print("Kaplan-Meier (no covariates) Brier score by day: " + ", ".join(
    f"{t}: {v:.3f}" for t, v in zip(times, ev.brier_score(times).values)))
