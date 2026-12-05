# -*- coding: utf-8 -*-
"""
s07_heart_rate_followup.py
Heart rate measures from the s06 FIR curves: early NoGo slowing (1.0 to 1.5 s), Go rise (2.0 to 3.0 s) and
the false-alarm response, each relative to 0 to 0.5 s, with age effects. Holm correction.
Output: results/heart_rate/E1_heart_rate_response_all/
"""

# %% Settings
import sys
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import aabc_common as ac

BASE = (0.0, 0.5)
EARLY = (1.0, 1.5)
LATE = (2.0, 3.0)
MIN_FA = 2
SAMPLE = "all"       # must match s06
OUT = ac.ROOT / "results" / "heart_rate" / f"E1_heart_rate_response_{SAMPLE}"

fir = pd.read_csv(OUT / "fir_curves_all.csv")
demo = ac.load_demo()
trials = ac.load_trials(shuffle=False, seed=0)
n_fa = trials.groupby("subject")["false_alarm"].sum()


def window_change(cond, win):
    d = fir[fir["cond"] == cond]
    w = d[d["lag"].between(*win)].groupby("subject")["hr_change"].mean()
    b = d[d["lag"].between(*BASE)].groupby("subject")["hr_change"].mean()
    return (w - b).rename(f"{cond}_{win[0]}-{win[1]}")


def age_model(y):
    df = pd.DataFrame({"y": y}).join(demo.set_index("subject")[["age", "sex", "site"]], how="left").dropna()
    df["age_z"] = (df["age"] - df["age"].mean()) / df["age"].std()
    X = pd.get_dummies(df[["age_z", "sex", "site"]], columns=["sex", "site"], drop_first=True).astype(float)
    X = X - X.mean()
    fit = sm.OLS(df["y"].values, sm.add_constant(X.values)).fit()
    k = 1 + list(X.columns).index("age_z")
    return fit.params[k], fit.conf_int()[k], fit.tvalues[k], fit.pvalues[k], len(df)


def one_sample(y):
    y = y.dropna()
    t = stats.ttest_1samp(y, 0)
    return y.mean(), (y.mean() - 1.96 * y.sem(), y.mean() + 1.96 * y.sem()), t.statistic, t.pvalue, len(y)


rows = []
early_nogo = window_change("nogo_cr", EARLY)
late_go = window_change("go_hit", LATE)
for name, fn, y in [("E1d NoGo early slowing (1.0-1.5 s)", one_sample, early_nogo),
                    ("E1d x age (per SD)", age_model, early_nogo),
                    ("E1e Go speed-up (2-3 s)", one_sample, late_go),
                    ("E1e x age (per SD)", age_model, late_go)]:
    est, ci, st, p, n = fn(y)
    rows.append({"test": name, "n": n, "estimate_bpm": est, "ci_low": ci[0], "ci_high": ci[1], "stat": st, "p": p})

fa_subs = n_fa[n_fa >= MIN_FA].index
fa = window_change("nogo_fa", LATE).reindex(fa_subs)
cr = window_change("nogo_cr", LATE).reindex(fa_subs)
pair = pd.concat([fa, cr], axis=1).dropna()
diff = pair.iloc[:, 0] - pair.iloc[:, 1]
t = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1])
rows.append({"test": "E1f False alarm - correct NoGo (2-3 s)", "n": len(pair), "estimate_bpm": diff.mean(),
             "ci_low": diff.mean() - 1.96 * diff.sem(), "ci_high": diff.mean() + 1.96 * diff.sem(),
             "stat": t.statistic, "p": t.pvalue})

R = pd.DataFrame(rows)
R["p_holm"] = ac.holm(R["p"])
R.to_csv(OUT / "E1_followup_results.csv", index=False)
pd.set_option("display.width", 200)
print("Heart rate follow-up (bpm)")
print(R.round(4).to_string(index=False))

# H5 (hypotheses doc, 11 Nov 2026): Holm over the 3 directional tests only
h5 = R[~R["test"].str.contains("x age")].copy()
h5["p_holm_H5"] = ac.holm(h5["p"])
h5["supported"] = (h5["p_holm_H5"] < 0.05) & (np.sign(h5["estimate_bpm"]) == np.array([-1, 1, 1]))
print("\nH5: NoGo < 0, Go > 0, false alarm - correct NoGo > 0 (Holm over 3)")
print(h5[["test", "n", "estimate_bpm", "ci_low", "ci_high", "p", "p_holm_H5", "supported"]].round(4).to_string(index=False))

# T4 medication check (14 Nov 2026): Go speed-up ~ age without people on blood-pressure / cardiovascular medication
try:
    meds = ac.load_cardio_meds()
    key = (lambda s: s) if meds.index.str.endswith("_MR").any() else (lambda s: s.split("_")[0])
    M = pd.DataFrame({"y": late_go})
    M["on_med"] = [(meds.loc[key(s)].fillna(0).sum() > 0) if key(s) in meds.index else np.nan for s in M.index]
    print(f"\nT4 MEDICATION: info for {M['on_med'].notna().sum()} of {len(M)}; "
          f"on BP/cardiovascular medication: {int((M['on_med'] == True).sum())}")
    rows_m = []
    for label, y in [("all", M["y"]), ("no BP/CV medication", M.loc[M["on_med"] == False, "y"])]:
        est, ci, st, p, n = age_model(y)
        rows_m.append({"sample": label, "n": n, "go_speedup_x_age_bpm": est, "ci_low": ci[0], "ci_high": ci[1], "p": p})
    df = M.dropna().join(demo.set_index("subject")[["age", "sex", "site"]], how="left").dropna()
    df["age_z"] = (df["age"] - df["age"].mean()) / df["age"].std()
    X = pd.get_dummies(df[["age_z", "sex", "site"]], columns=["sex", "site"], drop_first=True).astype(float)
    X["on_med"] = df["on_med"].astype(float)
    X = X - X.mean()
    fit = sm.OLS(df["y"].values, sm.add_constant(X.values)).fit()
    k = 1 + list(X.columns).index("age_z")
    rows_m.append({"sample": "+ medication covariate", "n": len(df), "go_speedup_x_age_bpm": fit.params[k],
                   "ci_low": fit.conf_int()[k][0], "ci_high": fit.conf_int()[k][1], "p": fit.pvalues[k]})
    Rm = pd.DataFrame(rows_m)
    Rm.to_csv(OUT / "T4_medication_check.csv", index=False)
    print(Rm.round(4).to_string(index=False))
except Exception as e:
    print(f"\nT4 medication check skipped ({e})")

# %% Figure: Go, correct NoGo, false alarm curves (participants with >= MIN_FA false alarms for FA)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for c, lab, subs in [("go_hit", "Go (hit)", None), ("nogo_cr", "NoGo (correct)", None),
                     ("nogo_fa", f"False alarm (n={len(pair)})", fa_subs)]:
    d = fir[fir["cond"] == c]
    if subs is not None:
        d = d[d["subject"].isin(subs)]
    g = d.groupby("lag")["hr_change"]
    axes[0].plot(g.mean().index, g.mean().values, label=lab)
    axes[0].fill_between(g.mean().index, g.mean() - g.sem(), g.mean() + g.sem(), alpha=0.2)
for w, col in [(BASE, "grey"), (EARLY, "orange"), (LATE, "blue")]:
    axes[0].axvspan(*w, color=col, alpha=0.08)
axes[0].axhline(0, color="grey", lw=0.8)
axes[0].set_xlabel("Time after stimulus (s)"); axes[0].set_ylabel("Heart-rate change (bpm, FIR)")
axes[0].set_title("Go, correct NoGo, false alarm"); axes[0].legend(fontsize=8)
for ax, y, lab in [(axes[1], early_nogo, "NoGo early slowing (bpm)"), (axes[2], late_go, "Go speed-up (bpm)")]:
    a = demo.set_index("subject")["age"].reindex(y.index)
    ax.scatter(a, y, s=12)
    ok = a.notna() & y.notna()
    b = np.polyfit(a[ok], y[ok], 1)
    xs = np.linspace(a.min(), a.max(), 2)
    ax.plot(xs, np.polyval(b, xs), color="k", lw=1)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Age (years)"); ax.set_ylabel(lab); ax.set_title(f"{lab.split(' (')[0]} by age (n={ok.sum()})")
fig.suptitle("Heart rate follow-up")
fig.tight_layout()
fig.savefig(OUT / "E1_followup.png", dpi=120)
plt.show()
