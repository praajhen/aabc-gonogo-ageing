# -*- coding: utf-8 -*-
"""
s06_heart_rate_response.py
Heart rate response to Go and NoGo stimuli: pulse peaks to heart rate (4 Hz), then a FIR model
(0 to 6 s, 0.25 s steps) per trial type. Group tests: NoGo - Go (1 to 4 s), its age effect and its link
to right TPJ NoGo > Go (needs s05).
Output: results/heart_rate/E1_heart_rate_response_all/ (including fir_curves_all.csv)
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
import neurokit2 as nk
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import aabc_common as ac

FS = 400.0
FS_HR = 4.0                     # Hz, heart-rate time series
LAGS = np.arange(0, 6.0 + 1e-9, 0.25)   # FIR lags (s)
WIN = (1.0, 4.0)                # s, window for the main measure
HIGH_PASS = 0.008               # Hz
EDGE_S = 1.0
BAD_IBI_FRAC = 0.30
TPJ = ["R_TPOJ1", "R_STSvp", "R_PFm", "R_PGi", "R_STV", "R_PSL"]
CONDS = ["go_hit", "nogo_cr", "nogo_fa", "other"]
SAMPLE = "all"                  # "first", "new" or "all"
TYPE_MAP = {"Hit": "go_hit", "corReject": "nogo_cr", "falseAlarm": "nogo_fa"}

OUT = ac.ROOT / "results" / "heart_rate" / f"E1_heart_rate_response_{SAMPLE}"
OUT.mkdir(parents=True, exist_ok=True)

# %% Participants and trials (cardiac inclusion rules; phase not used)
trials = ac.load_trials(shuffle=False, seed=0)
subs = trials.groupby("subject")["card_sub_ok"].first()
subs = subs[subs].index.tolist()
phys_files = {}
for p in list(ac.RAW.glob(f"*/unprocessed/{ac.TASK}/LINKED_DATA/PHYSIO/Physio_combined_*.csv")) + \
         list(ac.RAW.glob(f"*_UnprocTfmri/*/unprocessed/{ac.TASK}/LINKED_DATA/PHYSIO/Physio_combined_*.csv")):
    phys_files.setdefault(p.parents[4].name, p)
subs = ac.select_sample([s for s in subs if s in phys_files], SAMPLE)
print(f"{len(subs)} participants ({SAMPLE} set) meet the cardiac inclusion rules and have a physio file")


# %% Helper: heart-rate series and FIR estimate for one participant
def hr_series(puls):
    n = len(puls)
    clean = nk.ppg_clean(puls.astype(float), sampling_rate=FS)
    _, info = nk.ppg_peaks(clean, sampling_rate=FS)
    pk = np.asarray(info["PPG_Peaks"])
    pk = pk[(pk > EDGE_S * FS) & (pk < n - EDGE_S * FS)]
    ibi = np.diff(pk) / FS
    med = pd.Series(ibi).rolling(11, center=True, min_periods=1).median().values
    bad = np.abs(ibi - med) > BAD_IBI_FRAC * med
    t_mid = (pk[:-1] + pk[1:]) / 2 / FS
    hr = 60.0 / ibi
    t = np.arange(pk[0] / FS, pk[-1] / FS, 1 / FS_HR)
    hr_t = np.interp(t, t_mid[~bad], hr[~bad])
    # mask samples inside flagged beat intervals
    k = np.searchsorted(pk / FS, t) - 1
    k = np.clip(k, 0, len(bad) - 1)
    hr_t[bad[k]] = np.nan
    return t, hr_t


def fir_fit(t, hr, ev):
    X = []
    names = []
    for c in CONDS:
        on = ev.loc[ev["cond"] == c, "onset"].values
        for lag in LAGS:
            col = np.zeros(len(t))
            idx = np.round((on + lag - t[0]) * FS_HR).astype(int)
            idx = idx[(idx >= 0) & (idx < len(t))]
            np.add.at(col, idx, 1.0)
            X.append(col)
            names.append((c, lag))
    T = t[-1] - t[0]
    n_cos = int(np.floor(2 * T * HIGH_PASS))
    tt = (t - t[0]) / T
    drift = [np.cos(np.pi * k * tt) for k in range(1, n_cos + 1)]
    X = np.column_stack(X + drift + [np.ones(len(t))])
    ok = ~np.isnan(hr)
    beta, *_ = np.linalg.lstsq(X[ok], hr[ok], rcond=None)
    out = pd.DataFrame(names, columns=["cond", "lag"])
    out["hr_change"] = beta[: len(names)]
    return out


# %% Run per participant
rows, summ = [], []
for i, sub in enumerate(subs, 1):
    try:
        phys = pd.read_csv(phys_files[sub])
        t, hr = hr_series(phys["PULS"].values)
        tr = trials[trials["subject"] == sub]
        ev = pd.DataFrame({"onset": tr["onset_physio"].values,
                           "cond": tr["corrRespTrialType"].map(TYPE_MAP).fillna("other").values})
        fir = fir_fit(t, hr, ev)
        fir.insert(0, "subject", sub)
        rows.append(fir)
        w = fir[(fir["lag"] >= WIN[0]) & (fir["lag"] <= WIN[1])].groupby("cond")["hr_change"].mean()
        summ.append({"subject": sub, "mean_hr": np.nanmean(hr), "go": w.get("go_hit"), "nogo": w.get("nogo_cr"),
                     "nogo_minus_go": w.get("nogo_cr") - w.get("go_hit"), "pct_hr_masked": 100 * np.isnan(hr).mean()})
    except Exception as e:
        print(f"{sub}: failed ({str(e)[:80]})")
    if i % 25 == 0:
        print(f"{i}/{len(subs)} done")

fir_all = pd.concat(rows, ignore_index=True)
fir_all.to_csv(OUT / "fir_curves_all.csv", index=False)
S = pd.DataFrame(summ).merge(ac.load_demo(), on="subject", how="left")
S["age_z"] = (S["age"] - S["age"].mean()) / S["age"].std()


# %% Group tests
def ols(y, X_df):
    X = pd.get_dummies(X_df, columns=[c for c in ["sex", "site"] if c in X_df], drop_first=True).astype(float)
    X = X - X.mean()
    return sm.OLS(y.values, sm.add_constant(X.values)).fit(), list(X.columns)


res = []
d = S.dropna(subset=["nogo_minus_go"])
t1 = stats.ttest_1samp(d["nogo_minus_go"], 0)
res.append({"test": "E1a NoGo - Go (1-4 s)", "n": len(d), "estimate": d["nogo_minus_go"].mean(),
            "ci_low": d["nogo_minus_go"].mean() - 1.96 * d["nogo_minus_go"].sem(),
            "ci_high": d["nogo_minus_go"].mean() + 1.96 * d["nogo_minus_go"].sem(), "stat": t1.statistic, "p": t1.pvalue})

fit, cols = ols(d["nogo_minus_go"], d[["age_z", "sex", "site"]])
k = 1 + cols.index("age_z")
res.append({"test": "E1b NoGo - Go ~ age (per SD)", "n": len(d), "estimate": fit.params[k],
            "ci_low": fit.conf_int()[k][0], "ci_high": fit.conf_int()[k][1], "stat": fit.tvalues[k], "p": fit.pvalues[k]})

fl = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"))
if fl:
    f = pd.read_csv(fl[0])
    tpj = f[(f["contrast"] == "nogo_gt_go") & f["region"].isin(TPJ)].groupby("subject")["effect"].mean()
    d2 = d.merge(tpj.rename("tpj_nogo_gt_go"), left_on="subject", right_index=True)
    fit2, cols2 = ols(d2["tpj_nogo_gt_go"], d2[["nogo_minus_go", "age_z", "sex", "site"]])
    k2 = 1 + cols2.index("nogo_minus_go")
    res.append({"test": "E1c TPJ NoGo>Go ~ HR response", "n": len(d2), "estimate": fit2.params[k2],
                "ci_low": fit2.conf_int()[k2][0], "ci_high": fit2.conf_int()[k2][1],
                "stat": fit2.tvalues[k2], "p": fit2.pvalues[k2]})
else:
    print("No fMRI first-level file found: run s05 first for E1c")

R = pd.DataFrame(res)
R["p_holm"] = ac.holm(R["p"])
R.to_csv(OUT / "E1_results.csv", index=False)
S.to_csv(OUT / "E1_per_participant.csv", index=False)
pd.set_option("display.width", 200)
print("\nHeart rate response (bpm; negative = slower heart after NoGo than Go)")
print(R.round(4).to_string(index=False))

# %% Figures
g = fir_all[fir_all["cond"].isin(["go_hit", "nogo_cr"])].groupby(["cond", "lag"])["hr_change"]
m, se = g.mean().unstack(0), g.sem().unstack(0)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for c, lab in [("go_hit", "Go (hit)"), ("nogo_cr", "NoGo (correct)")]:
    axes[0].plot(m.index, m[c], label=lab)
    axes[0].fill_between(m.index, m[c] - se[c], m[c] + se[c], alpha=0.25)
axes[0].axvspan(*WIN, color="grey", alpha=0.1)
axes[0].set_xlabel("Time after stimulus (s)"); axes[0].set_ylabel("Heart-rate change (bpm, FIR)")
axes[0].set_title(f"Heart-rate response, n = {fir_all['subject'].nunique()}"); axes[0].legend()

diff = fir_all.pivot_table(index=["subject", "lag"], columns="cond", values="hr_change")
diff = (diff["nogo_cr"] - diff["go_hit"]).rename("d").reset_index().merge(S[["subject", "age"]], on="subject")
diff["age_band"] = pd.cut(diff["age"], [0, 50, 65, 80, 200], labels=["36-49", "50-64", "65-79", "80+"], right=False)
for band, gg in diff.groupby("age_band", observed=True):
    mm = gg.groupby("lag")["d"].mean()
    axes[1].plot(mm.index, mm.values, label=f"{band} (n={gg['subject'].nunique()})")
axes[1].axhline(0, color="grey", lw=0.8); axes[1].axvspan(*WIN, color="grey", alpha=0.1)
axes[1].set_xlabel("Time after stimulus (s)"); axes[1].set_ylabel("NoGo - Go (bpm)")
axes[1].set_title("NoGo - Go by age band"); axes[1].legend(fontsize=8)

axes[2].scatter(S["age"], S["nogo_minus_go"], s=12)
axes[2].axhline(0, color="grey", lw=0.8)
axes[2].set_xlabel("Age (years)"); axes[2].set_ylabel("NoGo - Go, 1-4 s (bpm)")
axes[2].set_title("Per participant")
fig.suptitle("Stimulus-evoked heart rate response")
fig.tight_layout()
fig.savefig(OUT / "E1_heart_rate_response.png", dpi=120)
plt.show()
print(f"\nResults in {OUT}")
