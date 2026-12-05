# -*- coding: utf-8 -*-
"""
s13_final_checks.py
Final checks on the main age effects: (1) without the earliest-processed participants, who include the 62 used to
select the right TPJ; (2) without participants coded 90+; (3) spline of age against linear age; (4) pulse
availability and age, with inverse-probability reweighting of the Go heart rate effect; (5) alternative heart rate baselines.
Output: results/final_checks/
"""

# %% Settings
import sys
from datetime import datetime
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
import aabc_common as ac

EARLY_CUTOFF = datetime(2026, 11, 11, 0, 0)     # pilot + first batch were processed on 10 Nov
OUT = ac.ROOT / "results" / "final_checks"
OUT.mkdir(parents=True, exist_ok=True)
ROIS = {
    "R_IFG": ["R_44", "R_45", "R_IFJa", "R_IFJp", "R_IFSa", "R_IFSp", "R_47l", "R_p47r"],
    "preSMA": ["L_SCEF", "R_SCEF", "L_6ma", "R_6ma"],
    "R_insula": ["R_AVI", "R_AAIC", "R_MI", "R_FOP4", "R_FOP5"],
    "ACC": ["L_a32pr", "R_a32pr", "L_p32pr", "R_p32pr", "L_a24pr", "R_a24pr", "L_24dd", "R_24dd"],
    "L_sensorimotor": ["L_1", "L_2", "L_3b", "L_4", "L_OP1"],
    "R_TPJ": ["R_TPOJ1", "R_STSvp", "R_PFm", "R_PGi", "R_STV", "R_PSL"],
}
MEASURES = [("R_TPJ", "nogo_vs_base"), ("R_TPJ", "nogo_gt_go"), ("L_sensorimotor", "nogo_vs_base")] + \
           [(r, "nogo_gt_go") for r in ["R_IFG", "preSMA", "R_insula", "ACC"]]
pd.set_option("display.width", 220)


def z(s):
    return (s - s.mean()) / s.std()


# %% Data (as s08, all participants)
fl = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
F = pd.read_csv(fl[-1])
F = F[F["model"] == "M0"]
cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
trials = ac.load_trials(shuffle=False, seed=0)
flags = trials.groupby("subject")[["compliant", "card_sub_ok", "timing_ok", "puls_ok"]].first() \
    .fillna(False).astype(bool)
hits = trials[trials["hit"] & trials["rt"].between(ac.RT_MIN, ac.RT_MAX)]
subs = sorted(s for s in F["subject"].unique() if s in cache)
P = pd.DataFrame(index=subs)
P["mean_fd"] = [float(np.load(cache[s])["mean_fd"]) for s in subs]
P["written"] = [datetime.fromtimestamp(cache[s].stat().st_mtime) for s in subs]
P["go_rt_log"] = hits.groupby("subject")["log_rt"].mean()
P["fa_rate"] = trials[trials["is_nogo"]].groupby("subject")["false_alarm"].mean()
P = P.join(ac.load_demo().set_index("subject")).dropna(subset=["age", "sex", "site", "mean_fd"])
for c in ["nogo_gt_go", "nogo_vs_base"]:
    w = F[F["contrast"] == c].pivot(index="subject", columns="region", values="effect")
    for r, areas in ROIS.items():
        P[f"{r}|{c}"] = w[[a for a in areas if a in w.columns]].mean(axis=1).reindex(P.index)
print(f"{len(P)} fMRI participants")


def design(d, age_terms):
    X = pd.DataFrame(age_terms, index=d.index)
    X["mean_fd"] = z(d["mean_fd"])
    X = X.join(pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))
    return sm.add_constant((X - X.mean()).values)


def age_fit(d, col):
    d = d.dropna(subset=[col])
    a = z(d["age"])
    fit = sm.OLS(d[col].values, design(d, {"age": a, "age2": a ** 2})).fit()
    ci = fit.conf_int()[1]
    return {"n": len(d), "age_slope": fit.params[1], "ci_low": ci[0], "ci_high": ci[1],
            "t": fit.tvalues[1], "p": fit.pvalues[1]}


# %% 1) and 2) Subset reruns
early = P["written"] < EARLY_CUTOFF
old = P["age"] >= 90
print(f"Processed before {EARLY_CUTOFF}: {int(early.sum())} (includes the 62 ROI-selection participants); "
      f"coded 90+: {int(old.sum())}")
rows = []
for roi, con in MEASURES:
    col = f"{roi}|{con}"
    for label, keep in [("all", P.index), ("without early-processed", P.index[~early]),
                        ("without 90+", P.index[~old])]:
        if len(keep) < 20:
            continue
        rows.append({"measure": f"{roi} {con}", "sample": label, **age_fit(P.loc[keep], col)})
R12 = pd.DataFrame(rows)
R12.to_csv(OUT / "1_2_subset_reruns.csv", index=False)
print("\n1-2) AGE SLOPE (% signal change per SD of age) in subsets")
print(R12.round(4).to_string(index=False))

# %% 3) Nonlinear age: spline vs linear
rows, curves = [], []
grid = np.linspace(P["age"].min(), P["age"].max(), 60)
for roi, con in MEASURES:
    col = f"{roi}|{con}"
    d = P.dropna(subset=[col])
    lin = sm.OLS(d[col].values, design(d, {"age": z(d["age"])})).fit()
    S = dmatrix("cr(age, df=4) - 1", {"age": d["age"].values}, return_type="dataframe")
    spl = sm.OLS(d[col].values, design(d, {f"s{k}": S.iloc[:, k].values for k in range(S.shape[1])})).fit()
    f_val, p_val, df_diff = spl.compare_f_test(lin)
    rows.append({"measure": f"{roi} {con}", "n": len(d), "F_nonlinear": f_val, "df": df_diff, "p_nonlinear": p_val,
                 "AIC_linear": lin.aic, "AIC_spline": spl.aic})
    Sg = dmatrix(S.design_info, {"age": grid}, return_type="dataframe")
    pred = (Sg.values - S.mean().values) @ spl.params[1:1 + S.shape[1]] + d[col].mean()
    curves += [{"measure": f"{roi} {con}", "age": a, "spline_pred": v} for a, v in zip(grid, pred)]
R3 = pd.DataFrame(rows)
R3["p_holm"] = ac.holm(R3["p_nonlinear"])
R3.to_csv(OUT / "3_nonlinear_age.csv", index=False)
pd.DataFrame(curves).to_csv(OUT / "3_spline_curves.csv", index=False)
print("\n3) NONLINEAR AGE: spline (df = 4) vs linear, F test (Holm over measures)")
print(R3.round(4).to_string(index=False))

# %% 4) Heart-rate missingness by age
M = P[["age", "sex", "site", "mean_fd"]].copy()
M["usable_pulse"] = flags["card_sub_ok"].reindex(M.index).fillna(False).astype(float)
M["timing_ok"] = flags["timing_ok"].reindex(M.index).fillna(False).astype(float)
M["puls_ok"] = flags["puls_ok"].reindex(M.index).fillna(False).astype(float)
Xm = pd.DataFrame({"age": z(M["age"])}, index=M.index).join(
    pd.get_dummies(M[["sex", "site"]], drop_first=True).astype(float))
Xm = sm.add_constant(Xm - Xm.mean())
print(f"\n4) USABLE PULSE among {len(M)} fMRI participants: {int(M['usable_pulse'].sum())} "
      f"({100 * M['usable_pulse'].mean():.1f}%)")
for lo, hi in [(36, 49), (50, 64), (65, 79), (80, 200)]:
    m = M["age"].between(lo, hi)
    print(f"  age {lo}-{min(hi, 90)}: {100 * M.loc[m, 'usable_pulse'].mean():.1f}% usable "
          f"(timing OK {100 * M.loc[m, 'timing_ok'].mean():.1f}%, pulse OK {100 * M.loc[m, 'puls_ok'].mean():.1f}%), "
          f"n = {int(m.sum())}")
logit = sm.Logit(M["usable_pulse"].values, Xm.values).fit(disp=0)
print(f"  logistic: odds ratio per SD of age = {np.exp(logit.params[1]):.3f} "
      f"(95% CI {np.exp(logit.conf_int()[1][0]):.3f} to {np.exp(logit.conf_int()[1][1]):.3f}), p = {logit.pvalues[1]:.4f}")
M["p_usable"] = logit.predict(Xm.values)

# %% 4b) and 5) Go speed-up: baseline definitions, unweighted and inverse-probability weighted
fir_f = ac.ROOT / "results" / "heart_rate" / "E1_heart_rate_response_all" / "fir_curves_all.csv"
rows = []
if fir_f.exists():
    fir = pd.read_csv(fir_f)
    go = fir[fir["cond"] == "go_hit"]
    win = go[go["lag"].between(2.0, 3.0)].groupby("subject")["hr_change"].mean()
    measures = {"baseline 0-0.5 s (paper)": win - go[go["lag"].between(0.0, 0.5)].groupby("subject")["hr_change"].mean(),
                "baseline 0-0.25 s": win - go[go["lag"].between(0.0, 0.25)].groupby("subject")["hr_change"].mean(),
                "no baseline subtraction": win}
    demo = ac.load_demo().set_index("subject")
    for label, y in measures.items():
        d = pd.DataFrame({"y": y}).join(demo[["age", "sex", "site"]]).dropna()
        X = pd.DataFrame({"age": z(d["age"])}, index=d.index).join(
            pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))
        X = sm.add_constant((X - X.mean()).values)
        for wlabel, w in [("unweighted", None), ("inverse-probability weighted", M["p_usable"])]:
            if w is None:
                fit = sm.OLS(d["y"].values, X).fit()
                n = len(d)
            else:
                ww = 1 / w.reindex(d.index)
                ok = ww.notna().values
                fit = sm.WLS(d["y"].values[ok], X[ok], weights=ww.values[ok]).fit(cov_type="HC3")
                n = int(ok.sum())
            ci = fit.conf_int()[1]
            rows.append({"measure": label, "model": wlabel, "n": n, "age_slope_bpm": fit.params[1],
                         "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues[1]})
    R5 = pd.DataFrame(rows)
    R5.to_csv(OUT / "4_5_go_speedup_checks.csv", index=False)
    print("\n4b-5) GO SPEED-UP x AGE (bpm per SD of age; + sex, site)")
    print(R5.round(4).to_string(index=False))
else:
    print(f"\n5) skipped: {fir_f} not found (run s06 with SAMPLE = 'all')")
print(f"\nResults in {OUT}")
