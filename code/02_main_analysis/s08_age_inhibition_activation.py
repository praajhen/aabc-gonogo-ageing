# -*- coding: utf-8 -*-
"""
s08_age_inhibition_activation.py
Age effects on NoGo > Go, Go and NoGo activation. Model: activation ~ age + age^2 + sex + site + motion.
A1 all 379 regions (FDR). A2 the 7 ROIs (Holm) with equivalence tests (±0.20 SD).
A3 links between activation, false alarms and Go response time.
Inputs: results/fmri/REAL/first_level_all.csv (s05), region cache
Outputs: results/fmri_ageing/A_activation_all/ (tables, figures, A1_maps_all.dscalar.nii)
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
import nibabel as nib
import statsmodels.api as sm
from scipy import stats as _st
from statsmodels.stats.multitest import fdrcorrection
import matplotlib.pyplot as plt
import aabc_common as ac

SAMPLE = "all"              # "first" (develop), "new" (confirm) or "all"
CONTRASTS = ["nogo_gt_go", "go_vs_base", "nogo_vs_base"]
ROIS = {
    "R_IFG": ["R_44", "R_45", "R_IFJa", "R_IFJp", "R_IFSa", "R_IFSp", "R_47l", "R_p47r"],
    "preSMA": ["L_SCEF", "R_SCEF", "L_6ma", "R_6ma"],
    "R_insula": ["R_AVI", "R_AAIC", "R_MI", "R_FOP4", "R_FOP5"],
    "ACC": ["L_a32pr", "R_a32pr", "L_p32pr", "R_p32pr", "L_a24pr", "R_a24pr", "L_24dd", "R_24dd"],
    "L_sensorimotor": ["L_1", "L_2", "L_3b", "L_4", "L_OP1"],
    "visual": ["L_V1", "R_V1", "L_V2", "R_V2", "L_V3", "R_V3", "L_V4", "R_V4"],
    "R_TPJ": ["R_TPOJ1", "R_STSvp", "R_PFm", "R_PGi", "R_STV", "R_PSL"],
}
INHIB_ROIS = ["R_IFG", "preSMA", "R_insula", "ACC", "R_TPJ"]
BEHAV = ["fa_rate", "go_rt_log"]
OUT = ac.ROOT / "results" / "fmri_ageing" / f"A_activation_{SAMPLE}"
OUT.mkdir(parents=True, exist_ok=True)

# %% Data
fl = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
if not fl:
    raise SystemExit("Run s05 first (first_level_all.csv not found)")
F = pd.read_csv(fl[-1])
F = F[F["model"] == "M0"]
subs = ac.select_sample(sorted(F["subject"].unique()), SAMPLE)
F = F[F["subject"].isin(subs)]

motion = {f.stem: float(np.load(f)["mean_fd"]) for f in ac.REGION_CACHE.glob("*.npz") if f.stem in subs}
trials = ac.load_trials(shuffle=False, seed=0)
hits = trials[trials["hit"] & trials["rt"].between(ac.RT_MIN, ac.RT_MAX)]
P = pd.DataFrame({"go_rt_log": hits.groupby("subject")["log_rt"].mean(),
                  "fa_rate": trials[trials["is_nogo"]].groupby("subject")["false_alarm"].mean()})
P = P.reindex(subs)
P["mean_fd"] = pd.Series(motion)
P = P.join(ac.load_demo().set_index("subject"))
P = P.dropna(subset=["age", "sex", "site", "mean_fd"])
print(f"{len(P)} participants ({SAMPLE} set), age {P['age'].min():.0f}-{P['age'].max():.0f}")

wide = {c: F[F["contrast"] == c].pivot(index="subject", columns="region", values="effect").reindex(P.index)
        for c in CONTRASTS}
roi = {c: pd.DataFrame({r: w[[a for a in areas if a in w.columns]].mean(axis=1) for r, areas in ROIS.items()})
       for c, w in wide.items()}


def z(s):
    return (s - s.mean()) / s.std()


def covariates(idx):
    """Centred design: age_z, age_z^2, sex, site, motion. Intercept = mean effect at mean age."""
    d = P.loc[idx]
    a = z(d["age"])
    X = pd.DataFrame({"age": a, "age2": a ** 2, "mean_fd": z(d["mean_fd"])}, index=idx)
    X = X.join(pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))
    return X - X.mean()


# %% A1 whole brain
a1 = []
for c, w in wide.items():
    for reg in w.columns:
        y = w[reg].dropna()
        if len(y) < 20:
            continue
        r = sm.OLS(y.values, sm.add_constant(covariates(y.index).values)).fit()
        a1.append({"contrast": c, "region": reg, "n": len(y), "mean": r.params[0], "t_mean": r.tvalues[0],
                   "p_mean": r.pvalues[0], "age_slope": r.params[1], "t_age": r.tvalues[1], "p_age": r.pvalues[1],
                   "t_age2": r.tvalues[2], "p_age2": r.pvalues[2]})
A1 = pd.DataFrame(a1)
for c in CONTRASTS:
    m = A1["contrast"] == c
    for k in ["mean", "age", "age2"]:
        A1.loc[m, f"q_{k}"] = fdrcorrection(A1.loc[m, f"p_{k}"].values)[1]
A1.to_csv(OUT / "A1_wholebrain_age.csv", index=False)

print("\nA1 WHOLE BRAIN (FDR over regions): number of regions with q < 0.05")
print(A1.groupby("contrast")[["q_mean", "q_age", "q_age2"]].agg(lambda q: int((q < 0.05).sum())).to_string())
for c in CONTRASTS:
    d = A1[A1["contrast"] == c].sort_values("t_age")
    print(f"\n{c}: strongest age effects (age_slope in % signal change per SD of age)")
    print(pd.concat([d.head(8), d.tail(8)])[["region", "n", "mean", "age_slope", "t_age", "q_age", "q_age2"]]
          .round(3).to_string(index=False))

# %% A2 predefined ROIs
a2 = []
for c, R in roi.items():
    for r in ROIS:
        y = R[r].dropna()
        fit = sm.OLS(y.values, sm.add_constant(covariates(y.index).values)).fit()
        ci = fit.conf_int()
        a2.append({"contrast": c, "roi": r, "n": len(y), "mean": fit.params[0], "p_mean": fit.pvalues[0],
                   "age_slope": fit.params[1], "ci_low": ci[1][0], "ci_high": ci[1][1], "t_age": fit.tvalues[1],
                   "p_age": fit.pvalues[1], "t_age2": fit.tvalues[2], "p_age2": fit.pvalues[2]})
A2 = pd.DataFrame(a2)
A2["p_age_holm"] = ac.holm(A2["p_age"])
A2.to_csv(OUT / "A2_roi_age.csv", index=False)
print("\nA2 ROIs: activation ~ age + age^2 + sex + site + motion (Holm over 21 linear age tests)")
print(A2.round(3).to_string(index=False))

# %% A3 brain-behaviour and compensation
a3 = []
for b in BEHAV:
    for r in INHIB_ROIS:
        d = P.join(roi["nogo_gt_go"][r].rename("act")).dropna(subset=[b, "act"])
        X = covariates(d.index).drop(columns="age2")
        X.insert(0, "act", z(d["act"]) - z(d["act"]).mean())
        for fam, inter in [("A3a", False), ("A3b", True)]:
            Xi = X.copy()
            if inter:
                Xi["act_x_age"] = Xi["act"] * Xi["age"]
                Xi["act_x_age"] -= Xi["act_x_age"].mean()
            fit = sm.OLS(z(d[b]).values, sm.add_constant(Xi.values)).fit()
            k = 1 + list(Xi.columns).index("act_x_age" if inter else "act")
            ci = fit.conf_int()
            a3.append({"family": fam, "test": f"{b} ~ {r} NoGo>Go" + (" x age" if inter else ""), "n": len(d),
                       "beta": fit.params[k], "ci_low": ci[k][0], "ci_high": ci[k][1],
                       "t": fit.tvalues[k], "p": fit.pvalues[k]})
A3 = pd.DataFrame(a3)
for fam in ["A3a", "A3b"]:
    m = A3["family"] == fam
    A3.loc[m, "p_holm"] = ac.holm(A3.loc[m, "p"])
A3.to_csv(OUT / "A3_brain_behaviour.csv", index=False)
print("\nA3 brain-behaviour (standardised betas; adjusted for age, sex, site, motion)")
print(A3.round(3).to_string(index=False))
print("\nBehaviour ~ age (standardised):")
for b in BEHAV:
    d = P.dropna(subset=[b])
    fit = sm.OLS(z(d[b]).values, sm.add_constant(covariates(d.index).values)).fit()
    print(f"  {b:10s} n={len(d)}  beta_age={fit.params[1]:.3f}  p={fit.pvalues[1]:.4f}")

# %% H4 (hypotheses doc, 11 Nov 2026): equivalence of the age effect, bounds +/-0.20 (standardised)
BOUND = 0.20
h4 = []
targets = [(f"{r} NoGo>Go", roi["nogo_gt_go"][r]) for r in INHIB_ROIS] + [("fa_rate", P["fa_rate"]),
                                                                          ("go_rt_log (positive control)", P["go_rt_log"])]
for name, y in targets:
    y = y.dropna()
    X = covariates(y.index).drop(columns="age2")
    fit = sm.OLS(z(y).values, sm.add_constant(X.values)).fit()
    b, se, df = fit.params[1], fit.bse[1], fit.df_resid
    lo90, hi90 = fit.conf_int(alpha=0.10)[1]
    p_tost = max(_st.t.sf((b + BOUND) / se, df), _st.t.cdf((b - BOUND) / se, df))
    h4.append({"outcome": name, "n": len(y), "beta_age": b, "ci90_low": lo90, "ci90_high": hi90,
               "p_tost": p_tost, "equivalent": (lo90 > -BOUND) and (hi90 < BOUND), "p_age": fit.pvalues[1]})
H4 = pd.DataFrame(h4)
H4.to_csv(OUT / "H4_age_equivalence.csv", index=False)
print(f"\nH4: standardised age slope, equivalence bounds +/-{BOUND} (90% CI inside = equivalent)")
print(H4.round(3).to_string(index=False))
print("Positive control expected: go_rt_log beta_age > 0 with p_age < 0.05 (not equivalent)")

# %% Handedness robustness for T1-T3 (13 Nov 2026): right-handers only, and handedness as covariate
try:
    hand = ac.load_handedness()
    P["edinburgh"] = [hand.get(s.split("_")[0], np.nan) for s in P.index]
    print(f"\nHANDEDNESS: score available for {P['edinburgh'].notna().sum()} of {len(P)}; "
          f"right-handed (>= {ac.RIGHT_HANDED_MIN}): {(P['edinburgh'] >= ac.RIGHT_HANDED_MIN).sum()}, "
          f"left/mixed: {(P['edinburgh'] < ac.RIGHT_HANDED_MIN).sum()}")
    checks = [("T2 L_sensorimotor nogo_vs_base", roi["nogo_vs_base"]["L_sensorimotor"]),
              ("T3 R_TPJ nogo_vs_base", roi["nogo_vs_base"]["R_TPJ"])] + \
             [(f"T1 {r} NoGo>Go", roi["nogo_gt_go"][r]) for r in ["R_IFG", "preSMA", "R_insula", "ACC"]]
    hr = []
    for name, y in checks:
        for label, keep, cov in [("all (as main)", P.index, False),
                                 ("right-handers only", P.index[P["edinburgh"] >= ac.RIGHT_HANDED_MIN], False),
                                 ("+ handedness covariate", P.index[P["edinburgh"].notna()], True)]:
            yy = y.reindex(keep).dropna()
            X = covariates(yy.index)
            if cov:
                X["edinburgh"] = z(P.loc[yy.index, "edinburgh"]) - z(P.loc[yy.index, "edinburgh"]).mean()
            fit = sm.OLS(yy.values, sm.add_constant(X.values)).fit()
            ci = fit.conf_int()[1]
            hr.append({"test": name, "sample": label, "n": len(yy), "age_slope": fit.params[1],
                       "ci_low": ci[0], "ci_high": ci[1], "t_age": fit.tvalues[1], "p_age": fit.pvalues[1]})
    HR = pd.DataFrame(hr)
    HR.to_csv(OUT / "handedness_robustness.csv", index=False)
    print("Age slope (% signal change per SD of age; same model as A2)")
    print(HR.round(4).to_string(index=False))
except Exception as e:
    print(f"\nHandedness check skipped ({e})")

# %% Figures
fig, axes = plt.subplots(len(CONTRASTS), len(ROIS), figsize=(2.6 * len(ROIS), 2.4 * len(CONTRASTS)), squeeze=False)
for i, c in enumerate(CONTRASTS):
    for j, r in enumerate(ROIS):
        ax = axes[i, j]
        y = roi[c][r]
        ax.plot(P["age"], y, ".", ms=4, alpha=0.6)
        ok = y.notna()
        if ok.sum() > 10:
            co = np.polyfit(P["age"][ok], y[ok], 2)
            xx = np.linspace(P["age"].min(), P["age"].max(), 50)
            ax.plot(xx, np.polyval(co, xx), "k-", lw=1.5)
        ax.axhline(0, color="grey", lw=0.6)
        row = A2[(A2["contrast"] == c) & (A2["roi"] == r)].iloc[0]
        ax.set_title(f"{r}\nt_age={row['t_age']:.1f}", fontsize=8)
        if j == 0:
            ax.set_ylabel(f"{c}\n(% signal change)", fontsize=8)
        if i == len(CONTRASTS) - 1:
            ax.set_xlabel("Age (years)", fontsize=8)
        ax.tick_params(labelsize=7)
fig.suptitle(f"Activation by age in predefined ROIs ({SAMPLE} set, n = {len(P)})")
fig.tight_layout()
fig.savefig(OUT / "A2_roi_by_age.png", dpi=130)

fig, axes = plt.subplots(1, len(CONTRASTS), figsize=(5 * len(CONTRASTS), 5))
for ax, c in zip(axes, CONTRASTS):
    d = A1[A1["contrast"] == c].sort_values("t_age")
    d = pd.concat([d.head(10), d.tail(10)])
    ax.barh(d["region"], d["t_age"], color=np.where(d["q_age"] < 0.05, "tab:red", "lightgrey"))
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title(f"{c}: age effect (red = FDR q < 0.05)", fontsize=9)
    ax.set_xlabel("t (linear age)")
    ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(OUT / "A1_top_age_regions.png", dpi=130)
plt.show()

# %% Cortical maps for Connectome Workbench (wb_view): mean and age t per contrast
try:
    atlas = nib.load(ac.ATLAS)
    lab = atlas.header.get_axis(0).label[0]
    key_name = {k: v[0].replace("_ROI", "") for k, v in lab.items() if k != 0}
    keys = np.asarray(atlas.get_fdata()).ravel().astype(int)
    maps, mnames = [], []
    for c in CONTRASTS:
        d = A1[A1["contrast"] == c].set_index("region")
        for col in ["t_mean", "t_age"]:
            vals = d[col].to_dict()
            maps.append([vals.get(key_name.get(k, ""), 0.0) for k in keys])
            mnames.append(f"{c}_{col}")
    img = nib.Cifti2Image(np.asarray(maps, np.float32),
                          (nib.cifti2.ScalarAxis(mnames), atlas.header.get_axis(1)))
    img.to_filename(OUT / f"A1_maps_{SAMPLE}.dscalar.nii")
    print(f"Cortical map saved: {OUT / f'A1_maps_{SAMPLE}.dscalar.nii'}")
except Exception as e:
    print(f"Cortical map not written ({e})")

print(f"\nResults in {OUT}")
