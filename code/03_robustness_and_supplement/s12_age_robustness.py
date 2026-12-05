# -*- coding: utf-8 -*-
"""
s12_age_robustness.py
Robustness of the age effects (age model of s08, A2): (A) HRF with time and dispersion derivatives,
(B) cortical thickness and grey-matter volume as covariates, (C) Go response time and false-alarm rate as covariates.
Output: results/fmri_ageing/age_robustness_all/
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
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
import aabc_common as ac

SAMPLE = "all"              # "first", "second", "third" or "all"
HIGH_PASS = 0.008
IDP_DIR = ac.NONIMAGING / "AABC_Release2_StructuralIDPs" / "AABC_Release2_StructuralIDPs"
ROIS = {
    "R_IFG": ["R_44", "R_45", "R_IFJa", "R_IFJp", "R_IFSa", "R_IFSp", "R_47l", "R_p47r"],
    "preSMA": ["L_SCEF", "R_SCEF", "L_6ma", "R_6ma"],
    "R_insula": ["R_AVI", "R_AAIC", "R_MI", "R_FOP4", "R_FOP5"],
    "ACC": ["L_a32pr", "R_a32pr", "L_p32pr", "R_p32pr", "L_a24pr", "R_a24pr", "L_24dd", "R_24dd"],
    "L_sensorimotor": ["L_1", "L_2", "L_3b", "L_4", "L_OP1"],
    "R_TPJ": ["R_TPOJ1", "R_STSvp", "R_PFm", "R_PGi", "R_STV", "R_PSL"],
}
TESTS = [("T1", r, "nogo_gt_go") for r in ["R_IFG", "preSMA", "R_insula", "ACC"]] + \
        [("T2", "L_sensorimotor", "nogo_vs_base"), ("T3", "R_TPJ", "nogo_vs_base")]
TYPE_MAP = {"Hit": "go_hit", "corReject": "nogo_cr", "falseAlarm": "nogo_fa"}
OUT = ac.ROOT / "results" / "fmri_ageing" / f"age_robustness_{SAMPLE}"
OUT.mkdir(parents=True, exist_ok=True)

# %% Participants, behaviour, demographics (as s08)
fl = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
F = pd.read_csv(fl[-1])
F = F[F["model"] == "M0"]
subs = ac.select_sample(sorted(F["subject"].unique()), SAMPLE)
F = F[F["subject"].isin(subs)]
cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
trials = ac.load_trials(shuffle=False, seed=0)
hits = trials[trials["hit"] & trials["rt"].between(ac.RT_MIN, ac.RT_MAX)]
P = pd.DataFrame({"go_rt_log": hits.groupby("subject")["log_rt"].mean(),
                  "fa_rate": trials[trials["is_nogo"]].groupby("subject")["false_alarm"].mean()}).reindex(subs)
P["mean_fd"] = pd.Series({s: float(np.load(cache[s])["mean_fd"]) for s in subs if s in cache})
P = P.join(ac.load_demo().set_index("subject")).dropna(subset=["age", "sex", "site", "mean_fd"])
print(f"{len(P)} participants ({SAMPLE} set)")

main = {}
for tid, roi, con in TESTS:
    w = F[(F["contrast"] == con) & F["region"].isin(ROIS[roi])].groupby("subject")["effect"].mean()
    main[(roi, con)] = w.reindex(P.index)


# %% Group model
def z(s):
    return (s - s.mean()) / s.std()


def age_fit(y, extra=None):
    y = y.dropna()
    d = P.loc[y.index]
    if extra is not None:
        e = extra.reindex(y.index)
        keep = e.notna().all(axis=1)
        y, d, e = y[keep], d[keep], e[keep]
    a = z(d["age"])
    X = pd.DataFrame({"age": a, "age2": a ** 2, "mean_fd": z(d["mean_fd"])}, index=y.index)
    if extra is not None:
        for c in e.columns:
            X[c] = z(e[c])
    X = X.join(pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))
    fit = sm.OLS(y.values, sm.add_constant((X - X.mean()).values)).fit()
    ci = fit.conf_int()[1]
    return {"n": len(y), "age_slope": fit.params[1], "ci_low": ci[0], "ci_high": ci[1],
            "t_age": fit.tvalues[1], "p_age": fit.pvalues[1]}


res = []
for tid, roi, con in TESTS:
    res.append({"check": "main (as s08)", "test": tid, "roi": roi, "contrast": con, **age_fit(main[(roi, con)])})

# %% B) Atrophy: ROI thickness and grey-matter volume / ICV
try:
    def idp(name):
        x = pd.read_csv(IDP_DIR / name)
        x = x.rename(columns={x.columns[0]: "id"})
        x["subject"] = x["id"].astype(str) + "_MR"
        return x.set_index("subject")
    thick, vol = idp("Cortical_Areal_Thicknesses.csv"), idp("Cortical_Areal_Volumes.csv")
    aseg = pd.read_csv(IDP_DIR / "asegstats.csv").set_index("Session")
    icv = aseg["EstimatedTotalIntraCranialVol"]
    print(f"Structural IDPs found for {thick.index.isin(P.index).sum()} of {len(P)} participants")
    for tid, roi, con in TESTS:
        cols = [f"{a}_ROI" for a in ROIS[roi] if f"{a}_ROI" in thick.columns]
        th = thick[cols].mean(axis=1).rename("thickness")
        vo = (vol[cols].sum(axis=1) / icv.reindex(vol.index)).rename("volume_icv")
        for label, extra in [("+ ROI thickness", th.to_frame()), ("+ ROI volume / ICV", vo.to_frame()),
                             ("+ thickness and volume", pd.concat([th, vo], axis=1))]:
            res.append({"check": label, "test": tid, "roi": roi, "contrast": con,
                        **age_fit(main[(roi, con)], extra)})
except Exception as e:
    print(f"Atrophy check skipped ({e})")

# %% C) Performance
for tid, roi, con in TESTS:
    res.append({"check": "+ Go RT and false-alarm rate", "test": tid, "roi": roi, "contrast": con,
                **age_fit(main[(roi, con)], P[["go_rt_log", "fa_rate"]])})

# %% A) HRF shape: refit with time and dispersion derivatives
rows = []
for i, sub in enumerate(P.index, 1):
    d = np.load(cache[sub])
    names = [str(x) for x in d["names"]]
    Y = d["Y"].astype(float)
    n_t = Y.shape[0]
    Yroi = np.column_stack([np.nanmean(Y[:, [names.index(a) for a in areas if a in names]], axis=1)
                            for areas in ROIS.values()])
    if np.isnan(Yroi).any():
        continue
    tr = trials[trials["subject"] == sub]
    ev = pd.DataFrame({"onset": tr["onset_ev"].values, "duration": ac.STIM_DUR,
                       "trial_type": tr["corrRespTrialType"].map(TYPE_MAP).fillna("other").values})
    motion = d["motion"][:n_t]
    ft = np.arange(n_t) * ac.TR
    for hrf in ["spm", "spm + derivative + dispersion"]:
        X = make_first_level_design_matrix(ft, ev, hrf_model=hrf, drift_model="cosine", high_pass=HIGH_PASS,
                                           add_regs=motion, add_reg_names=[f"mot{k}" for k in range(motion.shape[1])])
        B = np.linalg.lstsq(X.values, Yroi, rcond=None)[0]
        cols = list(X.columns)
        beta = lambda c: B[cols.index(c)] if c in cols else np.zeros(len(ROIS))
        for cond in ["go_hit", "nogo_cr"]:
            b0 = beta(cond)
            if hrf == "spm":
                amp = {"canonical-only model": b0}
            else:
                bd, bs = beta(f"{cond}_derivative"), beta(f"{cond}_dispersion")
                amp = {"derivative model, canonical": b0,
                       "derivative model, boosted": np.sign(b0) * np.sqrt(b0 ** 2 + bd ** 2 + bs ** 2)}
            for label, v in amp.items():
                for r, x in zip(ROIS, v):
                    rows.append({"subject": sub, "model": label, "cond": cond, "roi": r, "beta": x})
    if i % 100 == 0:
        print(f"HRF refit {i}/{len(P)}")
H = pd.DataFrame(rows).pivot_table(index=["subject", "model", "roi"], columns="cond", values="beta").reset_index()
H["nogo_vs_base"], H["nogo_gt_go"] = H["nogo_cr"], H["nogo_cr"] - H["go_hit"]
H.to_csv(OUT / "hrf_refit_betas.csv", index=False)
for label in ["canonical-only model", "derivative model, canonical", "derivative model, boosted"]:
    for tid, roi, con in TESTS:
        y = H[(H["model"] == label) & (H["roi"] == roi)].set_index("subject")[con]
        res.append({"check": f"HRF: {label} (OLS refit)", "test": tid, "roi": roi, "contrast": con, **age_fit(y)})

# %% Output
R = pd.DataFrame(res)
R.to_csv(OUT / "age_robustness.csv", index=False)
pd.set_option("display.width", 220)
for tid in ["T2", "T3", "T1"]:
    print(f"\n{tid}: age slope (per SD of age) under each check")
    print(R[R["test"] == tid][["check", "roi", "n", "age_slope", "ci_low", "ci_high", "t_age", "p_age"]]
          .round(4).to_string(index=False))
print(f"\nResults in {OUT}")
