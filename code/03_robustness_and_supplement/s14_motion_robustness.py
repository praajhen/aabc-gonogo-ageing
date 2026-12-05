# -*- coding: utf-8 -*-
"""
s14_motion_robustness.py
Head-motion check. Framewise displacement is computed from the realignment parameters (50 mm head radius), then the
age model of s08 is refitted (A) as before, (B) with the percentage of volumes above 0.5 mm as covariate,
(C) excluding participants with more than 10% of such volumes.
Output: results/sample_description/motion_robustness.csv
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
import aabc_common as ac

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
FD_THRESHOLD = 0.5        # mm
MAX_HIGH_MOTION = 10.0    # percent of volumes above the threshold, for exclusion in C
OUT = ac.ROOT / "results" / "sample_description"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)


# %% Helpers
def z(s):
    return (s - s.mean()) / s.std()


def framewise_displacement(motion):
    """motion: (volumes x >=6) realignment parameters; translations mm, rotations degrees."""
    d = np.abs(np.diff(np.asarray(motion)[:, :6], axis=0))
    return d[:, :3].sum(1) + 50.0 * np.deg2rad(d[:, 3:6]).sum(1)


def design(d, extra=None):
    a = z(d["age"])
    X = pd.DataFrame({"age": a, "age2": a ** 2, "mean_fd": z(d["mean_fd"])}, index=d.index)
    if extra is not None:
        X["high_motion"] = z(d[extra])
    X = X.join(pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))
    return X - X.mean()


def age_fit(y, d, extra=None):
    ok = y.notna()
    y, d = y[ok], d[ok]
    fit = sm.OLS(y.values, sm.add_constant(design(d, extra).values)).fit()
    ci = fit.conf_int()[1]
    return {"n": len(y), "slope": fit.params[1], "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues[1]}


# %% Data (same as s08 with SAMPLE "all")
fl = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
if not fl:
    raise SystemExit("Run s05 first (first_level_all.csv not found)")
F = pd.read_csv(fl[-1])
F = F[F["model"] == "M0"]
subs = ac.select_sample(sorted(F["subject"].unique()), "all")
F = F[F["subject"].isin(subs)]

mean_fd, pct_high, max_fd = {}, {}, {}
for f in ac.REGION_CACHE.glob("*.npz"):
    if f.stem in subs:
        c = np.load(f)
        fd = framewise_displacement(c["motion"])
        mean_fd[f.stem] = float(c["mean_fd"])
        pct_high[f.stem] = 100.0 * float((fd > FD_THRESHOLD).mean())
        max_fd[f.stem] = float(fd.max())
P = pd.DataFrame({"mean_fd": pd.Series(mean_fd), "pct_high": pd.Series(pct_high), "max_fd": pd.Series(max_fd)})
P = P.reindex(pd.Index(subs, name="subject"))
P = P.join(ac.load_demo().set_index("subject"))
P = P.dropna(subset=["age", "sex", "site", "mean_fd"])
P["log_pct_high"] = np.log1p(P["pct_high"])
print(f"{len(P)} participants. Volumes with FD > {FD_THRESHOLD} mm: median {P['pct_high'].median():.1f}%, "
      f"90th percentile {P['pct_high'].quantile(0.9):.1f}%, max {P['pct_high'].max():.1f}%")
print(f"Correlation of % high-motion volumes with age: r = {P['pct_high'].corr(P['age']):.2f}")
keep = P["pct_high"] <= MAX_HIGH_MOTION
print(f"Excluded in C (> {MAX_HIGH_MOTION:.0f}% volumes above FD {FD_THRESHOLD} mm): {(~keep).sum()} participants")

wide = {c: F[F["contrast"] == c].pivot(index="subject", columns="region", values="effect").reindex(P.index)
        for c in CONTRASTS}

# %% Refit
rows = []
for c, w in wide.items():
    for r, areas in ROIS.items():
        y = w[[a for a in areas if a in w.columns]].mean(axis=1)
        for label, yy, dd, extra in [("A baseline (as s08)", y, P, None),
                                     ("B + % high-motion volumes", y, P, "log_pct_high"),
                                     ("C excluding >10% high-motion volumes", y[keep], P[keep], None)]:
            rows.append({"contrast": c, "roi": r, "model": label, **age_fit(yy, dd, extra)})
R = pd.DataFrame(rows)
R.to_csv(OUT / "motion_robustness.csv", index=False)

main = R[(R["contrast"] == "nogo_vs_base") & R["roi"].isin(["R_TPJ", "L_sensorimotor"]) |
         (R["contrast"] == "nogo_gt_go") & R["roi"].isin(["R_IFG", "preSMA", "R_insula", "ACC"])]
print("\nLinear age slope per SD of age (the key outcomes)")
print(main.round(3).to_string(index=False))
print(f"\nSaved {OUT / 'motion_robustness.csv'}")
