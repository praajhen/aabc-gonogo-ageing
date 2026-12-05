# -*- coding: utf-8 -*-
"""
s17_subsample_interaction.py
Do the age slopes differ between the discovery and replication subsamples?
outcome ~ age + sex + site (+ age^2 and motion for fMRI) + subsample + age x subsample, for 7 ROIs x 3 contrasts
and the Go heart rate rise.
Output: results/sample_description/subsample_age_interaction.csv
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
OUT = ac.ROOT / "results" / "sample_description"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)


# %% Helpers
def z(s):
    return (s - s.mean()) / s.std()


def design(d, quad, motion):
    """Covariates from the full sample (age is z-scored once, in the full sample)."""
    X = pd.DataFrame({"age": z(d["age"])}, index=d.index)
    if quad:
        X["age2"] = X["age"] ** 2
    if motion:
        X["mean_fd"] = z(d["mean_fd"])
    return X.join(pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))


def fit_ols(y, X):
    X = X.loc[:, X.std() > 0]            # drop a column that is constant in this subset
    X = X - X.mean()
    return sm.OLS(y.values, sm.add_constant(X)).fit()


def compare(y, d, quad, motion, label):
    """y: outcome indexed like d (has columns age, sex, site, mean_fd, group)."""
    ok = y.notna()
    y, d = y[ok], d[ok]
    X = design(d, quad, motion)
    g = (d["group"] == "replication").astype(float)
    row = {"outcome": label, "n_discovery": int((g == 0).sum()), "n_replication": int((g == 1).sum())}
    for name, sel in [("discovery", g == 0), ("replication", g == 1)]:
        f = fit_ols(y[sel], X[sel])
        ci = f.conf_int().loc["age"]
        row.update({f"slope_{name}": f.params["age"], f"ci_low_{name}": ci[0], f"ci_high_{name}": ci[1],
                    f"p_{name}": f.pvalues["age"]})
    Xi = X.copy()
    Xi["group"] = g - g.mean()
    Xi["age_x_group"] = Xi["age"] * Xi["group"]
    f = fit_ols(y, Xi)
    ci = f.conf_int().loc["age_x_group"]
    row.update({"interaction": f.params["age_x_group"], "int_ci_low": ci[0], "int_ci_high": ci[1],
                "int_t": f.tvalues["age_x_group"], "int_p": f.pvalues["age_x_group"]})
    return row


# %% Group labels
def label_groups(index):
    index = list(index)
    disc = set(ac.select_sample(index, "first")) | set(ac.select_sample(index, "second"))
    rep = set(ac.select_sample(index, "third"))
    return pd.Series({s: ("discovery" if s in disc else "replication" if s in rep else np.nan) for s in index})


# %% fMRI (same data and inclusion as s08 with SAMPLE "all")
fl = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
if not fl:
    raise SystemExit("Run s05 first (first_level_all.csv not found)")
F = pd.read_csv(fl[-1])
F = F[F["model"] == "M0"]
subs = ac.select_sample(sorted(F["subject"].unique()), "all")
F = F[F["subject"].isin(subs)]
motion = {f.stem: float(np.load(f)["mean_fd"]) for f in ac.REGION_CACHE.glob("*.npz") if f.stem in subs}
P = pd.DataFrame(index=pd.Index(subs, name="subject"))
P["mean_fd"] = pd.Series(motion)
P = P.join(ac.load_demo().set_index("subject"))
P = P.dropna(subset=["age", "sex", "site", "mean_fd"])
P["group"] = label_groups(P.index)
P = P.dropna(subset=["group"])
print(f"fMRI: {len(P)} participants; discovery {(P['group'] == 'discovery').sum()}, "
      f"replication {(P['group'] == 'replication').sum()}")

rows = []
for c in CONTRASTS:
    w = F[F["contrast"] == c].pivot(index="subject", columns="region", values="effect").reindex(P.index)
    for r, areas in ROIS.items():
        y = w[[a for a in areas if a in w.columns]].mean(axis=1)
        rows.append(compare(y, P, quad=True, motion=True, label=f"fMRI {r} {c}"))

# %% Heart rate: Go speed-up (2-3 s minus 0-0.5 s)
fir_f = ac.ROOT / "results" / "heart_rate" / "E1_heart_rate_response_all" / "fir_curves_all.csv"
if fir_f.exists():
    fir = pd.read_csv(fir_f)
    go = fir[fir["cond"] == "go_hit"]
    up = go[go["lag"].between(2.0, 3.0)].groupby("subject")["hr_change"].mean() - \
        go[go["lag"].between(0.0, 0.5)].groupby("subject")["hr_change"].mean()
    H = pd.DataFrame({"y": up}).join(ac.load_demo().set_index("subject")[["age", "sex", "site"]])
    H = H.dropna()
    H["group"] = label_groups(H.index)
    H = H.dropna(subset=["group"])
    print(f"Heart rate: {len(H)} participants; discovery {(H['group'] == 'discovery').sum()}, "
          f"replication {(H['group'] == 'replication').sum()}")
    rows.append(compare(H["y"], H, quad=False, motion=False, label="heart rate Go speed-up (bpm)"))
else:
    print("fir_curves_all.csv not found: heart-rate row skipped (run s06 first)")

# %% Save
R = pd.DataFrame(rows)
R["int_p_holm"] = ac.holm(R["int_p"])
R.to_csv(OUT / "subsample_age_interaction.csv", index=False)
show = ["outcome", "n_discovery", "n_replication", "slope_discovery", "slope_replication", "interaction",
        "int_t", "int_p", "int_p_holm"]
print("\nAge x subsample interaction (slopes per SD of age; interaction = replication minus discovery)")
print(R[show].round(3).to_string(index=False))
main = R[R["outcome"].isin(["fMRI R_TPJ nogo_vs_base", "fMRI L_sensorimotor nogo_vs_base",
                            "heart rate Go speed-up (bpm)"])]
print("\nMain outcomes with 95% CI of the slope in each subsample")
print(main[["outcome", "slope_discovery", "ci_low_discovery", "ci_high_discovery",
            "slope_replication", "ci_low_replication", "ci_high_replication"]].round(3).to_string(index=False))
print(f"\nSaved {OUT / 'subsample_age_interaction.csv'}")
