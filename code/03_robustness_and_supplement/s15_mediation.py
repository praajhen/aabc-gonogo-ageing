# -*- coding: utf-8 -*-
"""
s15_mediation.py
Mediation of the age effect on false alarms through right TPJ activation (standardised; covariates sex, site, motion).
Indirect effect a x b with a 95% percentile CI from 5000 bootstrap resamples. Primary mediator: right TPJ
NoGo vs baseline; secondary: NoGo > Go. Specified on 14 Nov 2026 before it was run.
Output: results/fmri_ageing/mediation_all/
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
import aabc_common as ac

SAMPLE = "all"              # "third" (main) or "all"
N_BOOT = 5000
SEED = 20261114
TPJ = ["R_TPOJ1", "R_STSvp", "R_PFm", "R_PGi", "R_STV", "R_PSL"]
MEDIATORS = {"R_TPJ NoGo vs baseline (primary)": "nogo_vs_base", "R_TPJ NoGo > Go (secondary)": "nogo_gt_go"}
OUT = ac.ROOT / "results" / "fmri_ageing" / f"mediation_{SAMPLE}"
OUT.mkdir(parents=True, exist_ok=True)

# %% Data (as s08)
fl = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
F = pd.read_csv(fl[-1])
F = F[F["model"] == "M0"]
subs = ac.select_sample(sorted(F["subject"].unique()), SAMPLE)
F = F[F["subject"].isin(subs) & F["region"].isin(TPJ)]
cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
trials = ac.load_trials(shuffle=False, seed=0)
P = pd.DataFrame({"fa_rate": trials[trials["is_nogo"]].groupby("subject")["false_alarm"].mean()}).reindex(subs)
P["mean_fd"] = pd.Series({s: float(np.load(cache[s])["mean_fd"]) for s in subs if s in cache})
P = P.join(ac.load_demo().set_index("subject"))
for name, con in MEDIATORS.items():
    P[con] = F[F["contrast"] == con].groupby("subject")["effect"].mean()
P = P.dropna(subset=["fa_rate", "age", "sex", "site", "mean_fd"] + list(MEDIATORS.values()))
print(f"{len(P)} participants ({SAMPLE} set), age {P['age'].min():.0f}-{P['age'].max():.0f}")

z = lambda s: (s - s.mean()) / s.std()
cov = pd.get_dummies(P[["sex", "site"]], drop_first=True).astype(float)
cov["mean_fd"] = z(P["mean_fd"])
C = (cov - cov.mean()).values
age, fa = z(P["age"]).values, z(P["fa_rate"]).values


def coefs(x, m, y, c):
    """a, b, c (total), c' (direct) by least squares."""
    one = np.ones((len(x), 1))
    a = np.linalg.lstsq(np.hstack([one, x[:, None], c]), m, rcond=None)[0][1]
    bb = np.linalg.lstsq(np.hstack([one, m[:, None], x[:, None], c]), y, rcond=None)[0]
    tot = np.linalg.lstsq(np.hstack([one, x[:, None], c]), y, rcond=None)[0][1]
    return a, bb[1], tot, bb[2]


rng = np.random.default_rng(SEED)
rows = []
for name, con in MEDIATORS.items():
    m = z(P[con]).values
    a, b, tot, direct = coefs(age, m, fa, C)
    boot = np.empty((N_BOOT, 4))
    for i in range(N_BOOT):
        idx = rng.integers(0, len(P), len(P))
        boot[i] = coefs(age[idx], m[idx], fa[idx], C[idx])
    ind = boot[:, 0] * boot[:, 1]
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    p_ind = 2 * min((ind <= 0).mean(), (ind >= 0).mean())
    rows.append({"mediator": name, "n": len(P),
                 "a (age -> TPJ)": a, "a_ci": ci(boot[:, 0]),
                 "b (TPJ -> FA | age)": b, "b_ci": ci(boot[:, 1]),
                 "total c": tot, "c_ci": ci(boot[:, 2]),
                 "direct c'": direct, "c'_ci": ci(boot[:, 3]),
                 "indirect a*b": a * b, "ind_ci": ci(ind), "p_boot": max(p_ind, 1 / N_BOOT),
                 "proportion mediated": a * b / tot if tot != 0 else np.nan})

R = pd.DataFrame(rows)
R.to_csv(OUT / "mediation_results.csv", index=False)
print(f"\nMEDIATION: age -> R_TPJ -> false-alarm rate (standardised; {N_BOOT} bootstraps)")
for _, r in R.iterrows():
    def fmt(k, c):
        return f"{r[k]: .3f} [{r[c][0]: .3f}, {r[c][1]: .3f}]"
    lines = [("a  age -> TPJ", fmt("a (age -> TPJ)", "a_ci")),
             ("b  TPJ -> FA | age", fmt("b (TPJ -> FA | age)", "b_ci")),
             ("c  total age -> FA", fmt("total c", "c_ci")),
             ("c' direct age -> FA", fmt("direct c'", "c'_ci")),
             ("indirect a*b", fmt("indirect a*b", "ind_ci") + f"   p_boot = {r['p_boot']:.4f}"),
             ("proportion mediated", f"{r['proportion mediated']:.2f}")]
    print(f"\n{r['mediator']}  (n = {r['n']})")
    for lab, val in lines:
        print(f"  {lab:22s} {val}")
print(f"\nResults in {OUT}")
