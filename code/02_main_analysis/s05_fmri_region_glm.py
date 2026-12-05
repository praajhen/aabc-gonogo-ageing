# -*- coding: utf-8 -*-
"""
s05_fmri_region_glm.py
First-level GLM per region: Go hit, NoGo correct rejection, false alarm and other trials (0.6 s events, canonical
HRF, 12 motion regressors, cosine drift, AR(1)). Contrasts: NoGo > Go, Go vs baseline, NoGo vs baseline.
Group level: NoGo > Go in all regions (FDR) and in the ROIs.
Inputs: derivatives/fmri_region_cache (s01), trial table and QC table (s02)
Outputs: derivatives/fmri_glm/, results/fmri/REAL/first_level_all.csv
"""

# %% Settings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
from nilearn.glm.contrasts import compute_contrast
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection
import matplotlib.pyplot as plt
import sys
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import aabc_common as ac

ROOT, RAW, ATLAS, TASK, TR, STIM_DUR = ac.ROOT, ac.RAW, ac.ATLAS, ac.TASK, ac.TR, ac.STIM_DUR
HIGH_PASS = 0.008      # Hz, cosine drift
SHUFFLE = False
SEED = 20261110

OUT_SUB = ROOT / "derivatives" / "fmri_glm"
OUT_GRP = ROOT / "results" / "fmri" / "REAL"
OUT_SUB.mkdir(parents=True, exist_ok=True)
OUT_GRP.mkdir(parents=True, exist_ok=True)

# Predefined ROIs as lists of HCP-MMP1.0 areas (names without "_ROI")
ROIS = {
    "R_IFG": ["R_44", "R_45", "R_IFJa", "R_IFJp", "R_IFSa", "R_IFSp", "R_47l", "R_p47r"],
    "preSMA": ["L_SCEF", "R_SCEF", "L_6ma", "R_6ma"],
    "R_insula": ["R_AVI", "R_AAIC", "R_MI", "R_FOP4", "R_FOP5"],
    "ACC": ["L_a32pr", "R_a32pr", "L_p32pr", "R_p32pr", "L_a24pr", "R_a24pr", "L_24dd", "R_24dd"],
    "L_sensorimotor": ["L_1", "L_2", "L_3b", "L_4", "L_OP1"],
    "visual": ["L_V1", "R_V1", "L_V2", "R_V2", "L_V3", "R_V3", "L_V4", "R_V4"],
    # added 10 Nov 2026 from NoGo > Go in the first 62 participants
    "R_TPJ": ["R_TPOJ1", "R_STSvp", "R_PFm", "R_PGi", "R_STV", "R_PSL"],
}

# %% Region time series from the cache made by s01 (no large brain files needed)
cache = ac.load_region_cache()
subjects = sorted(cache)
region_names = cache[subjects[0]]["names"] if subjects else []
print(f"Found {len(subjects)} participants in the region cache ({len(region_names)} regions)")

# %% Trial tables (shuffling, compliance, inclusion flags, systole) from aabc_common
trials = ac.load_trials(SHUFFLE, SEED)
qc = trials.groupby("subject")[["card_sub_ok", "resp_sub_ok", "compliant"]].first()
demo = ac.load_demo().set_index("subject")
age = demo["age"]

TYPE_MAP = {"Hit": "go_hit", "corReject": "nogo_cr", "falseAlarm": "nogo_fa"}


def make_events(tr):
    return pd.DataFrame({"onset": tr["onset_ev"].values, "duration": STIM_DUR,
                         "trial_type": tr["corrRespTrialType"].map(TYPE_MAP).fillna("other").values})


CONTRASTS = {"nogo_gt_go": {"nogo_cr": 1, "go_hit": -1},
             "go_vs_base": {"go_hit": 1},
             "nogo_vs_base": {"nogo_cr": 1}}

# %% First level per participant
all_rows = []
for i, sub in enumerate(subjects, 1):
    print(f"[{i}/{len(subjects)}] {sub}", end=" ... ")
    d = cache[sub]
    tr = trials[trials["subject"] == sub]
    if tr.empty or sub not in qc.index:
        print("no trial table / QC, skipped")
        continue
    if not bool(qc.loc[sub, "compliant"]):
        print(f"Go hit rate < {ac.GO_HIT_MIN}, skipped")
        continue
    mean_fd = d["mean_fd"]
    if not mean_fd <= ac.MOTION_MAX:
        print(f"motion {mean_fd:.2f} mm > {ac.MOTION_MAX} (or missing), skipped")
        continue
    Yr = d["Y"]
    n_reg = len(region_names)
    keep_reg = ~np.isnan(Yr).any(axis=0)
    n_t = Yr.shape[0]
    frame_times = np.arange(n_t) * TR
    motion = d["motion"][:n_t]

    if True:
        ev = make_events(tr)
        X = make_first_level_design_matrix(frame_times, ev, hrf_model="spm", drift_model="cosine",
                                           high_pass=HIGH_PASS,
                                           add_regs=motion, add_reg_names=[f"mot{k}" for k in range(motion.shape[1])])
        labels, results = run_glm(Yr[:, keep_reg], X.values, noise_model="ar1")
        for cname, weights in CONTRASTS.items():
            if not all(c in X.columns for c in weights):
                continue
            con = np.zeros(X.shape[1])
            for c, w in weights.items():
                con[list(X.columns).index(c)] = w
            c_obj = compute_contrast(labels, results, con, stat_type="t")
            eff = np.full(n_reg, np.nan); eff[keep_reg] = c_obj.effect_size().ravel()
            zz = np.full(n_reg, np.nan); zz[keep_reg] = c_obj.z_score().ravel()
            all_rows.append(pd.DataFrame({"subject": sub, "model": "M0", "contrast": cname,
                                          "region": region_names, "effect": eff, "z": zz}))
    pd.concat([r for r in all_rows if r["subject"].iloc[0] == sub]).to_csv(
        OUT_SUB / f"{sub}_region_contrasts.csv", index=False)
    print("done")

first = pd.concat(all_rows, ignore_index=True)
first["age"] = first["subject"].map(age)
first.to_csv(OUT_GRP / "first_level_all.csv", index=False)

# %% Group level: NoGo > Go
pc = first[first["contrast"] == "nogo_gt_go"].pivot(index="subject", columns="region", values="effect")
t, p = stats.ttest_1samp(pc, 0, nan_policy="omit")
sig, q = fdrcorrection(np.nan_to_num(p, nan=1.0))
pc_res = pd.DataFrame({"region": pc.columns, "mean_effect": pc.mean().values, "t": t, "p": p, "q_fdr": q})
pc_res = pc_res.sort_values("t", ascending=False)
pc_res.to_csv(OUT_GRP / "positive_control_nogo_gt_go.csv", index=False)
print(f"\nPOSITIVE CONTROL NoGo > Go ({pc.shape[0]} participants): "
      f"{int((pc_res['q_fdr'] < 0.05).sum())} of {len(pc_res)} regions FDR q < 0.05")
print(pc_res.head(15).round(3).to_string(index=False))
print("\nGo > NoGo (bottom of list; expect left sensorimotor cortex + right cerebellum):")
print(pc_res.tail(15).round(3).to_string(index=False))

print("\nACTIVATION vs BASELINE (expect visual cortex at the top):")
for c in ["go_vs_base", "nogo_vs_base"]:
    w = first[first["contrast"] == c].pivot(index="subject", columns="region", values="effect")
    tt, _ = stats.ttest_1samp(w, 0, nan_policy="omit")
    top = pd.Series(tt, index=w.columns).sort_values(ascending=False).head(10).round(1)
    print(f"  {c}: " + ", ".join(f"{k} ({v})" for k, v in top.items()))

roi_pc = {r: pc[[a for a in areas if a in pc.columns]].mean(axis=1) for r, areas in ROIS.items()}
print("\nNoGo > Go in predefined ROIs (mean effect, t, p):")
for r, v in roi_pc.items():
    tt, pp = stats.ttest_1samp(v.dropna(), 0)
    print(f"  {r:9s} n={v.notna().sum():2d}  mean={v.mean():.3f}  t={tt:.2f}  p={pp:.4f}")

# %% Figure: positive control in ROIs
fig, ax = plt.subplots(figsize=(7, 4))
vals = [roi_pc[r].dropna().values for r in ROIS]
ax.boxplot(vals)
ax.set_xticks(range(1, len(ROIS) + 1))
ax.set_xticklabels(list(ROIS))
for k, v in enumerate(vals, 1):
    ax.plot(np.random.default_rng(0).normal(k, 0.04, len(v)), v, "o", ms=4, alpha=0.6)
ax.axhline(0, color="grey", lw=0.8)
ax.set_ylabel("NoGo > Go effect (% signal change)")
ax.set_title(f"Positive control, {pc.shape[0]} participants")
fig.tight_layout()
fig.savefig(OUT_GRP / "positive_control_rois.png", dpi=120)
plt.show()
print(f"\nResults in {OUT_GRP}")
