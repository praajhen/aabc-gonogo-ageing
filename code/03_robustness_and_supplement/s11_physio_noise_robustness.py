# -*- coding: utf-8 -*-
"""
s11_physio_noise_robustness.py
Robustness check: do the age effects survive removing cardiac and respiratory noise from the BOLD signal?
Refits the s05 model with 16 physiological regressors (RETROICOR, heart rate and respiration variation)
and repeats the age model of s08 (A2).
Output: results/fmri_ageing/physio_robustness_all/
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
from scipy.signal import butter, filtfilt
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
from nilearn.glm.contrasts import compute_contrast
import aabc_common as ac

SAMPLE = "all"              # "first", "second", "third" or "all"
FS = 400.0
HIGH_PASS = 0.008
N_CARD, N_RESP = 3, 4
WIN = 6.0                   # s, window for heart rate and respiration variation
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
CONTRASTS = {"nogo_gt_go": {"nogo_cr": 1, "go_hit": -1}, "nogo_vs_base": {"nogo_cr": 1}}
TYPE_MAP = {"Hit": "go_hit", "corReject": "nogo_cr", "falseAlarm": "nogo_fa"}
OUT = ac.ROOT / "results" / "fmri_ageing" / f"physio_robustness_{SAMPLE}"
OUT.mkdir(parents=True, exist_ok=True)

# %% Participants
trials = ac.load_trials(shuffle=False, seed=0)
flags = trials.groupby("subject")[["compliant", "timing_ok", "puls_ok", "resp_ok"]].first().fillna(False).astype(bool)
cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
phys_files = {}
for p in list(ac.RAW.glob(f"*/unprocessed/{ac.TASK}/LINKED_DATA/PHYSIO/Physio_combined_*.csv")) + \
         list(ac.RAW.glob(f"*_UnprocTfmri/*/unprocessed/{ac.TASK}/LINKED_DATA/PHYSIO/Physio_combined_*.csv")):
    phys_files.setdefault(p.parents[4].name, p)
cand = [s for s in cache if s in flags.index and s in phys_files and flags.loc[s, "compliant"]
        and flags.loc[s, "timing_ok"] and (flags.loc[s, "puls_ok"] or flags.loc[s, "resp_ok"])]
subs = ac.select_sample(sorted(cand), SAMPLE)
print(f"{len(subs)} participants ({SAMPLE} set) with fMRI, timing and usable pulse and/or respiration")


# %% Physiological regressors
def rising_edges(x):
    x = np.asarray(x) > 0.5
    return np.flatnonzero(x[1:] & ~x[:-1]) + 1


def volume_times(phys, n_t):
    trig = rising_edges(phys["TRIG"]) / FS
    if len(trig) >= n_t:
        return trig[:n_t]
    ext = rising_edges(phys["EXT"]) / FS
    if len(ext) >= n_t + ac.N_INIT:
        return ext[ac.N_INIT:ac.N_INIT + n_t]
    if len(trig):
        return trig[0] + np.arange(n_t) * ac.TR
    raise ValueError("no volume timing")


def hrf_like(t, kind):
    if kind == "crf":
        return 0.6 * t ** 2.7 * np.exp(-t / 1.6) - 16 / np.sqrt(2 * np.pi * 9) * np.exp(-(t - 12) ** 2 / 18)
    return 0.6 * t ** 2.1 * np.exp(-t / 1.6) - 0.0023 * t ** 3.54 * np.exp(-t / 4.25)


def convolve_tr(x, kind):
    k = hrf_like(np.arange(0, 40, ac.TR), kind)
    y = np.convolve(x - x.mean(), k)[:len(x)]
    return (y - y.mean()) / (y.std() + 1e-12)


def window_stat(t_sig, sig, t_vol, fn):
    out = np.empty(len(t_vol))
    for i, tv in enumerate(t_vol):
        m = (t_sig >= tv - WIN / 2) & (t_sig < tv + WIN / 2)
        out[i] = fn(sig[m]) if m.sum() > 2 else np.nan
    return pd.Series(out).interpolate(limit_direction="both").to_numpy()


def physio_regressors(phys, t_vol, use_card, use_resp):
    regs, names = [], []
    t = np.arange(len(phys)) / FS
    if use_card:
        clean = nk.ppg_clean(phys["PULS"].to_numpy(dtype=float, copy=True), sampling_rate=FS)
        _, info = nk.ppg_peaks(clean, sampling_rate=FS)
        pk = np.asarray(info["PPG_Peaks"]) / FS
        idx = np.searchsorted(pk, t_vol) - 1
        ok = (idx >= 0) & (idx < len(pk) - 1)
        phase = np.zeros(len(t_vol))
        phase[ok] = 2 * np.pi * (t_vol[ok] - pk[idx[ok]]) / (pk[idx[ok] + 1] - pk[idx[ok]])
        for m in range(1, N_CARD + 1):
            regs += [np.cos(m * phase), np.sin(m * phase)]
            names += [f"card_c{m}", f"card_s{m}"]
        hr = 60 / np.diff(pk)
        hr_t = window_stat(pk[1:], hr, t_vol, np.median)
        regs.append(convolve_tr(hr_t, "crf"))
        names.append("hr_crf")
    if use_resp:
        r = phys["RESP"].to_numpy(dtype=float, copy=True)
        drop = r <= 0
        if drop.any():
            r[drop] = np.interp(np.flatnonzero(drop), np.flatnonzero(~drop), r[~drop])
        b, a = butter(2, 1.0 / (FS / 2))
        r = filtfilt(b, a, r)
        hist, edges = np.histogram(r, bins=100)
        cdf = np.cumsum(hist) / hist.sum()
        rv = np.interp(t_vol, t, r)
        dr = np.interp(t_vol, t, np.gradient(r))
        phase = np.pi * cdf[np.clip(np.digitize(rv, edges) - 1, 0, 99)] * np.sign(dr)
        for m in range(1, N_RESP + 1):
            regs += [np.cos(m * phase), np.sin(m * phase)]
            names += [f"resp_c{m}", f"resp_s{m}"]
        rvar = window_stat(t, r, t_vol, np.std)
        regs.append(convolve_tr(rvar, "rrf"))
        names.append("rv_rrf")
    return np.column_stack(regs), names


# %% First level per participant: without and with physio regressors
rows, r2 = [], []
for i, sub in enumerate(subs, 1):
    d = np.load(cache[sub])
    mean_fd = float(d["mean_fd"])
    if not mean_fd <= ac.MOTION_MAX:
        continue
    names = [str(x) for x in d["names"]]
    Y = d["Y"].astype(float)
    n_t = Y.shape[0]
    Yroi = np.column_stack([np.nanmean(Y[:, [names.index(a) for a in areas if a in names]], axis=1)
                            for areas in ROIS.values()])
    tr = trials[trials["subject"] == sub]
    ev = pd.DataFrame({"onset": tr["onset_ev"].values, "duration": ac.STIM_DUR,
                       "trial_type": tr["corrRespTrialType"].map(TYPE_MAP).fillna("other").values})
    motion = d["motion"][:n_t]
    try:
        phys = pd.read_csv(phys_files[sub])
        t_vol = volume_times(phys, n_t)
        P_, pnames = physio_regressors(phys, t_vol, bool(flags.loc[sub, "puls_ok"]), bool(flags.loc[sub, "resp_ok"]))
    except Exception as e:
        print(f"{sub}: physio failed ({str(e)[:70]})")
        continue
    ft = np.arange(n_t) * ac.TR
    for label, extra, enames in [("without", motion, [f"mot{k}" for k in range(motion.shape[1])]),
                                 ("with", np.column_stack([motion, P_]),
                                  [f"mot{k}" for k in range(motion.shape[1])] + pnames)]:
        X = make_first_level_design_matrix(ft, ev, hrf_model="spm", drift_model="cosine", high_pass=HIGH_PASS,
                                           add_regs=extra, add_reg_names=enames)
        labels, results = run_glm(Yroi, X.values, noise_model="ar1")
        for cname, w in CONTRASTS.items():
            con = np.zeros(X.shape[1])
            for c, v in w.items():
                con[list(X.columns).index(c)] = v
            eff = compute_contrast(labels, results, con, stat_type="t").effect_size().ravel()
            for r, e in zip(ROIS, eff):
                rows.append({"subject": sub, "model": label, "contrast": cname, "roi": r, "effect": e,
                             "mean_fd": mean_fd})
        if label == "with":
            base = X.drop(columns=pnames).values
            for k, r in enumerate(ROIS):
                rss0 = np.sum((Yroi[:, k] - base @ np.linalg.lstsq(base, Yroi[:, k], rcond=None)[0]) ** 2)
                rss1 = np.sum((Yroi[:, k] - X.values @ np.linalg.lstsq(X.values, Yroi[:, k], rcond=None)[0]) ** 2)
                r2.append({"subject": sub, "roi": r, "delta_r2_pct": 100 * (rss0 - rss1) / np.sum((Yroi[:, k] - Yroi[:, k].mean()) ** 2),
                           "n_physio_regs": len(pnames)})
    if i % 50 == 0:
        print(f"{i}/{len(subs)} done")

F = pd.DataFrame(rows)
F.to_csv(OUT / "first_level_physio.csv", index=False)
R2 = pd.DataFrame(r2)
print(f"\n{F['subject'].nunique()} participants analysed; physio regressors per participant: "
      f"median {R2.groupby('subject')['n_physio_regs'].first().median():.0f}")
print("Extra BOLD variance explained by physio regressors (% of total, median over participants):")
print(R2.groupby("roi")["delta_r2_pct"].median().round(2).to_string())

# %% Group: same model as s08 A2
demo = ac.load_demo().set_index("subject")


def z(s):
    return (s - s.mean()) / s.std()


res = []
for tid, roi, con in TESTS:
    for label in ["without", "with"]:
        d = F[(F["model"] == label) & (F["contrast"] == con) & (F["roi"] == roi)].set_index("subject")
        d = d.join(demo).dropna(subset=["effect", "age", "sex", "site"])
        a = z(d["age"])
        X = pd.DataFrame({"age": a, "age2": a ** 2, "mean_fd": z(d["mean_fd"])}, index=d.index)
        X = X.join(pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))
        fit = sm.OLS(d["effect"].values, sm.add_constant((X - X.mean()).values)).fit()
        ci = fit.conf_int()[1]
        res.append({"test": tid, "roi": roi, "contrast": con, "physio": label, "n": len(d),
                    "age_slope": fit.params[1], "ci_low": ci[0], "ci_high": ci[1],
                    "t_age": fit.tvalues[1], "p_age": fit.pvalues[1]})
R = pd.DataFrame(res)
R.to_csv(OUT / "physio_robustness_age.csv", index=False)
pd.set_option("display.width", 200)
print("\nAge slope (% signal change per SD of age) without vs with physiological noise regressors")
print(R.round(4).to_string(index=False))
print(f"\nResults in {OUT}")
