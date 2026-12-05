# -*- coding: utf-8 -*-
"""
aabc_common.py
Shared paths, analysis settings and helper functions used by all scripts.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
# Project folder: set the AABC_ROOT environment variable, otherwise the folder above code/
ROOT = Path(os.environ.get("AABC_ROOT", Path(__file__).resolve().parent.parent))
RAW = ROOT / "data" / "AABC_R2" / "raw"
TRIALS_CSV = ROOT / "derivatives" / "trial_phase" / "ALL_CARIT_trials.csv"
QC_CSV = ROOT / "derivatives" / "qc" / "physio_qc_summary.csv"
NONIMAGING = ROOT / "data" / "AABC_R2" / "nonimaging"
ATLAS = ROOT / "data" / "atlas" / "Q1-Q6_RelatedValidation210.CorticalAreas_dil_Final_Final_Areas_Group_Colors.32k_fs_LR.dlabel.nii"

# ---------------------------------------------------------------- acquisition
TASK = "tfMRI_CARIT_PA"
TR = 0.8
N_INIT = 10
STIM_DUR = 0.6

# ---------------------------------------------------------------- analysis choices
GO_HIT_MIN = 0.70        # 4: minimum Go hit rate (task compliance)
MOTION_MAX = 0.30        # 4: maximum mean relative RMS motion (mm), fMRI only
MIN_GO_HITS = 20         # 4: minimum valid Go hits for the behavioural model
MIN_TRIALS_BIN = 5       # 4: minimum trials per phase bin per condition, fMRI
RT_MIN, RT_MAX = 0.15, 1.5   # 4: Go RT limits (s)
PAT = 0.25               # 5: assumed pulse-to-R delay (s): R-peak = pulse peak - PAT
SYSTOLE_WIN = 0.35       # 5: systole = 0 to 350 ms after estimated R-peak
SESOI = 0.01             # 8: smallest effect of interest, 1% RT modulation amplitude
ALPHA = 0.05


def load_demo():
    f = sorted(NONIMAGING.glob("AABC2_subjects_*.csv"))[-1]
    d = pd.read_csv(f)
    d["subject"] = d["id_event"] + "_MR"
    d["age"] = pd.to_numeric(d["age_open"].replace({"90 or older": "90"}), errors="coerce")
    return d[["subject", "age", "sex", "site"]]


def cardiac_systole(t_since_peak, cycle_len, pat=PAT, win=SYSTOLE_WIN):
    """True if the stimulus falls within `win` s after the estimated R-peak.
    Estimated R-peaks lie `pat` s before each pulse peak."""
    s = np.asarray(t_since_peak, float)
    c = np.asarray(cycle_len, float)
    t_since_r = s + pat                          # time since R-peak belonging to the previous pulse peak
    t_since_r = np.where(t_since_r >= c, t_since_r - c, t_since_r)   # already past the next R-peak
    out = t_since_r < win
    return np.where(np.isnan(s) | np.isnan(c), np.nan, out)


def load_trials(shuffle, seed):
    """Trial table with demographics, QC, compliance, respiratory angle and inclusion flags.
    shuffle=True permutes the cardiac and the respiratory phase information within participant."""
    tr = pd.read_csv(TRIALS_CSV)
    qc = pd.read_csv(QC_CSV)
    tr = tr.merge(load_demo(), on="subject", how="left")
    tr = tr.merge(qc[["subject", "timing_ok", "puls_ok", "resp_ok"]], on="subject", how="left")

    ins, comp = tr["resp_inspiration"], tr["resp_phase_completion"]
    tr["resp_phase_rad"] = np.where(ins == 1, np.pi * comp, np.pi + np.pi * comp)
    tr.loc[ins.isna() | comp.isna(), "resp_phase_rad"] = np.nan

    if shuffle:
        rng = np.random.default_rng(seed)
        groups = {"card": ["card_phase_rad", "t_since_ppg_peak", "cardiac_cycle_len", "card_valid"],
                  "resp": ["resp_phase_rad", "resp_inspiration"]}
        for cols in groups.values():
            for _, idx in tr.groupby("subject").groups.items():
                perm = rng.permutation(len(idx))
                tr.loc[idx, cols] = tr.loc[idx, cols].to_numpy()[perm]

    tr["is_go"] = tr["corrAns"] == "go"
    tr["is_nogo"] = tr["corrAns"] == "nogo"
    tr["hit"] = tr["corrRespTrialType"] == "Hit"
    tr["false_alarm"] = (tr["corrRespTrialType"] == "falseAlarm").astype(int)
    tr["log_rt"] = np.log(tr["rt"])

    go_rate = tr[tr["is_go"]].groupby("subject")["hit"].mean()
    tr["go_hit_rate"] = tr["subject"].map(go_rate)
    tr["compliant"] = tr["go_hit_rate"] >= GO_HIT_MIN

    flag = lambda c: tr[c].fillna(False).astype(bool)
    tr["card_sub_ok"] = flag("timing_ok") & flag("puls_ok") & tr["compliant"]
    tr["resp_sub_ok"] = flag("timing_ok") & flag("resp_ok") & tr["compliant"]
    tr["card_trial_ok"] = tr["card_sub_ok"] & flag("card_valid") & tr["card_phase_rad"].notna()
    tr["resp_trial_ok"] = tr["resp_sub_ok"] & tr["resp_phase_rad"].notna()
    tr["systole"] = cardiac_systole(tr["t_since_ppg_peak"], tr["cardiac_cycle_len"])
    tr["expiration"] = np.where(tr["resp_phase_rad"].isna(), np.nan, tr["resp_phase_rad"] >= np.pi)

    subj = tr.groupby("subject")["age"].first()
    tr["age_z"] = (tr["age"] - subj.mean()) / subj.std()
    return tr


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


# ---------------------------------------------------------------- fMRI region time series (cache)
REGION_CACHE = ROOT / "derivatives" / "fmri_region_cache"
DTSERIES = f"{TASK}_Atlas_MSMAll_hp0_clean_rclean_tclean.dtseries.nii"
MEANFILE = f"{TASK}_Atlas_MSMAll_mean.dscalar.nii"


def build_regions(dts_axis, atlas_img):
    """Region index per grayordinate (-1 = unassigned) and region names:
    360 HCP-MMP1.0 cortical areas + subcortical CIFTI structures."""
    atlas_bm = atlas_img.header.get_axis(1)
    lab_table = atlas_img.header.get_axis(0).label[0]
    atlas_vals = np.asarray(atlas_img.get_fdata()).ravel().astype(int)
    keys = [k for k in sorted(lab_table) if k != 0]
    names = [lab_table[k][0] for k in keys]
    key_to_idx = {k: i for i, k in enumerate(keys)}
    region = np.full(len(dts_axis), -1, int)
    atlas_struct = {n: (s, b) for n, s, b in atlas_bm.iter_structures()}
    for name, slc, bm in dts_axis.iter_structures():
        idx = np.arange(len(dts_axis))[slc]
        if name in atlas_struct and bm.surface_mask.any():
            a_slc, a_bm = atlas_struct[name]
            vert2key = dict(zip(a_bm.vertex, atlas_vals[a_slc]))
            region[idx] = [key_to_idx.get(vert2key.get(v, 0), -1) for v in bm.vertex]
        elif bm.volume_mask.any():
            label = name.replace("CIFTI_STRUCTURE_", "")
            if label not in names:
                names.append(label)
            region[idx] = names.index(label)
    return region, [n.replace("_ROI", "") for n in names]


def parcellate(data, region, n_reg):
    out = np.full((data.shape[0], n_reg), np.nan)
    for r in range(n_reg):
        m = region == r
        if m.any():
            out[:, r] = data[:, m].mean(axis=1)
    return out


def reduce_to_regions(dts_file, mean_file, atlas_img):
    """CIFTI dtseries -> region time series in % signal change (time x regions), region names."""
    import nibabel as nib
    dts = nib.load(dts_file)
    region, names = build_regions(dts.header.get_axis(1), atlas_img)
    Yr = parcellate(np.asarray(dts.get_fdata(dtype=np.float32)), region, len(names))
    if mean_file is not None and Path(mean_file).exists():
        mean_r = parcellate(np.asarray(nib.load(mean_file).get_fdata()), region, len(names))[0]
        if np.nanmedian(np.abs(np.nanmean(Yr, 0))) < 0.01 * np.nanmedian(mean_r):   # demeaned data
            Yr = Yr + mean_r
        Yr = 100 * (Yr / np.nanmean(Yr, axis=0) - 1)
    else:
        Yr = (Yr - np.nanmean(Yr, 0)) / np.nanstd(Yr, 0)
    return Yr.astype(np.float32), names


def load_region_cache():
    """All cached participants: {subject: dict(Y, names, motion, mean_fd)}."""
    out = {}
    for f in sorted(REGION_CACHE.glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        out[f.stem] = {"Y": d["Y"], "names": [str(x) for x in d["names"]],
                       "motion": d["motion"], "mean_fd": float(d["mean_fd"])}
    return out


# ---------------------------------------------------------------- first set / new set
FIRST_SET_FILE = ROOT / "derivatives" / "sample_split" / "first_set_ids.txt"   # local only
SECOND_SET_FILE = ROOT / "derivatives" / "sample_split" / "second_set_ids.txt"  # local only (s04)


def select_sample(subjects, sample):
    """sample = 'all'; 'first' (processed up to 11 Nov 2026); 'new' (everyone not in first, the 11 Nov
    meaning); 'second' (the participants analysed as 'new' on 11 Nov, from s04); 'third' (everyone else)."""
    if sample == "all":
        return list(subjects)
    if not FIRST_SET_FILE.exists():
        raise FileNotFoundError("first_set_ids.txt missing: run s03_save_first_set.py once")
    first = set(FIRST_SET_FILE.read_text().split())
    if sample == "first":
        return [s for s in subjects if s in first]
    if sample == "new":
        return [s for s in subjects if s not in first]
    if not SECOND_SET_FILE.exists():
        raise FileNotFoundError("second_set_ids.txt missing: run s04_save_second_set.py once")
    second = set(SECOND_SET_FILE.read_text().split())
    if sample == "second":
        return [s for s in subjects if s in second]
    if sample == "third":
        return [s for s in subjects if s not in first and s not in second]
    raise ValueError(f"unknown sample: {sample}")


# ---------------------------------------------------------------- handedness (Edinburgh score, -100 left to +100 right)
NONIMG_XL = NONIMAGING / "AABC_Release2_Non-imaging_Data-XL.csv"
HAND_COL = "iihand_edinburgh"
RIGHT_HANDED_MIN = 40        # Oldfield convention: score >= +40 = right-handed


def load_handedness():
    """Edinburgh score per participant (first non-missing value over visits), indexed like our subjects
    (e.g. HCA1234567_V1_MR -> looked up by HCA1234567)."""
    short = lambda c: c.split(" - ")[0].strip()
    head = pd.read_csv(NONIMG_XL, nrows=0).columns
    ids = [c for c in head if short(c) in ("subject", "src_subject_id", "subject_id", "id_event")]
    hand = [c for c in head if short(c) == HAND_COL]
    if not ids or not hand:
        raise KeyError(f"ID or {HAND_COL} column not found; first columns: {list(head[:8])}")
    idc = sorted(ids, key=lambda c: short(c) == "id_event")[0]      # prefer a subject column over id_event
    d = pd.read_csv(NONIMG_XL, usecols=[idc, hand[0]], low_memory=False)
    d.columns = ["id", "edinburgh"]
    d["participant"] = d["id"].astype(str).str.split("_").str[0]
    d["edinburgh"] = pd.to_numeric(d["edinburgh"], errors="coerce")
    return d.dropna(subset=["edinburgh"]).groupby("participant")["edinburgh"].first()


# ---------------------------------------------------------------- blood-pressure / cardiovascular medication (counts)
MED_COLS = ["BP_MEDS", "CARDIOVASCULAR_MEDS"]


def load_cardio_meds():
    """BP_MEDS and CARDIOVASCULAR_MEDS per scan session (index like HCA1234567_V1_MR), taken from the
    matching visit event when an event ID column exists."""
    short = lambda c: c.split(" - ")[0].strip()
    head = pd.read_csv(NONIMG_XL, nrows=0).columns
    ev = [c for c in head if short(c) == "id_event"]
    sb = [c for c in head if short(c) in ("subject", "src_subject_id", "subject_id")]
    meds = [c for c in head if short(c) in MED_COLS]
    if not meds or not (ev or sb):
        raise KeyError(f"medication or ID column not found; first columns: {list(head[:8])}")
    idc = (ev or sb)[0]
    d = pd.read_csv(NONIMG_XL, usecols=[idc] + meds, low_memory=False)
    d.columns = ["id"] + [short(c) for c in meds]
    for c in MED_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=MED_COLS, how="all")
    if ev:
        d["subject"] = d["id"].astype(str) + "_MR"
        return d.groupby("subject")[MED_COLS].first()
    d["participant"] = d["id"].astype(str).str.split("_").str[0]
    return d.groupby("participant")[MED_COLS].first()
