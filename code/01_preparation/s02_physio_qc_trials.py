# -*- coding: utf-8 -*-
"""
s02_physio_qc_trials.py
Timing checks, pulse and respiration quality, and a trial table for every participant (CARIT run).
Outputs: derivatives/trial_phase/ALL_CARIT_trials.csv, derivatives/qc/physio_qc_summary.csv, results/qc/batch/ (QC figures)
"""

# %% Settings
import os
from pathlib import Path
import numpy as np
import pandas as pd
import neurokit2 as nk
import matplotlib
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("AABC_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "AABC_R2" / "raw"
TASK = "tfMRI_CARIT_PA"
FS = 400.0
TR = 0.8
N_INIT = 10
EDGE_S = 1.0          # ignore PPG peaks within this many seconds of the recording edges
BAD_IBI_FRAC = 0.30   # beat flagged if IBI deviates > 30% from local median

OUT_TR = ROOT / "derivatives" / "trial_phase"
OUT_QC = ROOT / "derivatives" / "qc"
FIG_QC = ROOT / "results" / "qc" / "batch"
for p in (OUT_TR, OUT_QC, FIG_QC):
    p.mkdir(parents=True, exist_ok=True)

# Unprocessed data can sit in RAW/<SUB>_UnprocTfmri/<SUB>/unprocessed or in RAW/<SUB>/unprocessed
UNPROC_DIRS = {}
for p in list(RAW.glob("*/unprocessed")) + list(RAW.glob("*_UnprocTfmri/*/unprocessed")):
    UNPROC_DIRS.setdefault(p.parent.name, p)
subjects = sorted(UNPROC_DIRS)
print(f"Found {len(subjects)} participants with Task fMRI Unprocessed")


# %% Helper functions
def rising_edges(x):
    x = np.asarray(x) > 0.5
    return np.flatnonzero(x[1:] & ~x[:-1]) + 1


def local_bad(ibi):
    med = pd.Series(ibi).rolling(11, center=True, min_periods=1).median().values
    return np.abs(ibi - med) > BAD_IBI_FRAC * med


def process_subject(sub):
    qc = {"subject": sub}
    unproc = UNPROC_DIRS[sub] / TASK
    if not unproc.exists():
        qc["status"] = "no CARIT run"
        return qc, None
    phys_files = list((unproc / "LINKED_DATA" / "PHYSIO").glob("Physio_combined_*.csv"))
    wide_files = list((unproc / "LINKED_DATA" / "PSYCHOPY").glob("CARIT_*_wide.csv"))
    qc["physio_file"] = len(phys_files) == 1
    qc["psychopy_file"] = len(wide_files) == 1
    if not (qc["physio_file"] and qc["psychopy_file"]):
        qc["status"] = "missing file"
        return qc, None

    physio = pd.read_csv(phys_files[0])
    n = len(physio)
    t = np.arange(n) / FS

    # --- timing
    ext_on = rising_edges(physio["EXT"])
    trig_on = rising_edges(physio["TRIG"])
    qc["n_ext"] = len(ext_on)
    qc["n_trig"] = len(trig_on)
    qc["trig_interval"] = np.median(np.diff(trig_on)) / FS if len(trig_on) > 1 else np.nan
    qc["ext_trig_gap"] = (trig_on[0] - ext_on[0]) / FS if len(ext_on) and len(trig_on) else np.nan
    if len(ext_on) == 290 + N_INIT:
        t_ext0 = ext_on[0] / FS
        qc["timing_source"] = "EXT"
    elif len(trig_on) >= 290:
        t_ext0 = trig_on[0] / FS - N_INIT * TR     # EXT missing: TRIG starts 10 TRs (8.0 s) after EXT
        qc["timing_source"] = "TRIG-8s"
    else:
        t_ext0 = np.nan
        qc["timing_source"] = "none"
    qc["timing_ok"] = (qc["n_trig"] in (290, 291) and abs(qc["trig_interval"] - TR) < 0.01
                       and np.isfinite(t_ext0)
                       and (qc["timing_source"] == "TRIG-8s" or abs(qc["ext_trig_gap"] - N_INIT * TR) < 0.05))

    # --- pulse
    puls = physio["PULS"].astype(float).values
    qc["puls_present"] = np.std(puls) > 0
    peaks = np.array([], int)
    ppg_clean = puls
    if qc["puls_present"]:
        ppg_clean = nk.ppg_clean(puls, sampling_rate=FS)
        _, info = nk.ppg_peaks(ppg_clean, sampling_rate=FS)
        peaks = np.asarray(info["PPG_Peaks"])
        peaks = peaks[(peaks > EDGE_S * FS) & (peaks < n - EDGE_S * FS)]
    if len(peaks) > 10:
        ibi = np.diff(peaks) / FS
        bad = local_bad(ibi)
        qc["n_peaks"] = len(peaks)
        qc["hr_mean"] = 60 / ibi.mean()
        qc["pct_bad_ibi"] = 100 * bad.mean()
        qc["puls_ok"] = (40 <= qc["hr_mean"] <= 120) and qc["pct_bad_ibi"] < 5
    else:
        ibi, bad = np.array([]), np.array([], bool)
        qc["puls_ok"] = False

    # --- respiration
    resp = physio["RESP"].astype(float).values
    qc["resp_present"] = (np.std(resp) > 0) and (len(np.unique(resp)) > 10)
    if qc["resp_present"]:
        drop = resp <= 0                                     # single-sample dropouts to 0
        qc["pct_resp_dropout"] = 100 * drop.mean()
        qc["pct_resp_clipped"] = 100 * (resp >= resp.max()).mean() if resp.max() >= 4095 else 0.0
        if drop.any() and (~drop).sum() > 10:
            good = np.flatnonzero(~drop)
            resp = resp.copy()
            resp[drop] = np.interp(np.flatnonzero(drop), good, resp[good])
    rsp_phase = rsp_comp = None
    if qc["resp_present"]:
        try:
            rsp_df, _ = nk.rsp_process(resp, sampling_rate=FS)
            qc["resp_rate_mean"] = float(np.nanmean(rsp_df["RSP_Rate"]))
            qc["resp_ok"] = 6 <= qc["resp_rate_mean"] <= 30
            rsp_phase = rsp_df["RSP_Phase"].values
            rsp_comp = rsp_df["RSP_Phase_Completion"].values
        except Exception as e:
            qc["resp_ok"] = False
            qc["resp_error"] = str(e)[:80]
    else:
        qc["resp_ok"] = False

    # --- trials
    wide = pd.read_csv(wide_files[0])
    tr = wide[wide["shapeStartTime"].notna()].copy()
    tr["rt"] = tr["trialResp.firstRt"] - tr["shapeStartTime"]
    tr["onset_physio"] = t_ext0 + tr["shapeStartTime"]
    tr["onset_ev"] = tr["shapeStartTime"] - N_INIT * TR
    qc["n_trials"] = len(tr)
    qc["n_nogo"] = int((tr["corrAns"] == "nogo").sum())
    qc["n_falseAlarm"] = int((tr["corrRespTrialType"] == "falseAlarm").sum())
    qc["hit_rt_ms"] = 1000 * tr.loc[tr["corrRespTrialType"] == "Hit", "rt"].mean()

    phase, since, cyc, valid = [], [], [], []
    for s_on in tr["onset_physio"].values * FS:
        k = np.searchsorted(peaks, s_on) - 1
        if k < 0 or k + 1 >= len(peaks):
            phase.append(np.nan); since.append(np.nan); cyc.append(np.nan); valid.append(False)
            continue
        c = (peaks[k + 1] - peaks[k]) / FS
        s = (s_on - peaks[k]) / FS
        phase.append(2 * np.pi * s / c); since.append(s); cyc.append(c)
        valid.append(not bad[k])
    tr["card_phase_rad"] = phase
    tr["t_since_ppg_peak"] = since
    tr["cardiac_cycle_len"] = cyc
    tr["card_valid"] = np.array(valid) & qc["puls_ok"]
    qc["pct_trials_card_valid"] = 100 * tr["card_valid"].mean()

    if rsp_phase is not None:
        idx = np.clip(np.round(tr["onset_physio"].values * FS).astype(int), 0, n - 1)
        tr["resp_inspiration"] = rsp_phase[idx]
        tr["resp_phase_completion"] = rsp_comp[idx]
    else:
        tr["resp_inspiration"] = np.nan
        tr["resp_phase_completion"] = np.nan
    tr["resp_valid"] = qc["resp_ok"]

    keep = ["trialNum", "stim", "corrAns", "prepotency", "corrRespTrialType", "rt",
            "shapeStartTime", "onset_ev", "onset_physio", "card_phase_rad", "t_since_ppg_peak",
            "cardiac_cycle_len", "card_valid", "resp_inspiration", "resp_phase_completion", "resp_valid"]
    tr = tr[keep]
    tr.insert(0, "subject", sub)
    tr.to_csv(OUT_TR / f"{sub}_CARIT_trials.csv", index=False)

    # --- QC figure
    fig, axes = plt.subplots(3, 1, figsize=(13, 8))
    w0 = t_ext0 + 60 if np.isfinite(t_ext0) else 60
    win = (t >= w0) & (t <= w0 + 30)
    axes[0].plot(t[win], ppg_clean[win], lw=0.8)
    pk = peaks[(peaks / FS >= w0) & (peaks / FS <= w0 + 30)]
    axes[0].plot(pk / FS, ppg_clean[pk], "o", ms=4)
    for x, ans in zip(tr["onset_physio"], tr["corrAns"]):
        if w0 <= x <= w0 + 30:
            axes[0].axvline(x, color="r" if ans == "nogo" else "g", lw=1, alpha=0.6)
    axes[0].set_title(f"{sub}: PPG 30 s (green Go, red NoGo) | HR {qc.get('hr_mean', np.nan):.0f} bpm, "
                      f"bad IBI {qc.get('pct_bad_ibi', np.nan):.1f}%")
    axes[1].plot(t, resp, lw=0.6)
    axes[1].set_title(f"Respiration (whole run) | present={qc['resp_present']}, "
                      f"rate={qc.get('resp_rate_mean', np.nan):.1f}/min")
    if len(ibi):
        axes[2].plot(peaks[1:] / FS, ibi, ".-", lw=0.6, ms=3)
        axes[2].plot(peaks[1:][bad] / FS, ibi[bad], "rx", ms=8)
    axes[2].set_title("Inter-beat intervals (red x = flagged)")
    axes[2].set_xlabel("Physio time (s)")
    fig.tight_layout()
    fig.savefig(FIG_QC / f"{sub}_physio_qc.png", dpi=100)
    plt.close(fig)

    qc["status"] = "ok"
    return qc, tr


# %% Run all participants
matplotlib.use("Agg")      # save figures without showing them
rows, all_trials = [], []
for i, sub in enumerate(subjects, 1):
    print(f"[{i}/{len(subjects)}] {sub} ...", end=" ")
    try:
        qc, tr = process_subject(sub)
    except Exception as e:
        qc, tr = {"subject": sub, "status": f"error: {str(e)[:100]}"}, None
    rows.append(qc)
    if tr is not None:
        all_trials.append(tr)
    print(qc["status"])

summary = pd.DataFrame(rows)
summary.to_csv(OUT_QC / "physio_qc_summary.csv", index=False)
if all_trials:
    pd.concat(all_trials).to_csv(OUT_TR / "ALL_CARIT_trials.csv", index=False)

# %% Print summary
cols = ["subject", "status", "timing_source", "timing_ok", "puls_ok", "hr_mean", "pct_bad_ibi", "resp_present", "resp_ok", "resp_rate_mean", "pct_resp_dropout", "pct_resp_clipped", "n_trials", "n_nogo", "n_falseAlarm",
        "hit_rt_ms", "pct_trials_card_valid"]
cols = [c for c in cols if c in summary]
pd.set_option("display.width", 250)
print(summary[cols].round(1).to_string(index=False))
ok = summary["status"] == "ok"
print(f"\nProcessed OK: {ok.sum()}/{len(summary)}")
print(f"Timing OK: {summary.get('timing_ok', pd.Series(dtype=bool)).fillna(False).astype(bool).sum()}")
print(f"Pulse OK: {summary.get('puls_ok', pd.Series(dtype=bool)).fillna(False).astype(bool).sum()}")
print(f"Respiration present: {summary.get('resp_present', pd.Series(dtype=bool)).fillna(False).astype(bool).sum()}, "
      f"usable: {summary.get('resp_ok', pd.Series(dtype=bool)).fillna(False).astype(bool).sum()}")
print(f"Figures in {FIG_QC}")
