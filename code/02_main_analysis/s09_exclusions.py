# -*- coding: utf-8 -*-
"""
s09_exclusions.py
Exclusion counts per criterion for the Inclusion paragraph of the Methods.
"""
import sys
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import numpy as np
import pandas as pd
import aabc_common as ac

cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
tr = pd.read_csv(ac.TRIALS_CSV)
qc = pd.read_csv(ac.QC_CSV)

go = tr[tr["corrAns"] == "go"]
hit_rate = go.groupby("subject")["corrRespTrialType"].apply(lambda s: (s == "Hit").mean())
compliant = set(hit_rate[hit_rate >= ac.GO_HIT_MIN].index)
motion_ok = {s for s, f in cache.items() if float(np.load(f)["mean_fd"]) <= ac.MOTION_MAX}
flag = lambda c: set(qc.loc[qc[c].fillna(False).astype(bool), "subject"])

base = set(cache) & set(tr["subject"])          # preprocessed fMRI with task timing
print("Preprocessed (region cache):", len(cache))
print("With trial table:", len(set(tr["subject"])))
print("Both (starting point):", len(base))

low_hits = base - compliant
high_motion = base - motion_ok
print("\nfMRI sample")
print("  Go hits < 0.70 only:", len(low_hits - high_motion))
print("  motion > 0.30 mm only:", len(high_motion - low_hits))
print("  both:", len(low_hits & high_motion))
print("  excluded in total:", len(low_hits | high_motion))
fmri_ok = base & compliant & motion_ok
print("  included:", len(fmri_ok))

timing_bad = base - flag("timing_ok")
pulse_bad = (base & flag("timing_ok")) - flag("puls_ok")
cardiac_ok = base & flag("timing_ok") & flag("puls_ok") & compliant
print("\nHeart-rate sample (Go hits >= 0.70, timing OK, pulse OK; no motion limit)")
print("  timing not OK:", len(timing_bad))
print("  pulse not usable (timing OK):", len(pulse_bad))
print("  Go hits < 0.70 (timing and pulse OK):", len((base & flag("timing_ok") & flag("puls_ok")) - compliant))
print("  included:", len(cardiac_ok))
print("  in both samples:", len(fmri_ok & cardiac_ok))
