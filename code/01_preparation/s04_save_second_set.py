# -*- coding: utf-8 -*-
"""
s04_save_second_set.py
Saves the IDs of the second set (region cache written before CUTOFF, not in the first set).
Everyone processed later is the third set (replication). Run once; it does not overwrite.
Check the printed counts: fMRI-usable first + second = 419, second = 268.
Output: derivatives/sample_split/second_set_ids.txt (local only)
"""
import sys
from datetime import datetime
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import numpy as np
import pandas as pd
import aabc_common as ac

CUTOFF = datetime(2026, 11, 11, 22, 30)      # local time of the 11 Nov 'new' analysis; adjust if the check fails
WRITE = False                                # set True only after the check below matches

first = set(ac.FIRST_SET_FILE.read_text().split())
cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
when = pd.Series({s: datetime.fromtimestamp(f.stat().st_mtime) for s, f in cache.items()})
print("Region-cache files written per day (and hour, after 11 Nov):")
print(when.dt.strftime("%Y-%m-%d %H:00").value_counts().sort_index().to_string())

second = {s for s in cache if s not in first and when[s] <= CUTOFF}
third = {s for s in cache if s not in first and when[s] > CUTOFF}

tr = pd.read_csv(ac.TRIALS_CSV)
go = tr[tr["corrAns"] == "go"]
hit = go.groupby("subject")["corrRespTrialType"].apply(lambda s: (s == "Hit").mean())
usable = {s for s in cache if hit.get(s, 0) >= ac.GO_HIT_MIN and float(np.load(cache[s])["mean_fd"]) <= ac.MOTION_MAX}
print(f"\nCutoff {CUTOFF}:")
print(f"  first : {len(first & set(cache))} processed, {len(first & usable)} fMRI-usable")
print(f"  second: {len(second)} processed, {len(second & usable)} fMRI-usable   (expected 268 usable)")
print(f"  first + second fMRI-usable: {len((first | second) & usable)}   (expected 419)")
print(f"  third : {len(third)} processed, {len(third & usable)} fMRI-usable")

out = ac.SECOND_SET_FILE
if not WRITE:
    print("\nNothing written. If the expected numbers match, set WRITE = True and run again.")
elif out.exists():
    print(f"\n{out} already exists; not overwritten.")
else:
    out.write_text("\n".join(sorted(second)))
    print(f"\nSaved {len(second)} IDs to {out}")
