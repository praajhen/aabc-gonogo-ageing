# -*- coding: utf-8 -*-
"""
s18_check_tpj_selection_sample.py
Checks that the first 62 participants used to select the right TPJ all lie in the discovery subsample
(first + second set), not in the replication subsample. Prints counts and age range; no participant IDs.
Input: the earliest results/fmri/*/first_level_all.csv with 62 participants (set SELECTION_FILE to override)
"""

# %% Settings
import sys
from datetime import datetime
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import pandas as pd
import aabc_common as ac

SELECTION_FILE = None     # e.g. Path("results/fmri/REAL/first_level_all.csv") to force a file
N_SELECTION = 62

# %% List all first-level files
files = sorted((ac.ROOT / "results" / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
info = []
for f in files:
    s = pd.read_csv(f, usecols=["subject"])["subject"].nunique()
    info.append((f, s, datetime.fromtimestamp(f.stat().st_mtime)))
    print(f"{f.parent.name:40s} {datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d %H:%M}  {s} participants")

# %% Selection sample
if SELECTION_FILE is not None:
    sel = Path(SELECTION_FILE)
else:
    cand = [f for f, s, t in info if s == N_SELECTION]
    if not cand:
        raise SystemExit(f"No first-level file with exactly {N_SELECTION} participants. Pick one from the list "
                         f"above and set SELECTION_FILE.")
    sel = cand[0]
ids = sorted(pd.read_csv(sel, usecols=["subject"])["subject"].unique())
print(f"\nSelection file: {sel.parent.name} ({len(ids)} participants)")

# %% Where do they lie?
groups = {"first set": ac.select_sample(ids, "first"), "second set": ac.select_sample(ids, "second"),
          "third set (replication)": ac.select_sample(ids, "third")}
for k, v in groups.items():
    print(f"{k:26s} {len(v)}")
disc = len(groups["first set"]) + len(groups["second set"])
print(f"\nIn the discovery subsample (first + second set): {disc} of {len(ids)}")
if groups["third set (replication)"]:
    print("-> Some of the selection sample are in the REPLICATION subsample: do not claim independence.")
else:
    print("-> All of the selection sample are in the discovery subsample: the replication subsample is independent.")

demo = ac.load_demo().set_index("subject")
a = demo.reindex(ids)["age"]
print(f"\nAge of the selection sample: mean {a.mean():.1f}, SD {a.std():.1f}, range {a.min():.0f}-{a.max():.0f} "
      f"(n = {a.notna().sum()})")
print(a.groupby(pd.cut(a, [35, 50, 65, 80, 200], right=False)).size().rename("n by age band").to_string())
