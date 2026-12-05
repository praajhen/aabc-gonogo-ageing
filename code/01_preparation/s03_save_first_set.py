# -*- coding: utf-8 -*-
"""
s03_save_first_set.py
Saves the IDs of all participants processed so far as the first set (discovery). Run once; it does not overwrite.
Output: derivatives/sample_split/first_set_ids.txt (local only, contains participant IDs)
"""
import sys
from pathlib import Path
from datetime import date
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import pandas as pd
import aabc_common as ac

if ac.FIRST_SET_FILE.exists():
    raise SystemExit(f"First set already saved ({ac.FIRST_SET_FILE}); not overwritten.")
subs = set(pd.read_csv(ac.TRIALS_CSV)["subject"].unique())
subs |= {f.stem for f in ac.REGION_CACHE.glob("*.npz")}
ac.FIRST_SET_FILE.parent.mkdir(parents=True, exist_ok=True)
ac.FIRST_SET_FILE.write_text("\n".join(sorted(subs)))
(ac.FIRST_SET_FILE.parent / "first_set_info.txt").write_text(
    f"Saved {date.today().isoformat()}: {len(subs)} participants (trial tables and/or region cache).\n")
print(f"Saved {len(subs)} participants as the first set ({date.today().isoformat()}).")
