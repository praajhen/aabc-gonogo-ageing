# -*- coding: utf-8 -*-
"""
s10_demographics_task.py
Table 1 (n, age, sex, site, handedness, medication, head motion, Go RT, false-alarm rate) for the discovery,
replication and full samples, and task details (trials per participant, interval between stimuli).
Output: results/sample_description/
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

OUT = ac.ROOT / "results" / "sample_description"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)

# %% Who is usable (same rules as s09)
cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
trials = ac.load_trials(shuffle=False, seed=0)
flags = trials.groupby("subject")[["compliant", "card_sub_ok"]].first().fillna(False).astype(bool)
mean_fd = pd.Series({s: float(np.load(f)["mean_fd"]) for s, f in cache.items()})
fmri_ok = [s for s in cache if s in flags.index and flags.loc[s, "compliant"] and mean_fd[s] <= ac.MOTION_MAX]
card_ok = list(flags.index[flags["card_sub_ok"]])

hits = trials[trials["hit"] & trials["rt"].between(ac.RT_MIN, ac.RT_MAX)]
P = ac.load_demo().set_index("subject")
P["mean_fd"] = mean_fd
P["go_rt_ms"] = hits.groupby("subject")["rt"].median() * 1000
P["fa_rate"] = trials[trials["is_nogo"]].groupby("subject")["false_alarm"].mean()
try:
    hand = ac.load_handedness()
    P["right_handed"] = [hand.get(s.split("_")[0], np.nan) >= ac.RIGHT_HANDED_MIN if s.split("_")[0] in hand.index
                         else np.nan for s in P.index]
except Exception as e:
    print(f"handedness not added ({e})")
try:
    meds = ac.load_cardio_meds()
    key = (lambda s: s) if meds.index.str.endswith("_MR").any() else (lambda s: s.split("_")[0])
    P["bp_cv_med"] = [meds.loc[key(s)].fillna(0).sum() > 0 if key(s) in meds.index else np.nan for s in P.index]
except Exception as e:
    print(f"medication not added ({e})")

samples = {"discovery": ac.select_sample(list(P.index), "first") + ac.select_sample(list(P.index), "second"),
           "replication": ac.select_sample(list(P.index), "third"), "all": list(P.index)}
groups = {"fMRI": set(fmri_ok), "heart rate": set(card_ok)}


# %% Table 1
def describe(ids):
    d = P.loc[sorted(ids)]
    row = {"n": len(d), "age mean": d["age"].mean(), "age SD": d["age"].std(), "age min": d["age"].min(),
           "age max": d["age"].max(), "n coded 90+": int((d["age"] >= 90).sum())}
    for k, v in d["sex"].value_counts().items():
        row[f"sex {k}"] = f"{v} ({100 * v / len(d):.1f}%)"
    for k, v in d["site"].value_counts().sort_index().items():
        row[f"site {k}"] = v
    for c, lab in [("right_handed", "right-handed"), ("bp_cv_med", "BP/CV medication")]:
        if c in d:
            known = d[c].dropna().astype(float)
            row[lab] = f"{int(known.sum())} of {len(known)} ({100 * known.mean():.1f}%)"
    row["motion mm, mean (SD)"] = f"{d['mean_fd'].mean():.3f} ({d['mean_fd'].std():.3f})"
    row["Go RT ms, mean (SD)"] = f"{d['go_rt_ms'].mean():.0f} ({d['go_rt_ms'].std():.0f})"
    row["false-alarm rate, mean (SD)"] = f"{d['fa_rate'].mean():.3f} ({d['fa_rate'].std():.3f})"
    return row


T = {}
for g, gids in groups.items():
    for s, sids in samples.items():
        T[f"{g}: {s}"] = describe(gids & set(sids) & set(P.index))
T = pd.DataFrame(T)
T.to_csv(OUT / "table1_sample.csv")
print("TABLE 1 (columns: group: sample)")
print(T.to_string(float_format=lambda x: f"{x:.2f}"))

# %% Task details
tr = trials[trials["subject"].isin(fmri_ok)]
per = tr.groupby("subject").agg(n_trials=("corrAns", "size"), n_go=("is_go", "sum"), n_nogo=("is_nogo", "sum"))
soa = tr.sort_values(["subject", "onset_ev"]).groupby("subject")["onset_ev"].diff().dropna()
span = tr.groupby("subject")["onset_ev"].agg(lambda x: x.max() - x.min())
print("\nTASK (fMRI-usable participants)")
for c in per:
    print(f"  {c:9s} median {per[c].median():.0f}, range {per[c].min():.0f}-{per[c].max():.0f}")
print(f"  NoGo share: median {100 * (per['n_nogo'] / per['n_trials']).median():.1f}%")
print(f"  stimulus-onset asynchrony (s): median {soa.median():.2f}, 5th-95th percentile "
      f"{soa.quantile(0.05):.2f}-{soa.quantile(0.95):.2f}, min {soa.min():.2f}, max {soa.max():.2f}")
print(f"  first to last onset (s): median {span.median():.1f}")
print(f"  Go RT (all hits, ms): median {1000 * tr.loc[tr['hit'], 'rt'].median():.0f}")
print("\nTrial-table columns (look for stimulus duration fields):")
print(list(trials.columns))
per.to_csv(OUT / "task_trials_per_participant.csv")
print(f"\nResults in {OUT}")
