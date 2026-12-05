# -*- coding: utf-8 -*-
"""
s16_table_s1.py
Supplementary Table S1: discovery and replication subsamples compared on age, sex, site, handedness, medication,
head motion, Go response time and false-alarm rate, for the fMRI and heart rate samples (Welch t-test or chi-square).
Output: results/sample_description/tableS1_*.csv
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
from scipy import stats
import aabc_common as ac

OUT = ac.ROOT / "results" / "sample_description"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)
SET_A, SET_B = "discovery", "replication"   # discovery = first + second set; replication = third set

# %% Who is usable (same rules as s10)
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

ids_a = set(ac.select_sample(list(P.index), "first")) | set(ac.select_sample(list(P.index), "second"))
ids_b = set(ac.select_sample(list(P.index), "third"))
groups = {"fMRI": set(fmri_ok), "heart rate": set(card_ok)}


# %% Comparison
def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ms(x):
    return f"{x.mean():.2f} ({x.std():.2f})"


def compare(da, db):
    rows = []
    n = f"n = {len(da)} / {len(db)}"
    rows.append(("n", str(len(da)), str(len(db)), "", ""))
    # continuous
    for c, lab, fmt in [("age", "Age, years", ms), ("mean_fd", "Head motion, mm", lambda x: f"{x.mean():.3f} ({x.std():.3f})"),
                        ("go_rt_ms", "Go response time, ms", lambda x: f"{x.mean():.0f} ({x.std():.0f})"),
                        ("fa_rate", "False-alarm rate", lambda x: f"{x.mean():.3f} ({x.std():.3f})")]:
        a, b = da[c].dropna(), db[c].dropna()
        t, p = stats.ttest_ind(a, b, equal_var=False)
        rows.append((lab, fmt(a), fmt(b), f"t = {t:.2f}", p_text(p)))
    # categorical
    for c, lab in [("sex", "Sex"), ("site", "Site"), ("right_handed", "Right-handed"), ("bp_cv_med", "BP/cardiovascular medication")]:
        if c not in da:
            continue
        both = pd.concat([da[c].dropna().astype(str).rename("v").to_frame().assign(s="A"),
                          db[c].dropna().astype(str).rename("v").to_frame().assign(s="B")])
        tab = pd.crosstab(both["v"], both["s"])
        chi, p, dof, _ = stats.chi2_contingency(tab)
        first_row = True
        for lvl in tab.index:
            if c in ("right_handed", "bp_cv_med") and lvl not in ("True", "1", "1.0"):
                continue
            if c == "sex" and lvl != tab.index[0] and len(tab.index) == 2:
                continue
            ca, cb = tab.loc[lvl, "A"], tab.loc[lvl, "B"]
            rows.append((f"{lab}: {lvl}" if c in ("sex", "site") else lab,
                         f"{ca} ({100 * ca / tab['A'].sum():.1f}%)", f"{cb} ({100 * cb / tab['B'].sum():.1f}%)",
                         f"chi2({dof}) = {chi:.2f}" if first_row else "", p_text(p) if first_row else ""))
            first_row = False
    return pd.DataFrame(rows, columns=["", f"{SET_A} subsample", f"{SET_B} subsample", "test", "p"])


# %% Run
for g, gids in groups.items():
    da = P.loc[sorted(gids & ids_a & set(P.index))]
    db = P.loc[sorted(gids & ids_b & set(P.index))]
    print(f"\n=== {g}: {SET_A} n = {len(da)}, {SET_B} n = {len(db)} "
          f"(the manuscript says fMRI 419/805, heart rate 312/568) ===")
    tab = compare(da, db)
    print(tab.to_string(index=False))
    tab.to_csv(OUT / f"tableS1_{g.replace(' ', '_')}.csv", index=False)
print(f"\nResults in {OUT}")
