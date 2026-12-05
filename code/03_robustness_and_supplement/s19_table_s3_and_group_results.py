# -*- coding: utf-8 -*-
"""
s19_table_s3_and_group_results.py
Supplementary Table S3 (10 strongest NoGo > Go regions, 10 strongest Go > NoGo regions, regions where NoGo activation
declined with age) and the group-level files for sharing: all 379 regions x 3 contrasts as one CSV, plus the .dscalar.nii maps.
Input: results/fmri_ageing/A_activation_all/A1_wholebrain_age.csv (s08)
Output: results/supplement_whole_brain/ (TableS3_regions.csv and .md, repository/)
"""
import sys
import shutil
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import numpy as np
import pandas as pd
import aabc_common as ac

SRC = ac.ROOT / "results" / "fmri_ageing" / "A_activation_all"
OUT = ac.ROOT / "results" / "supplement_whole_brain"
OUT.mkdir(parents=True, exist_ok=True)
A1 = pd.read_csv(SRC / "A1_wholebrain_age.csv")
N_TOP = 10


def fmt_p(q):
    return "< 0.001" if q < 0.001 else f"{q:.3f}"


# %% Table S3
ng = A1[A1["contrast"] == "nogo_gt_go"].copy()
nb = A1[A1["contrast"] == "nogo_vs_base"].copy()
rows = []
for panel, d in [("A. Strongest NoGo > Go", ng.sort_values("t_mean", ascending=False).head(N_TOP)),
                 ("B. Strongest Go > NoGo", ng.sort_values("t_mean").head(N_TOP))]:
    for _, r in d.iterrows():
        rows.append({"panel": panel, "region": r["region"], "effect_or_slope": r["mean"], "t": r["t_mean"],
                     "q_FDR": r["q_mean"], "mean_NoGo_vs_baseline": np.nan})
dec = nb[(nb["q_age"] < 0.05) & (nb["t_age"] < 0)].sort_values("t_age")
for _, r in dec.iterrows():
    rows.append({"panel": f"C. NoGo activation declining with age ({len(dec)} regions)", "region": r["region"],
                 "effect_or_slope": r["age_slope"], "t": r["t_age"], "q_FDR": r["q_age"],
                 "mean_NoGo_vs_baseline": r["mean"]})
S3 = pd.DataFrame(rows)
S3.to_csv(OUT / "TableS3_regions.csv", index=False)

with open(OUT / "TableS3_regions.md", "w", encoding="utf-8") as f:
    for panel, d in S3.groupby("panel", sort=True):
        f.write(f"\n**{panel}**\n\n")
        if panel.startswith("C"):
            f.write("| Region | Age slope (% signal change per SD of age) | t | q | Mean NoGo effect (%) |\n|---|---|---|---|---|\n")
            for _, r in d.iterrows():
                f.write(f"| {r['region']} | {r['effect_or_slope']:.3f} | {r['t']:.2f} | {fmt_p(r['q_FDR'])} | "
                        f"{r['mean_NoGo_vs_baseline']:.3f} |\n")
        else:
            f.write("| Region | Mean effect (% signal change) | t | q |\n|---|---|---|---|\n")
            for _, r in d.iterrows():
                f.write(f"| {r['region']} | {r['effect_or_slope']:.3f} | {r['t']:.2f} | {fmt_p(r['q_FDR'])} |\n")
print(f"Table S3: {len(S3)} rows -> {OUT / 'TableS3_regions.csv'} and .md")
print(S3.groupby("panel").size().to_string())

# %% Repository files
repo = OUT / "repository"
repo.mkdir(exist_ok=True)
R = A1.copy()
R["hemisphere"] = np.where(R["region"].str.startswith("L_"), "L", np.where(R["region"].str.startswith("R_"), "R", "subcortical"))
R = R.rename(columns={"mean": "mean_effect_pct", "t_mean": "t_mean_effect", "p_mean": "p_mean_effect",
                      "q_mean": "q_mean_effect", "age_slope": "age_slope_pct_per_SD", "t_age": "t_age",
                      "p_age": "p_age", "q_age": "q_age", "t_age2": "t_age_squared", "p_age2": "p_age_squared",
                      "q_age2": "q_age_squared"})
R.to_csv(repo / "whole_brain_results_all_regions.csv", index=False)
for f in SRC.glob("A1_maps_all.dscalar.nii"):
    shutil.copy2(f, repo / f.name)
(repo / "README.txt").write_text(
    "Whole-brain results, Ageing, response inhibition and the heart (AABC Release 2, CARIT Go/NoGo).\n"
    "whole_brain_results_all_regions.csv: 379 regions (360 HCP-MMP1.0 cortical areas + 19 subcortical) x 3 contrasts\n"
    "(nogo_gt_go, go_vs_base, nogo_vs_base). Model per region and contrast: effect ~ age + age^2 + sex + site + mean motion\n"
    "(age and motion z-scored, covariates centred). mean_effect_pct = mean effect at the mean age (% signal change);\n"
    "age_slope_pct_per_SD = linear age slope per SD of age; q = FDR over regions within contrast.\n"
    "A1_maps_all.dscalar.nii: t maps (mean effect and age) for Connectome Workbench; map names are <contrast>_t_mean and <contrast>_t_age.\n",
    encoding="utf-8")
print(f"Repository files in {repo}")
