# -*- coding: utf-8 -*-
"""
s20_figures.py
Figure panels, rebuilt from saved results (180 mm wide, 600-dpi TIFF and PDF in results/figures):
Fig1_task_design (Figure 1), Fig2b_roi_effects (2b), Fig2_age_effects (3b), Fig3_heart_rate (4), FigS1_robustness (S1).
The brain maps (Figures 2a and 3a) are drawn in Connectome Workbench.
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
import statsmodels.api as sm
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle
import aabc_common as ac

ROB_SAMPLE = "all"
OUT = ac.ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = ac.ROOT / "results"
MM = 1 / 25.4
W = 180 * MM
C_DISC, C_REP, C_POOL = "#E69F00", "#0072B2", "#222222"     # Okabe-Ito, validated (light surface)
C_GO, C_NOGO = "#0072B2", "#D55E00"
GREY = "#9a9a9a"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
ROIS = {
    "R_IFG": ["R_44", "R_45", "R_IFJa", "R_IFJp", "R_IFSa", "R_IFSp", "R_47l", "R_p47r"],
    "preSMA": ["L_SCEF", "R_SCEF", "L_6ma", "R_6ma"],
    "R_insula": ["R_AVI", "R_AAIC", "R_MI", "R_FOP4", "R_FOP5"],
    "ACC": ["L_a32pr", "R_a32pr", "L_p32pr", "R_p32pr", "L_a24pr", "R_a24pr", "L_24dd", "R_24dd"],
    "L_sensorimotor": ["L_1", "L_2", "L_3b", "L_4", "L_OP1"],
    "visual": ["L_V1", "R_V1", "L_V2", "R_V2", "L_V3", "R_V3", "L_V4", "R_V4"],
    "R_TPJ": ["R_TPOJ1", "R_STSvp", "R_PFm", "R_PGi", "R_STV", "R_PSL"],
}
LABEL = {"R_IFG": "Right IFG", "preSMA": "Pre-SMA", "R_insula": "Right insula", "ACC": "ACC",
         "L_sensorimotor": "Left sensorimotor", "visual": "Visual", "R_TPJ": "Right TPJ"}
TESTS = [("T3", "R_TPJ", "nogo_vs_base"), ("T2", "L_sensorimotor", "nogo_vs_base")] + \
        [("T1", r, "nogo_gt_go") for r in ["R_IFG", "preSMA", "R_insula", "ACC"]]
CON_LABEL = {"nogo_vs_base": "NoGo vs baseline", "nogo_gt_go": "NoGo > Go"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{name}_preview.png", dpi=200)
    plt.close(fig)
    print(f"saved {name}")


def m(txt):
    """Typographic minus for numbers in figure text."""
    import re as _re
    return _re.sub(r"(?<![A-Za-z])-(?=\d|\.)", "\u2212", txt)


def panel(ax, letter, x=-0.18, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def z(s):
    return (s - s.mean()) / s.std()


# %% Shared data (as s08)
fl = sorted((RES / "fmri").glob("*/first_level_all.csv"), key=lambda f: f.stat().st_mtime)
F = pd.read_csv(fl[-1])
F = F[F["model"] == "M0"]
cache = {f.stem: f for f in ac.REGION_CACHE.glob("*.npz")}
trials = ac.load_trials(shuffle=False, seed=0)
hits = trials[trials["hit"] & trials["rt"].between(ac.RT_MIN, ac.RT_MAX)]
subs = sorted(s for s in F["subject"].unique() if s in cache)
P = pd.DataFrame(index=subs)
P["mean_fd"] = [float(np.load(cache[s])["mean_fd"]) for s in subs]
P["fa_rate"] = trials[trials["is_nogo"]].groupby("subject")["false_alarm"].mean()
P["go_rt_log"] = hits.groupby("subject")["log_rt"].mean()
P = P.join(ac.load_demo().set_index("subject")).dropna(subset=["age", "sex", "site", "mean_fd"])
rep = set(ac.select_sample(list(P.index), "third"))
P["sample"] = np.where(P.index.isin(rep), "replication", "discovery")
for c in ["nogo_gt_go", "go_vs_base", "nogo_vs_base"]:
    w = F[F["contrast"] == c].pivot(index="subject", columns="region", values="effect")
    for r, areas in ROIS.items():
        P[f"{r}|{c}"] = w[[a for a in areas if a in w.columns]].mean(axis=1).reindex(P.index)
print(f"{len(P)} fMRI participants ({(P['sample'] == 'discovery').sum()} discovery, "
      f"{(P['sample'] == 'replication').sum()} replication)")


def age_slope(d, col):
    """s08 A2 model: activation ~ age_z + age_z^2 + motion + sex + site (centred); slope per SD of age."""
    d = d.dropna(subset=[col])
    if len(d) < 10:
        return np.nan, np.nan, np.nan, np.nan, len(d)
    a = z(d["age"])
    X = pd.DataFrame({"age": a, "age2": a ** 2, "mean_fd": z(d["mean_fd"])}, index=d.index)
    X = X.join(pd.get_dummies(d[["sex", "site"]], drop_first=True).astype(float))
    fit = sm.OLS(d[col].values, sm.add_constant((X - X.mean()).values)).fit()
    ci = fit.conf_int()[1]
    return fit.params[1], ci[0], ci[1], fit.tvalues[1], len(d)


# %% Figure 1: task and design
def fig1():
    """Panel a: schematic of one stretch of the task (own drawing): shape screens (0.6 s) alternate with a
    fixation cross (jittered 1.0-4.5 s). Go shapes need a button press, circle and square are NoGo."""
    fig = plt.figure(figsize=(W * 0.62, 56 * MM))
    ax = fig.add_axes([0.0, 0.04, 1.0, 0.90])
    ax.set_xlim(0, 10.9)
    ax.set_ylim(-0.3, 4.3)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    seq = [("triangle", "Go"), ("fix", ""), ("circle", "NoGo"), ("fix", ""), ("diamond", "Go"),
           ("fix", ""), ("square", "NoGo")]
    fw, gap, y0 = 1.3, 0.28, 1.35
    for i, (shape, kind) in enumerate(seq):
        x0 = 0.06 + i * (fw + gap)
        cx, cy, rr = x0 + fw / 2, y0 + fw / 2, 0.36
        if shape == "fix":
            ax.add_patch(FancyBboxPatch((x0, y0), fw, fw, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc="#ffffff", ec="#9a9a9a", lw=0.6, ls=(0, (2, 2))))
            ax.plot([cx - 0.2, cx + 0.2], [cy, cy], color="#333333", lw=1.0)
            ax.plot([cx, cx], [cy - 0.2, cy + 0.2], color="#333333", lw=1.0)
            ax.text(cx, y0 - 0.2, "1.0\u20134.5 s", ha="center", va="top", fontsize=6, color="#555555")
            continue
        col = "#444444"
        ax.add_patch(FancyBboxPatch((x0, y0), fw, fw, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#f4f4f2", ec="#555555", lw=0.8))
        if shape == "circle":
            ax.add_patch(Circle((cx, cy), rr, fc="none", ec=col, lw=1.6))
        elif shape == "square":
            ax.add_patch(Rectangle((cx - rr * 0.85, cy - rr * 0.85), rr * 1.7, rr * 1.7, fc="none", ec=col, lw=1.6))
        else:
            n = {"triangle": 3, "diamond": 4}[shape]
            ang = np.pi / 2 + np.arange(n) * 2 * np.pi / n
            ax.add_patch(Polygon(np.c_[cx + rr * np.cos(ang), cy + rr * np.sin(ang)], fc="none", ec=col, lw=1.6, joinstyle="round"))
        act = "press" if kind == "Go" else "withhold"
        ax.text(cx, y0 + fw + 0.22, f"{kind}: {act}", ha="center", va="bottom", fontsize=6.5, color="#222222",
                fontweight="bold")
        ax.text(cx, y0 - 0.2, "0.6 s", ha="center", va="top", fontsize=6, color="#555555")
    ax.annotate("", xy=(10.85, 0.45), xytext=(0.06, 0.45), arrowprops=dict(arrowstyle="->", lw=0.7, color="#555555"))
    ax.text(10.85, 0.38, "time", ha="right", va="top", fontsize=6.5, color="#555555")
    ax.text(0.06, 4.25, "92 trials (68 Go, 24 NoGo); median stimulus-onset asynchrony 2.1 s",
            fontsize=6.5, color="#333333", va="top")
    save(fig, "Fig1_task_design")


# %% Figure 2: age effects on activation
def fig2():
    fig = plt.figure(figsize=(W, 60 * MM))
    gs = fig.add_gridspec(1, 6, wspace=0.7)
    for j, (tid, roi, con) in enumerate(TESTS):
        ax = fig.add_subplot(gs[0, j])
        d = P.dropna(subset=[f"{roi}|{con}"])
        y = d[f"{roi}|{con}"]
        ax.scatter(d["age"], y, s=2.5, color=GREY, alpha=0.35, lw=0, rasterized=True)
        xs = np.linspace(d["age"].min(), d["age"].max(), 50)
        fit = sm.OLS(y.values, sm.add_constant(d["age"].values)).fit()
        pr = fit.get_prediction(sm.add_constant(xs)).summary_frame(alpha=0.05)
        col = C_NOGO if tid in ("T2", "T3") else "#444444"
        ax.fill_between(xs, pr["mean_ci_lower"], pr["mean_ci_upper"], color=col, alpha=0.25, lw=0)
        ax.plot(xs, pr["mean"], color=col, lw=1.5)
        ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
        lo, hi = np.nanpercentile(y, [1, 99])
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        t = age_slope(P, f"{roi}|{con}")[3]
        ax.set_title(f"{LABEL[roi]}\n{CON_LABEL[con]}", pad=3, fontsize=6.8)
        ax.text(0.97, 0.03, m(f"t = {t:.1f}"), transform=ax.transAxes, ha="right", fontsize=6.5)
        ax.set_xlabel("Age (years)")
        ax.set_xticks([40, 60, 80])
        if j == 0:
            ax.set_ylabel("Signal change (%)")
            panel(ax, "b", x=-0.75, y=1.2)

    save(fig, "Fig2_age_effects")


# %% Figure 2b: NoGo > Go effect in the seven ROIs
def fig2b():
    """Individual NoGo > Go values (% signal change) in the seven ROIs, full sample: one light dot per participant,
    large marker = mean, bar = mean +/- 1 SD. The 95% CI of the mean is printed (it is smaller than the marker).
    Core network and visual control in black, right TPJ and left sensorimotor in red.
    Drawn at its final size (62 mm wide, panel letter b inside) so s24 can place it beside the brain map."""
    from scipy import stats
    order = ["R_IFG", "preSMA", "R_insula", "ACC", "R_TPJ", "L_sensorimotor", "visual"]
    red, black, light = "#C00000", "#000000", "#bdbdbd"
    colour = {r: (red if r in ("R_TPJ", "L_sensorimotor") else black) for r in order}
    rng = np.random.default_rng(1)
    with mpl.rc_context({"font.size": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 8.5}):
        fig, ax = plt.subplots(figsize=(62 * MM, 60 * MM))
        fig.subplots_adjust(left=0.46, right=0.97, top=0.92, bottom=0.20)
        fig.text(0.0, 1.0, "b", fontsize=10, fontweight="bold", va="top")
        allv = []
        for i, roi in enumerate(order):
            v = P[f"{roi}|nogo_gt_go"].dropna()
            allv.append(v)
            mean, sd = v.mean(), v.std(ddof=1)
            h = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
            ax.scatter(v, i + rng.uniform(-0.28, 0.28, len(v)), s=1.5, color=light, alpha=0.5, lw=0, rasterized=True, zorder=1)
            ax.errorbar(mean, i, xerr=sd, fmt="none", ecolor=colour[roi], elinewidth=1.4, capsize=2.5, capthick=1.2, zorder=3)
            ax.plot(mean, i, "o", color=colour[roi], ms=5.5, mec="white", mew=0.6, zorder=4)
            print(f"{roi}: mean {mean:.3f}%, SD {sd:.3f}, 95% CI of the mean [{mean - h:.3f}, {mean + h:.3f}], n = {len(v)}")
        ax.axvline(0, color="#7f7f7f", lw=0.7, zorder=0)
        lo = min(np.nanpercentile(v, 0.5) for v in allv)
        hi = max(np.nanpercentile(v, 99.5) for v in allv)
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([LABEL[r] for r in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlabel("NoGo > Go (% signal change)")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: m(f"{x:g}")))
        save(fig, "Fig2b_roi_effects")


# %% Figure 4: heart rate
def fig4():
    fir = pd.read_csv(RES / "heart_rate" / "E1_heart_rate_response_all" / "fir_curves_all.csv")
    demo = ac.load_demo().set_index("subject")
    fig, axes = plt.subplots(1, 3, figsize=(W, 58 * MM), gridspec_kw={"wspace": 0.38})
    ax = axes[0]
    for cond, lab, col in [("go_hit", "Go", C_GO), ("nogo_cr", "NoGo (correct)", C_NOGO)]:
        g = fir[fir["cond"] == cond].groupby("lag")["hr_change"]
        m, se = g.mean(), g.sem()
        ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.25, lw=0)
        ax.plot(m.index, m.values, color=col, lw=1.5, label=lab)
    n = fir["subject"].nunique()
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    ax.set_xlabel("Time after stimulus (s)")
    ax.set_ylabel("Heart-rate change (bpm)")
    ax.set_title(f"All participants (n = {n})", pad=3)
    ax.set_ylim(top=1.8)                       # headroom so the legend does not cover the curves
    ax.legend(frameon=False, loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.4)
    ax.set_xlim(-0.2, 6.2)
    panel(ax, "a")

    ax = axes[1]
    go = fir[fir["cond"] == "go_hit"].join(demo["age"], on="subject")
    bands = [(36, 49, "36\u201349"), (50, 64, "50\u201364"), (65, 79, "65\u201379"), (80, 200, "80+")]
    ramp = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]       # ordinal: one hue, light -> dark
    for (lo, hi, lab), col in zip(bands, ramp):
        d = go[go["age"].between(lo, hi)]
        m = d.groupby("lag")["hr_change"].mean()
        ax.plot(m.index, m.values, color=col, lw=1.5, label=f"{lab} (n = {d['subject'].nunique()})")
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    ax.set_xlabel("Time after stimulus (s)")
    ax.set_title("Go response by age", pad=3)
    ax.set_ylim(top=2.2)                       # headroom so the legend does not cover the curves
    ax.legend(frameon=False, loc="upper right", ncol=2, title="Age (years)", title_fontsize=6.5,
              fontsize=5.5, columnspacing=0.8, handlelength=1.2)
    panel(ax, "b")

    ax = axes[2]
    d = fir[fir["cond"] == "go_hit"]
    up = d[d["lag"].between(2.0, 3.0)].groupby("subject")["hr_change"].mean() - \
        d[d["lag"].between(0.0, 0.5)].groupby("subject")["hr_change"].mean()
    S = pd.DataFrame({"up": up}).join(demo["age"]).dropna()
    ax.scatter(S["age"], S["up"], s=3, color=GREY, alpha=0.4, lw=0, rasterized=True)
    xs = np.linspace(S["age"].min(), S["age"].max(), 50)
    fit = sm.OLS(S["up"].values, sm.add_constant(S["age"].values)).fit()
    pr = fit.get_prediction(sm.add_constant(xs)).summary_frame(alpha=0.05)
    ax.fill_between(xs, pr["mean_ci_lower"], pr["mean_ci_upper"], color=C_GO, alpha=0.25, lw=0)
    ax.plot(xs, pr["mean"], color=C_GO, lw=1.5)
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    lo, hi = np.nanpercentile(S["up"], [1, 99])
    ax.set_ylim(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Go speed-up, 2\u20133 s (bpm)")
    ax.set_title("Go speed-up declines with age", pad=3)
    panel(ax, "c")
    save(fig, "Fig3_heart_rate")


# %% Supplementary Figure S1: robustness
def figS1():
    rob = pd.read_csv(RES / "fmri_ageing" / f"age_robustness_{ROB_SAMPLE}" / "age_robustness.csv")
    phy = pd.read_csv(RES / "fmri_ageing" / f"physio_robustness_{ROB_SAMPLE}" / "physio_robustness_age.csv")
    han = pd.read_csv(RES / "fmri_ageing" / f"A_activation_{ROB_SAMPLE}" / "handedness_robustness.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 75 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (tid, roi, title, letter) in zip(axes, [("T3", "R_TPJ", "Right TPJ, NoGo vs baseline", "a"),
                                                    ("T2", "L_sensorimotor", "Left sensorimotor, NoGo vs baseline", "b")]):
        rows = []
        r = rob[(rob["test"] == tid) & (rob["roi"] == roi)].set_index("check")["t_age"]
        h = han[han["test"].str.startswith(tid)].set_index("sample")["t_age"]
        p = phy[(phy["test"] == tid) & (phy["roi"] == roi)].set_index("physio")["t_age"]
        rows += [("Main model", r.get("main (as s08)"))]
        rows += [("Right-handers only", h.get("right-handers only")), ("+ handedness", h.get("+ handedness covariate"))]
        rows += [("Physio subsample, without regressors", p.get("without")),
                 ("+ 16 physiological regressors", p.get("with"))]
        rows += [("+ cortical thickness", r.get("+ ROI thickness")), ("+ volume / ICV", r.get("+ ROI volume / ICV")),
                 ("+ thickness and volume", r.get("+ thickness and volume")),
                 ("+ Go RT and false alarms", r.get("+ Go RT and false-alarm rate"))]
        rows += [("HRF refit, canonical only", r.get("HRF: canonical-only model (OLS refit)")),
                 ("HRF + derivatives, canonical", r.get("HRF: derivative model, canonical (OLS refit)")),
                 ("HRF + derivatives, boosted", r.get("HRF: derivative model, boosted (OLS refit)"))]
        ys = -np.arange(len(rows))
        vals = [v for _, v in rows]
        col = [C_NOGO if (v is not None and abs(v) >= 1.96) else GREY for v in vals]
        ax.barh(ys, [0 if v is None else v for v in vals], height=0.6, color=col)
        for x in (-1.96, 1.96):
            ax.axvline(x, color="#888888", lw=0.6, ls="--")
        ax.axvline(0, color="#555555", lw=0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels([l for l, _ in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("t value of the age effect")
        ax.set_title(title, pad=3)
        panel(ax, letter, x=-0.05 if letter == "b" else -0.6)
    save(fig, "FigS1_robustness")


# %% Run all
for f in [fig1, fig2, fig2b, fig4, figS1]:
    try:
        f()
    except Exception as e:
        print(f"{f.__name__} failed: {e}")
print(f"\nFigures in {OUT}")
