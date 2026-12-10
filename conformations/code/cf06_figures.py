"""cf06: five figures for the conformational catalogue. House style (cm27/cm28b palette).

Each one exists to answer a specific objection rather than to decorate the report:
  f1  is this just a ranking of floppy proteins?      between-group vs within-alone spread
  f2  is "bound" really "imaged by cryo-EM"?          F(context) vs F(method), same matrices
  f3  hinge or refold?                                rigid-core fraction vs RMSD, coloured by TM
  f4  where does the 2 A threshold sit?               the pairwise RMSD distribution it cuts
  f5  does "not significant" mean "no effect"?        effect size vs the test's own resolution limit
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"       # large intermediates, gitignored
RESULTS = f"{PROJ}/results" # small, tracked outputs
CONF = WORK
FIG = f"{PROJ}/figures"; os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})

TAG = sys.argv[1] if len(sys.argv) > 1 else "pass1"
# A label keeps one run's figures from overwriting another's. Without it the all-species run silently
# clobbered the committed human figures, which were still what the report pointed at.
LAB = sys.argv[2] if len(sys.argv) > 2 else ""
SFX = f"_{LAB}" if LAB else ""
S = pd.read_csv(f"{CONF}/accessions_{TAG}.tsv", sep="\t")
P = pd.read_csv(f"{CONF}/pairs_{TAG}_filtered.tsv.gz", sep="\t")
P = P[P["ok"] & ~P["nmr"]]
HIT = 2.0

# ---------------------------------------------------------------- f1: not just floppy
d = S.dropna(subset=["between_mean", "alone_max"])
fig, ax = plt.subplots(figsize=(5.2, 4.4))
oth = d[~d["tierB_context"]]
hit = d[d["tierB_context"]]
FLOOR = 0.1          # distances are non-negative; a symlog axis would waste half the panel on values
                     # that cannot exist, so clip to a floor and use a plain log scale.
cl = lambda s: s.clip(lower=FLOOR)
ax.scatter(cl(oth["alone_max"]), cl(oth["between_mean"]), s=7, c=GRID, edgecolors="none",
           label="not selected", zorder=1)
ax.scatter(cl(hit["alone_max"]), cl(hit["between_mean"]), s=26, c=ORANGE, edgecolors="white",
           linewidths=.5, label="context tier", zorder=3)
lim = max(d["alone_max"].max(), d["between_mean"].max()) * 1.3
ax.plot([FLOOR, lim], [FLOOR, lim], color=INK2, lw=1, ls="--", zorder=2)
ax.axhline(HIT, color=BLUE, lw=.8, ls=":", zorder=2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(FLOOR, lim); ax.set_ylim(FLOOR, lim)
ax.set_xlabel("largest difference between two UNBOUND structures (Å)")
ax.set_ylabel("mean unbound-to-bound difference (Å)")
ax.set_title("A protein that is merely flexible lies on the diagonal", fontsize=8.5, color=INK)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(f"{FIG}/f1_context_vs_floppy{SFX}.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- f2: the cryo-EM confound
d = S.dropna(subset=["F", "F_method"])
fig, ax = plt.subplots(figsize=(5.2, 4.4))
oth = d[~d["tierB_context"]]; hit = d[d["tierB_context"]]
ax.scatter(oth["F_method"].clip(lower=.01), oth["F"].clip(lower=.01), s=7, c=GRID, edgecolors="none")
ax.scatter(hit["F_method"].clip(lower=.01), hit["F"].clip(lower=.01), s=26, c=ORANGE,
           edgecolors="white", linewidths=.5)
lo, hi = .01, max(d["F"].max(), d["F_method"].max()) * 1.3
ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("pseudo-F with X-ray / cryo-EM as the label")
ax.set_ylabel("pseudo-F with unbound / bound as the label")
ax.set_title("Above the line, the partner explains more than the microscope", fontsize=8.5, color=INK)
fig.tight_layout(); fig.savefig(f"{FIG}/f2_method_confound{SFX}.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- f3: hinge or refold
sub = P.sample(min(len(P), 60000), random_state=0)
fig, ax = plt.subplots(figsize=(5.6, 4.4))
sc = ax.scatter(sub["rmsd"].clip(lower=0.1, upper=40), sub["core_frac"], s=3, c=sub["tm"], cmap="viridis",
                vmin=0.2, vmax=1.0, edgecolors="none", alpha=.5)
ax.axvline(HIT, color=ORANGE, lw=.9, ls=":")
ax.set_xscale("log"); ax.set_xlim(0.1, 40)
ax.set_xlabel("Cα RMSD between the two conformers (Å)")
ax.set_ylabel("fraction of residues in the common rigid core")
ax.set_title("High RMSD with a large rigid core is a hinge, not a new fold", fontsize=8.5, color=INK)
cb = fig.colorbar(sc, ax=ax, pad=.02); cb.set_label("TM-score", fontsize=7.5); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/f3_hinge_vs_refold{SFX}.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- f4: where the threshold cuts
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.hist(P["rmsd"].clip(upper=30), bins=160, color=BLUE, edgecolor="none")
ax.axvline(HIT, color=ORANGE, lw=1.2)
ax.set_yscale("log")
ax.set_xlabel("Cα RMSD between two structures of the same protein (Å)")
ax.set_ylabel("pairs")
q = np.percentile(P["rmsd"], [50, 90, 99])
ax.set_title(f"{len(P):,} pairs; median {q[0]:.2f}, p90 {q[1]:.2f}, p99 {q[2]:.2f} Å; "
             f"{(P['rmsd']>=HIT).mean():.1%} above the 2 Å line", fontsize=8.5, color=INK)
fig.tight_layout(); fig.savefig(f"{FIG}/f4_rmsd_distribution{SFX}.png", dpi=200); plt.close(fig)

# --------------------------------------------- f5: effect size against what the test could ever resolve
# The objection this answers: "a non-significant protein is a protein with no effect." It is not. The x
# axis is p_floor, the smallest p-value a protein could return given how many depositions back each group.
# The dashed line is the BH cutoff this family of tests actually realised -- far below the nominal 0.05.
# Everything right of it is unresolvable NO MATTER how large the difference, so the points high up on
# that side are large measured changes with no test behind them -- tier B*.
d5 = S[(S["n_alone"] >= 1) & (S["n_bound"] >= 1)].dropna(subset=["between_mean"]).copy()
if len(d5):
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    FLOOR = 0.1
    # the line is the BH cutoff this family actually realised, not the nominal 0.05
    cut = float(S["bh_cutoff"].dropna().iloc[0]) if S["bh_cutoff"].notna().any() else 0.05
    jit = np.random.default_rng(0).uniform(0.93, 1.07, len(d5))   # p_floor is discrete; spread the stacks
    # p_floor is NaN when the test cannot run at all (fewer than two chains on a side). Those belong at
    # the far right with the other unresolvable cases, NOT dropped -- dropping them would delete exactly
    # the one-against-one comparisons this panel exists to show.
    pf = d5["p_floor"].fillna(1.0).values
    # The whole message of the panel is which side of the line a point falls on, so the jitter must not
    # carry a point across it: a 7% spread on p_floor = 0.0036 would otherwise paint testable proteins
    # into the untestable half and vice versa.
    x = np.where(pf <= cut, np.minimum(pf * jit, cut * 0.98), np.maximum(pf * jit, cut * 1.02))
    y = d5["between_mean"].clip(lower=FLOOR).values
    grp = np.where(d5["tierB_context"].values, 2, np.where(d5["tierBstar_untested"].values, 1, 0))
    for k, (c, s, z, lab) in enumerate([
            (GRID, 6, 1, "neither"),
            (VIOLET, 18, 2, "tier B* — large difference, untestable"),
            (ORANGE, 30, 3, "tier B — context effect, tested")]):
        m = grp == k
        ax.scatter(x[m], y[m], s=s, c=c, edgecolors="white" if k else "none",
                   linewidths=.4, label=f"{lab} ({int(m.sum()):,})", zorder=z)
    ax.axvline(cut, color=INK2, lw=1, ls="--", zorder=4)
    ax.axhline(HIT, color=BLUE, lw=.8, ls=":", zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("smallest p-value this protein could ever return (p_floor)")
    ax.set_ylabel("mean unbound-to-bound difference (Å)")
    ax.set_title("Right of the line, no effect size can reach significance", fontsize=8.5, color=INK)
    # Axes coordinates, not data coordinates: p_floor spans ~12 decades (C reaches 1.4e11 at the 40-chain
    # cap), so a data-space x put the label off the right spine entirely. Lower LEFT, because the legend
    # occupies the lower right -- placing it there traded a clipped label for an illegible one.
    # Two short lines, not one long one: the single line reached under the legend, and a legend drawn
    # over an explanation is worse than either alone.
    ax.text(0.02, 0.02, f"← can reach q≤0.05\n→ cannot, at any effect size\n"
            f"(BH cutoff here is p≤{cut:.2g}, not 0.05)",
            transform=ax.transAxes, fontsize=6.5, color=INK2, ha="left", va="bottom")
    lg = ax.legend(frameon=True, fontsize=7, loc="lower right")
    lg.get_frame().set_facecolor("white"); lg.get_frame().set_edgecolor("none"); lg.set_zorder(10)
    fig.tight_layout(); fig.savefig(f"{FIG}/f5_power_vs_effect{SFX}.png", dpi=200); plt.close(fig)

print(f"wrote 5 figures to {FIG} (suffix {SFX!r})")
