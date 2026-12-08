"""cf06: four figures for the conformational catalogue. House style (cm27/cm28b palette).

Each one exists to answer a specific objection rather than to decorate the report:
  f1  is this just a ranking of floppy proteins?      between-group vs within-alone spread
  f2  is "bound" really "imaged by cryo-EM"?          F(context) vs F(method), same matrices
  f3  hinge or refold?                                rigid-core fraction vs RMSD, coloured by TM
  f4  where does the 2 A threshold sit?               the pairwise RMSD distribution it cuts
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

print(f"wrote 4 figures to {FIG} (suffix {SFX!r})")
