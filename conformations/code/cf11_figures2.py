"""cf11: two more figures, for the two questions the first five do not answer.

  f6  does the per-chain CONTACT label change the answer?   p under one label vs the other
  f7  how much of a tier is a property of the random draw?  tier membership across three chain draws

House style follows cf06 (same palette, same rcParams) so the report reads as one document.

  python cf11_figures2.py allspecies
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
RESULTS, FIG = f"{PROJ}/results", f"{PROJ}/figures"
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
LAB = sys.argv[1] if len(sys.argv) > 1 else "allspecies"
SFX = f"_{LAB}"
rd = lambda s: pd.read_csv(f"{RESULTS}/accessions_{LAB}{s}.tsv.gz", sep="\t",
                           low_memory=False).set_index("accession")
A, C = rd(""), rd("_contact")
TIERS = [("tierA_isolation", "A  isolation"), ("tierB_context", "B  context"),
         ("tierBstar_untested", "B*  untested"), ("tierC_foldswitch", "C  fold switch")]

# ------------------------------------------------- f6: assembly label vs per-chain contact label
both = A.index.intersection(C.index)
d = pd.DataFrame({"pa": A.loc[both, "p"], "pc": C.loc[both, "p"],
                  "ba": A.loc[both, "tierB_context"].fillna(False),
                  "bc": C.loc[both, "tierB_context"].fillna(False)}).dropna(subset=["pa", "pc"])
# a p of exactly 0 cannot occur, but a floor-valued p can be tiny; clip only for the log axis
lo = 1e-4
x, y = np.clip(d["pa"], lo, 1), np.clip(d["pc"], lo, 1)
fig, ax = plt.subplots(figsize=(4.3, 4.3), dpi=200)
ax.plot([lo, 1], [lo, 1], color=GRID, lw=1, zorder=1)
ax.scatter(x, y, s=5, c="#c9c8c3", lw=0, zorder=2, label=f"tested under both ({len(d):,})")
m = d["ba"] & d["bc"]
ax.scatter(x[m], y[m], s=14, c=ORANGE, lw=0, zorder=4, label=f"tier B under both ({int(m.sum())})")
m = ~d["ba"] & d["bc"]
ax.scatter(x[m], y[m], s=18, c=AQUA, lw=0, zorder=5, label=f"tier B only with contacts ({int(m.sum())})")
m = d["ba"] & ~d["bc"]
ax.scatter(x[m], y[m], s=18, c=VIOLET, lw=0, zorder=5, label=f"tier B only with the assembly ({int(m.sum())})")
for S_, c_, lbl in ((A, ORANGE, "assembly"), (C, AQUA, "contact")):
    cut = float(S_["bh_cutoff"].dropna().iloc[0])
    (ax.axvline if lbl == "assembly" else ax.axhline)(cut, color=c_, lw=0.8, ls=":", zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("p, context label from the ASSEMBLY")
ax.set_ylabel("p, context label from the CHAIN's own contacts")
ax.set_title("Same structures, same distances, two definitions of “bound”", fontsize=8.5)
ax.text(0.03, 0.97, "dotted lines: each run's own BH cutoff\npoints on the floor are clipped at 1e-4",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.5, color=INK2)
lg = ax.legend(loc="lower right", frameon=True, fontsize=6.5, handletextpad=0.3)
lg.get_frame().set_facecolor("white"); lg.get_frame().set_edgecolor("none")
lg.set_zorder(10)   # data points showing through the labels made the counts hard to read
fig.tight_layout(); fig.savefig(f"{FIG}/f6_contact_vs_assembly{SFX}.png"); plt.close(fig)

# ------------------------------------------------- f7: how much of each tier survives a reseeded draw
runs = {"draw 0": A}
for k, s in (("draw 1", "_s1"), ("draw 2", "_s2")):
    try:
        runs[k] = rd(s)
    except FileNotFoundError:
        pass
if len(runs) >= 2:
    # The counts span 45 to 2,057, so a bar chart of counts would need a log axis -- and a bar whose
    # length is a logarithm encodes nothing a reader can compare. The quantity that matters is the
    # FRACTION of the tier that survives a reseeded draw, which has a real zero and is comparable
    # across tiers; the absolute numbers ride along as direct labels.
    fig, ax = plt.subplots(figsize=(5.2, 2.9), dpi=200)
    ys = np.arange(len(TIERS))[::-1]
    for yi, (t, nm) in zip(ys, TIERS):
        sets = [set(d.index[d[t].fillna(False)]) for d in runs.values()]
        core, union = set.intersection(*sets), set.union(*sets)
        f = 100 * len(core) / max(len(union), 1)
        ax.barh(yi, 100, height=0.5, color="#eceae4", zorder=1)
        ax.barh(yi, f, height=0.5, color=(ORANGE if f < 80 else BLUE), zorder=2)
        ax.text(101.5, yi + 0.06, f"{f:.0f} %   {len(core):,} of {len(union):,}", va="center",
                fontsize=7, color=INK)
        ax.text(101.5, yi - 0.26, "per draw: " + " / ".join(f"{len(s_):,}" for s_ in sets),
                va="center", fontsize=6, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([nm for _, nm in TIERS])
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("% of the tier found in EVERY draw (of the proteins found in any)")
    ax.set_title(f"How much of each tier survives re-drawing the chain sample "
                 f"({len(runs)} seeds)", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.17, right=0.70, top=0.86, bottom=0.21)
    fig.savefig(f"{FIG}/f7_seed_stability{SFX}.png"); plt.close(fig)

# Say what was written, not what the script can write. f7 needs the reseeded draws
# accessions_<LAB>_s1/_s2.tsv.gz; with only one draw present it is silently skipped, and a blanket
# "wrote f6 and f7" sends a reader looking for a file that is not there -- or worse, lets them read
# a stale f7 from an earlier label as if it belonged to this run.
made = ["f6"] + (["f7"] if len(runs) >= 2 else [])
print(f"wrote {' and '.join(made)} to {FIG} (suffix '{SFX}')"
      + ("" if len(runs) >= 2 else f"; f7 SKIPPED -- found {len(runs)} chain draw(s), needs >= 2 "
                                   f"(accessions_{LAB}_s1.tsv.gz / _s2.tsv.gz)"), flush=True)
