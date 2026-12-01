"""cm31: is the BAG6 targeting complex specific to the HSPB1 pull-down, or is it generic chaperone background?

FS_76 found the one reproducible lithium effect in the whole screen: BAG6, GET4 and UBL4A fall together at
0.25 mM Mg2+ and not at 2.5 mM. additional_text_11 already narrowed the claim once -- the complex sits at
the bottom of the HSPB1 bound:free partition, so it is not an enriched HSPB1 partner and no interaction was
claimed. This is the check that was offered at the time and never run.

GA_33 is the right experiment for it, because it has two DIFFERENT baits and, unlike GA_22/GA_24, a true pre-IP
input to divide by:
  * DNAJA1 ("21A"), a cytosolic Hsp40
  * DNAJB11 ("24"), an ER-lumenal Hsp40
The BAG6/GET4/UBL4A complex is cytosolic. That gives a falsifiable prediction rather than a vibe:

    if the complex is nonspecific bead/background    -> equally present on both baits
    if it is cytosolic carry-over                    -> higher on DNAJA1 than on the ER-lumenal DNAJB11
    if it is a genuine shared co-chaperone partner   -> enriched over input on at least one bait

Four parts:
  A  enrichment over the reference input at 35 C (campaign targets GA33_A1_enrich / GA33_B11_enrich,
     ceilings 0.990 / 0.993), as a percentile, with the baits themselves as positive controls
  B  the compartment test: DNAJA1 minus DNAJB11 enrichment for the complex against the proteome, with an
     abundance-matched permutation null (the complex is abundant, and abundant proteins are not a random
     draw from the enrichment distribution)
  C  does the complex respond to anything in GA_33 -- heat 43 vs 35, staurosporine 10 vs 0, per bait,
     from the joint model with a BR block
  D  the HSPB1 numbers already on record, side by side

Writes data/campaign/cm31_bag6.json.
"""
import os, json
import numpy as np, pandas as pd
from pdpipe import io, stats as PS

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
C = f"{ROOT}/data/campaign"
CPLX = ["BAG6", "GET4", "UBL4A", "GET3"]                       # GET3/ASNA1 is the ATPase BAG6 hands off to
CTRL = ["DNAJA1", "DNAJB11", "HSPB1", "HSPA8", "HSPA1A", "STUB1", "RPL7", "GAPDH"]
RNG = np.random.default_rng(0)


def plain(ds):
    ds.samples = ds.samples.copy()
    for c in ds.samples.columns:
        if str(ds.samples[c].dtype) == "str":
            ds.samples[c] = ds.samples[c].astype(object)
    return ds


Z = np.load(f"{C}/targets.npz", allow_pickle=True)
names = list(Z["names"].astype(str)); Y = Z["Y"].astype(float)
meta = json.load(open(f"{C}/targets_meta.json"))
U = pd.read_csv(f"{C}/union.tsv", sep="\t")["accession"].astype(str).values
pos = {a: i for i, a in enumerate(U)}

ga33 = plain(io.load(io.load_config("ga33")))
P = ga33.proteins.reset_index(drop=True)
acc = (P["uniprot_id"] if "uniprot_id" in P else P["accession"]).astype(str).values
gene = P["gene"].astype(str).values
gi = {}
for g in CPLX + CTRL:
    w = np.nonzero(gene == g)[0]
    if len(w): gi[g] = int(w[0])

A1, B11, INP = Y[:, names.index("GA33_A1_enrich")], Y[:, names.index("GA33_B11_enrich")], Y[:, names.index("GA33_input")]
out = {}

print("=" * 104)
print("A. ENRICHMENT OVER INPUT at 35 C  (percentile within each bait's own distribution; 100 = most enriched)")
print("=" * 104)
print(f"{'gene':<9} {'DNAJA1 enrich':>14} {'pct':>5} | {'DNAJB11 enrich':>15} {'pct':>5} | {'input level':>12} {'pct':>5}")
rows = {}
for g in CPLX + CTRL:
    if g not in gi or acc[gi[g]] not in pos: continue
    i = pos[acc[gi[g]]]
    r = {}
    for nm, v in (("a1", A1), ("b11", B11), ("inp", INP)):
        r[nm] = float(v[i]) if np.isfinite(v[i]) else None
        r[nm + "_pct"] = float(np.nanmean(v < v[i]) * 100) if np.isfinite(v[i]) else None
    rows[g] = r
    f = lambda x: f"{x:>14.3f}" if x is not None else f"{'NA':>14}"
    p = lambda x: f"{x:>5.0f}" if x is not None else f"{'NA':>5}"
    tag = "  <-- BAIT" if g in ("DNAJA1", "DNAJB11") else ("  <-- complex" if g in CPLX else "")
    print(f"{g:<9} {f(r['a1'])} {p(r['a1_pct'])} | {f(r['b11'])[1:]} {p(r['b11_pct'])} | "
          f"{f(r['inp'])[2:]} {p(r['inp_pct'])}{tag}")
out["A_enrichment"] = rows

print()
print("=" * 104)
print("B. COMPARTMENT TEST  DNAJA1 minus DNAJB11 enrichment, vs an abundance-matched null")
print("=" * 104)
d = A1 - B11
ok = np.isfinite(d) & np.isfinite(INP)
idx = [pos[acc[gi[g]]] for g in CPLX if g in gi and acc[gi[g]] in pos and ok[pos[acc[gi[g]]]]]
obs = float(np.mean(d[idx]))
# abundance-matched permutation: draw replacements from the same input-level decile as each member
dec = np.full(len(U), -1); q = np.nanpercentile(INP[ok], np.arange(0, 101, 10))
dec[ok] = np.clip(np.searchsorted(q, INP[ok], side="right") - 1, 0, 9)
null = np.empty(20000)
pools = {k: np.nonzero(ok & (dec == k))[0] for k in range(10)}
for s in range(len(null)):
    null[s] = np.mean([d[RNG.choice(pools[dec[i]])] for i in idx])
pv = float((np.abs(null - np.mean(d[ok])) >= abs(obs - np.mean(d[ok]))).mean())
print(f"  complex members used: {[g for g in CPLX if g in gi]}")
print(f"  mean (DNAJA1 - DNAJB11) enrichment, complex : {obs:+.3f} log2")
print(f"  proteome mean                               : {np.mean(d[ok]):+.3f} log2")
print(f"  abundance-matched null, 20,000 draws        : {null.mean():+.3f} [{np.percentile(null,2.5):+.3f}, "
      f"{np.percentile(null,97.5):+.3f}]   two-sided p = {pv:.4f}")
for g in CPLX:
    if g in rows and rows[g]["a1"] is not None and rows[g]["b11"] is not None:
        print(f"    {g:<7} A1 - B11 = {rows[g]['a1'] - rows[g]['b11']:+.3f}")
out["B_compartment"] = dict(obs=obs, proteome=float(np.mean(d[ok])), null_mean=float(null.mean()),
                            null_ci=[float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))], p=pv)

print()
print("=" * 104)
print("C. DOES THE COMPLEX RESPOND TO ANYTHING IN GA_33?  joint model, all 12 conditions + BR block")
print("=" * 104)
S = ga33.samples.reset_index(drop=True)
D, nm = PS.design(S, block=True)
fit = PS.ebayes(PS.lmfit(ga33.X[S["column"]], D))


def con(a, b):
    c = np.zeros(len(nm)); c[nm.index(a)] = 1; c[nm.index(b)] = -1
    return PS.contrast(fit, c)


CONS = [("DNAJA1  heat 43 vs 35", "21A|0|43", "21A|0|35"),
        ("DNAJA1  heat 37 vs 35", "21A|0|37", "21A|0|35"),
        ("DNAJA1  stau 10 vs 0 ", "21A|10|35", "21A|0|35"),
        ("DNAJB11 heat 43 vs 35", "24|0|43", "24|0|35"),
        ("DNAJB11 heat 37 vs 35", "24|0|37", "24|0|35"),
        ("DNAJB11 stau 10 vs 0 ", "24|10|35", "24|0|35")]
res = {}
hdr = "".join(f"{g:>17}" for g in CPLX if g in gi)
print(f"{'contrast':<23}{hdr}")
for lab, a, b in CONS:
    r = con(a, b); cells, rec = [], {}
    for g in CPLX:
        if g not in gi: continue
        i = gi[g]; lf, qq = r["logFC"].iloc[i], r["q"].iloc[i]
        rec[g] = dict(logFC=float(lf), q=float(qq))
        cells.append(f"{lf:>+9.3f} q{qq:>6.3f}")
    res[lab.strip()] = rec
    print(f"{lab:<23}" + "".join(cells))
out["C_ga33_response"] = res

print()
print("=" * 104)
print("D. THE SAME PROTEINS IN THE HSPB1 RUNS  (on record)")
print("=" * 104)
print(f"{'gene':<9} {'GA22_part pct':>14} {'GA24_part pct':>14}   (HSPB1 bound:free; additional_text_11)")
for g in CPLX:
    if g not in gi or acc[gi[g]] not in pos: continue
    i = pos[acc[gi[g]]]; c = []
    for t in ("GA22_part_base", "GA24_part_base"):
        v = Y[:, names.index(t)]
        c.append(f"{np.nanmean(v < v[i]) * 100:>14.0f}" if np.isfinite(v[i]) else f"{'NA':>14}")
    print(f"{g:<9}" + "".join(c))

json.dump(out, open(f"{C}/cm31_bag6.json", "w"), indent=1, default=str)
print(f"\nwrote {C}/cm31_bag6.json")
