"""cf14_regress: the free regression test between two sweeps.

An accession at or below the chain cap contributes ALL of its chains, in canonical order, at either
cap -- `stratified_cap` returns np.arange(len(sub)) for it. Its pairs are therefore the same pairs,
computed from the same coordinates, and every number must agree to the last bit. Anything else is a
code change leaking into a run that was supposed to differ only in how deep proteins were sampled.

This is free in the sense that it needs no new computation and no ground truth: the two sweeps that
already ran are each other's reference over the sub-cap majority.

    python cf14_regress.py --a cap40_fix --b cap200_f0

WHERE THE CAP IS APPLIED. cf03 writes the FULL chain table -- every chain of every accession, in
canonical (accession, pdb, chain, up_beg) order -- and applies the cap only when choosing which rows
to pair. chains_<tag>.tsv is therefore byte-identical across caps and across chain-draw seeds, and the
`i`/`j` columns are global row indices into that shared table. So the two runs are directly comparable
with no remapping: a pair present in both runs is the same (i, j).

Sub-cap accessions are those whose ROW COUNT IN THE CHAIN TABLE is at most the smaller of the two caps.
An earlier version of this test identified them as "equal chain count in both runs", which is vacuous
here -- the counts are equal for every accession because the table is the same table.

The test holds only between two runs of the same geometry code. A deliberate change to cf02 or to the
pair filters breaks it by design; such a change is measured separately, against its own baseline.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

CONF = os.environ.get("CONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROV = ("nmax", "chain_seed", "budget")
# Everything cf03 writes per pair. All of it is compared; a test that checked only the headline
# columns would pass while n_shared or the coverage denominator moved underneath it.
COLS = ("n_shared", "n_obs_i", "n_obs_j", "rmsd", "core_frac", "core_rmsd", "tm", "max_dev", "n_mismatch")
IDENT = ("pdb", "chain", "accession", "up_beg", "n_obs")


def load(tag):
    ch = pd.read_csv(f"{CONF}/work/chains_{tag}.tsv", sep="\t", usecols=list(IDENT))
    for c in ("pdb", "chain", "accession"):
        ch[c] = ch[c].astype(str)
    P = dict(np.load(f"{CONF}/work/pairs_{tag}.npz"))
    prov = {k: int(P.pop(k)) for k in PROV if k in P}
    return ch, P, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--tol", type=float, default=0.0, help="0 means bit-identical, which is the claim")
    ap.add_argument("--min-pairs", type=int, default=100_000,
                    help="refuse to report a PASS over fewer pairs than this")
    a = ap.parse_args()

    chA, PA, provA = load(a.a)
    chB, PB, provB = load(a.b)
    print(f"  {a.a}: {len(chA):,} chains, {len(PA['i']):,} pairs, provenance {provA}", flush=True)
    print(f"  {a.b}: {len(chB):,} chains, {len(PB['i']):,} pairs, provenance {provB}", flush=True)

    # A test that compares a run against itself passes with a large and reassuring pair count while
    # checking nothing. So does a pair of runs that differ in neither cap nor chain seed.
    if a.a == a.b or provA == provB:
        sys.exit(f"  REFUSING TO RUN: {a.a} and {a.b} have identical provenance ({provA}); this "
                 f"comparison would pass vacuously.")
    if "nmax" not in provA or "nmax" not in provB:
        sys.exit("  REFUSING TO RUN: a pair table predates the provenance fields, so the cap that "
                 "produced it is unknown and sub-cap accessions cannot be identified.")
    # cf03 writes every per-pair column it computes; a file whose job is to catch drift must not take
    # the completeness of COLS on faith from a comment.
    extra = (set(PA) | set(PB)) - {"i", "j"} - set(COLS)
    if extra:
        sys.exit(f"  REFUSING TO RUN: cf03 writes columns this test does not compare: {sorted(extra)}")

    # The two runs must have written the SAME chain table. If they did not, the row indices below
    # refer to different chains in each run and nothing downstream would mean anything.
    same_rows = len(chA) == len(chB) and chA.equals(chB)
    print(f"\n  chain table: {len(chA):,} rows in A, {len(chB):,} in B -- "
          f"{'IDENTICAL' if same_rows else 'DIFFERENT -- STOP'}", flush=True)
    if not same_rows:
        for c in IDENT:
            if len(chA) == len(chB):
                d = int((chA[c].values != chB[c].values).sum())
                if d:
                    print(f"    column {c}: {d:,} rows differ", flush=True)
        sys.exit(2)

    cap = min(provA.get("nmax", 10**9), provB.get("nmax", 10**9))
    nper = chA.groupby("accession", sort=False).size()
    sub = set(nper.index[nper.values <= cap])
    keep = chA["accession"].isin(sub).values
    print(f"  accessions: {len(nper):,} total, {len(sub):,} with at most {cap} chains "
          f"(the smaller of the two caps), covering {int(keep.sum()):,} chain rows", flush=True)

    def pairmask(P):
        i, j = P["i"].astype(np.int64), P["j"].astype(np.int64)
        m = keep[i] & keep[j]
        # (i, j) is a global row index pair, identical in meaning across runs. 734,093 rows needs
        # 20 bits, so a 32-bit shift cannot collide.
        return m, (i[m] << 32) | j[m]

    mA, kA = pairmask(PA)
    mB, kB = pairmask(PB)
    print(f"  sub-cap pairs: {int(mA.sum()):,} in A, {int(mB.sum()):,} in B", flush=True)
    if int(mA.sum()) < a.min_pairs:
        sys.exit(f"  REFUSING TO REPORT: only {int(mA.sum()):,} pairs compared, below --min-pairs "
                 f"{a.min_pairs:,}. A test over almost nothing passes for the wrong reason.")
    if int(mA.sum()) != int(mB.sum()) or not np.array_equal(np.sort(kA), np.sort(kB)):
        inA = len(np.setdiff1d(kA, kB, assume_unique=False))
        inB = len(np.setdiff1d(kB, kA, assume_unique=False))
        print(f"  PAIR SETS DIFFER over sub-cap accessions ({inA:,} only in A, {inB:,} only in B) "
              f"-- the pair filter moved. STOP", flush=True)
        sys.exit(2)

    oA, oB = np.argsort(kA, kind="stable"), np.argsort(kB, kind="stable")
    bad = 0
    print(f"\n  {'column':<12} {'max |A-B|':>14}  {'rows differing':>14}  {'NaN in A':>10}", flush=True)
    for c in COLS:
        va = PA[c][mA][oA].astype(np.float64)
        vb = PB[c][mB][oB].astype(np.float64)
        # NaN is not an exotic case here: a pair with no rigid core can leave core_rmsd undefined.
        # `np.abs(va - vb) > tol` is False for NaN-vs-NaN AND for NaN-vs-number, so a plain
        # difference test would score a genuine NaN/number disagreement as a match.
        na, nb = np.isnan(va), np.isnan(vb)
        d = np.abs(va - vb)
        differ = (na != nb) | (~na & ~nb & (d > a.tol))
        nd = int(differ.sum())
        bad += nd
        fin = d[~na & ~nb]
        print(f"  {c:<12} {(fin.max() if fin.size else 0.0):>14.3e}  {nd:>14,}  "
              f"{int(na.sum()):>10,}", flush=True)
    print(f"\n  REGRESSION {'PASS' if bad == 0 else 'FAIL'}: {bad:,} values differ over "
          f"{mA.sum():,} sub-cap pairs x {len(COLS)} columns", flush=True)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
