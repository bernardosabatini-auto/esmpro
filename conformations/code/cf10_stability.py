"""cf10: how much of the catalogue is a function of a random seed rather than of the structures.

TWO DIFFERENT SEEDS, and conflating them is the mistake this script exists to prevent.

  chain draw (cf03 --seed)   At most 40 chains per accession are used, drawn stratified across context
                             labels. A protein with 300 depositions therefore contributes a SAMPLE, and a
                             different seed gives a different distance matrix. This is the stability that
                             matters to a reader: it moves the measurements themselves.
  permutation null (cf04 --seed)  Which 5,000 label assignments the Monte-Carlo null draws. Since the
                             exact branch enumerates every assignment for spaces of 5,000 or fewer, this
                             seed can only move proteins whose space is larger -- and that prediction is
                             checked here rather than asserted, by reporting movers split on `p_mode`.

Reported per tier: the count in each run, the Jaccard over the accessions that ALL runs analysed, and the
proteins that move. Jaccard over the common analysed set is the honest denominator: a protein absent from
one run's table because its pairs were filtered out is not a tier disagreement.

  python cf10_stability.py --runs seed0=results/accessions_allspecies.tsv.gz seed1=... --label chain_draw
"""
import os, sys, argparse, itertools
import numpy as np
import pandas as pd

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
RESULTS = f"{PROJ}/results"
TIERS = ["tierA_isolation", "tierB_context", "tierBstar_untested", "tierC_foldswitch"]


def jac(a, b):
    u = len(a | b)
    return (len(a & b) / u) if u else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/accessions_*.tsv.gz")
    ap.add_argument("--label", default="stability")
    ap.add_argument("--out", default=f"{RESULTS}/stability")
    a = ap.parse_args()

    R = {}
    for spec in a.runs:
        name, _, path = spec.partition("=")
        R[name] = pd.read_csv(path, sep="\t")
        print(f"{name}: {len(R[name])} accessions from {path}", flush=True)
    names = list(R)
    common = set.intersection(*[set(d["accession"]) for d in R.values()])
    print(f"\nanalysed by ALL {len(names)} runs: {len(common)} accessions "
          f"(union {len(set.union(*[set(d['accession']) for d in R.values()]))})", flush=True)

    sets = {n: {t: set(d.loc[d[t].fillna(False).astype(bool), "accession"]) & common for t in TIERS}
            for n, d in R.items()}
    rows = []
    print(f"\n{'tier':<22}" + "".join(f"{n:>12}" for n in names) + f"{'min Jaccard':>14}{'movers':>9}")
    for t in TIERS:
        js = [jac(sets[x][t], sets[y][t]) for x, y in itertools.combinations(names, 2)]
        allm = set.union(*[sets[n][t] for n in names]) - set.intersection(*[sets[n][t] for n in names])
        print(f"{t:<22}" + "".join(f"{len(sets[n][t]):>12}" for n in names)
              + f"{min(js):>14.3f}{len(allm):>9}")
        for acc in sorted(allm):
            rows.append(dict(tier=t, accession=acc,
                             **{n: acc in sets[n][t] for n in names}))

    # tier membership as a whole: a protein is stable when every run puts it in exactly the same tiers.
    key = {n: {acc: tuple(acc in sets[n][t] for t in TIERS) for acc in common} for n in names}
    stable = sum(1 for acc in common if len({key[n][acc] for n in names}) == 1)
    print(f"\nidentical tier membership in every run: {stable}/{len(common)} "
          f"({100*stable/max(len(common),1):.2f} %)", flush=True)

    M = pd.DataFrame(rows)
    if len(M):
        # Did the mover have an exact p or a sampled one? Under a permutation-null seed change ONLY
        # sampled ones can move, and a mover with p_mode == exact there is a bug, not instability.
        ref = R[names[0]].set_index("accession")
        for c in ("p_mode", "n_chains", "n_entries", "between_mean", "p", "q"):
            if c in ref.columns:
                M[c] = [ref[c].get(x, np.nan) for x in M["accession"]]
        out = f"{a.out}_{a.label}.tsv"
        M.to_csv(out, sep="\t", index=False)
        print(f"\nmovers by p_mode (as of {names[0]}):", flush=True)
        if "p_mode" in M.columns:
            print(pd.crosstab(M["tier"], M["p_mode"].fillna("(none)")).to_string(), flush=True)
        print(f"wrote {out}", flush=True)
        for t in TIERS:
            sub = M[M["tier"] == t]
            if len(sub) and t == "tierB_context":
                print(f"\ntier B movers ({len(sub)}):", flush=True)
                cols = ["accession"] + names + [c for c in ("p_mode", "n_chains", "n_entries", "p", "q")
                                                if c in sub.columns]
                print(sub[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
