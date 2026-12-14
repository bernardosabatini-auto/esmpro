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
    # n_chains in a cf04 table is the number of chains the run USED, so at NMAX it saturates at NMAX and
    # cannot distinguish a protein with 201 depositions from one with 1,487. The pre-registered prediction
    # -- that every mover is an accession still capped -- is a statement about the UNCAPPED count, which
    # lives only in the chain table. Without this the prediction is untestable from cf10's own output.
    ap.add_argument("--chains", default="", help="work/chains_<tag>.tsv; adds the uncapped chain total")
    # Catalogues written before cf04 carried provenance have no nmax column. Naming the cap explicitly
    # is what lets the cap-40 baseline be recomputed on the same conditional footing as cap 200;
    # without it the two would be compared on different denominators, which is the whole trap.
    ap.add_argument("--cap", type=int, default=0, help="override the cap when the tables predate nmax")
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

    # THE CONDITIONAL DENOMINATOR. A chain draw can only move an accession that has more chains than the
    # cap; every other accession contributes all of its chains, in canonical order, in every run, and is
    # reproducible by construction. Pooling the two gives a Jaccard that is ~99 % arithmetic -- it rises
    # towards 1 as the cap rises simply because fewer proteins are sampled at all, which is the opposite
    # of a stability improvement. The capped-only figure is the one that answers the question asked.
    capped = None
    cap = a.cap or max((int(R[n]["nmax"].iloc[0]) for n in names if "nmax" in R[n].columns), default=0)
    caps = {int(R[n]["nmax"].iloc[0]) for n in names if "nmax" in R[n].columns}
    if len(caps) > 1:
        sys.exit(f"runs were made at different caps {sorted(caps)}. Tier counts and the geometry columns "
                 f"are not comparable across caps -- compare WITHIN a cap, never across.")
    print(f"  cap in force: {cap}" + (" (from --cap; the tables carry no nmax)" if a.cap else ""),
          flush=True)
    if a.chains and cap:
        tot_all = pd.read_csv(a.chains, sep="\t", usecols=["accession"]).groupby("accession").size()
        capped = set(tot_all.index[tot_all.values > cap]) & common
        print(f"\nof the {len(common):,} accessions analysed by every run, {len(capped):,} have more "
              f"than nmax={cap} chains and are therefore SAMPLED; the remaining "
              f"{len(common)-len(capped):,} are deterministic by construction.", flush=True)

    rows = []
    # Two Jaccards, because they answer different questions and are easy to confuse. "min pairwise" is
    # the worst agreement between any TWO runs. "all" is |intersection of all| / |union of all|, which
    # is what PREREGISTERED.md quotes and what degrades as runs are added. Printing one and comparing
    # it to the other is how a baseline silently shifts.
    def jac_all(ss):
        u = len(set.union(*ss))
        return (len(set.intersection(*ss)) / u) if u else float("nan")

    hdr = (f"\n{'tier':<22}" + "".join(f"{n:>12}" for n in names)
           + f"{'minJ pair':>11}{'J all':>9}{'movers':>8}"
           + (f"{'minJ|cap':>10}{'J all|cap':>11}{'capped n':>10}" if capped is not None else ""))
    print(hdr)
    for t in TIERS:
        js = [jac(sets[x][t], sets[y][t]) for x, y in itertools.combinations(names, 2)]
        allm = set.union(*[sets[n][t] for n in names]) - set.intersection(*[sets[n][t] for n in names])
        ja = jac_all([sets[n][t] for n in names])
        extra = ""
        if capped is not None:
            cs = [sets[n][t] & capped for n in names]
            cj = [jac(x, y) for x, y in itertools.combinations(cs, 2)]
            nu = len(set.union(*cs))
            extra = (f"{min(cj):>10.3f}{jac_all(cs):>11.3f}{nu:>10}" if nu
                     else f"{'n/a':>10}{'n/a':>11}{0:>10}")
        print(f"{t:<22}" + "".join(f"{len(sets[n][t]):>12}" for n in names)
              + f"{min(js):>11.3f}{ja:>9.3f}{len(allm):>8}" + extra)
        for acc in sorted(allm):
            rows.append(dict(tier=t, accession=acc,
                             **{n: acc in sets[n][t] for n in names}))

    # tier membership as a whole: a protein is stable when every run puts it in exactly the same tiers.
    key = {n: {acc: tuple(acc in sets[n][t] for t in TIERS) for acc in common} for n in names}
    stable = sum(1 for acc in common if len({key[n][acc] for n in names}) == 1)
    print(f"\nidentical tier membership in every run: {stable}/{len(common)} "
          f"({100*stable/max(len(common),1):.2f} %)", flush=True)
    if capped:
        sc = sum(1 for acc in capped if len({key[n][acc] for n in names}) == 1)
        print(f"  restricted to the {len(capped)} SAMPLED accessions: {sc}/{len(capped)} "
              f"({100*sc/len(capped):.2f} %) -- the figure that is not diluted by proteins "
              f"the draw cannot touch", flush=True)

    M = pd.DataFrame(rows)
    if len(M):
        # Did the mover have an exact p or a sampled one? Under a permutation-null seed change ONLY
        # sampled ones can move, and a mover with p_mode == exact there is a bug, not instability.
        ref = R[names[0]].set_index("accession")
        for c in ("p_mode", "n_chains", "n_entries", "between_mean", "p", "q"):
            if c in ref.columns:
                M[c] = [ref[c].get(x, np.nan) for x in M["accession"]]
        if a.chains:
            tot = (pd.read_csv(a.chains, sep="\t", usecols=["accession"])
                     .groupby("accession").size())
            M["n_chains_total"] = [tot.get(x, np.nan) for x in M["accession"]]
            if cap:
                # The pre-registration: a protein can only move between chain draws if the draw had a
                # choice to make, i.e. if it has more chains than the cap. Reported, not assumed.
                ok = int((M["n_chains_total"] > cap).sum())
                print(f"\npre-registered check at nmax={cap}: {ok}/{len(M)} mover rows are accessions "
                      f"with more than {cap} chains "
                      f"({'PREDICTION HOLDS' if ok == len(M) else 'PREDICTION FAILS'})", flush=True)
                if ok != len(M):
                    bad = M[M["n_chains_total"] <= cap]
                    print(bad.to_string(index=False), flush=True)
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
                cols = ["accession"] + names + [c for c in ("p_mode", "n_chains", "n_chains_total",
                                                           "n_entries", "p", "q") if c in sub.columns]
                print(sub[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
