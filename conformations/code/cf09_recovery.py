"""cf09: what this catalogue recovers from the two reference sets it replaces, and what it misses.

The claim behind this project is that neither CoDNaS (conformational diversity) nor the Saldano apo/holo
set (ligand-induced change) records WHAT ELSE WAS IN THE ASSEMBLY, so neither can be asked the question
here. That claim is only worth anything if this catalogue can be shown to contain what they contain --
and, where it does not, to say exactly which rule dropped the target rather than leaving a gap.

The earlier version of this comparison ran against the HUMAN slice, which is the wrong denominator: both
reference sets are mostly not human, so most of the misses were "not a human protein", which measures
nothing. This runs against the all-species catalogue, where every reference target is in principle in
scope, and reports the miss reason per target.

A target counts as IN SCOPE when both of its states map through SIFTS to the same UniProt accession and
that accession was analysed (>= 2 chains that survived the pair filters). Anything else is a coverage
statement about the PDB mapping, not about the selection rules, and is reported separately.

  python cf09_recovery.py --ref data/external/ensembles/codnas.csv --partner other --set codnas

The two reference CSVs are not in git (data/ is gitignored). They come from the EigenFold splits:
  curl -sL -o codnas.csv https://raw.githubusercontent.com/bjing2016/EigenFold/master/splits/codnas.csv
  curl -sL -o apo.csv    https://raw.githubusercontent.com/bjing2016/EigenFold/master/splits/apo.csv
"""
import os, sys, gzip, argparse, collections
import numpy as np
import pandas as pd

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK, RESULTS = f"{PROJ}/work", f"{PROJ}/results"

TIERS = ["tierA_isolation", "tierB_context", "tierBstar_untested", "tierC_foldswitch"]
SCORED = ["tierA_isolation", "tierB_context", "tierC_foldswitch"]


def pdb_chain(s):
    """'1k0n.A.pdb' -> ('1k0n', 'A'). The chain is the AUTHOR chain id in these files."""
    f = str(s).split(".")
    return (f[0].lower(), f[1]) if len(f) >= 2 else (None, None)


def sifts_for(path, want):
    """{(pdb, author_chain): accession} for just the entries asked for.

    Streamed rather than loaded: the full SIFTS map is tens of millions of rows and this needs a few
    hundred of them. Both the author chain id and the label_asym id appear in the same column across
    SIFTS releases, so the lookup is tried on the chain id as given and nothing is inferred when it fails.
    """
    out = collections.defaultdict(set)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line[0] == "#" or line.startswith("PDB\t"):
                continue
            f = line.split("\t")
            if len(f) < 3 or f[0] not in want:
                continue
            # the SET of accessions, not the first one. A chimera (Pin1 fused to MBP, 5b3z/5bmy) maps to
            # two; taking whichever SIFTS listed first makes the two states of one target disagree
            # whenever the file order differs between them, and the target is then blamed on the
            # reference set rather than on the lookup.
            out[(f[0], f[1])].add(f[2])
    return dict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference CSV (apo.csv / codnas.csv)")
    ap.add_argument("--partner", default="other", help="column holding the second state")
    ap.add_argument("--set", dest="setname", required=True)
    ap.add_argument("--catalogue", default=f"{RESULTS}/accessions_allspecies.tsv.gz")
    ap.add_argument("--chains", default=f"{WORK}/chains_allspecies_v2.tsv")
    ap.add_argument("--sifts", default=f"{ROOT}/data/external/sifts/pdb_chain_uniprot.tsv.gz")
    ap.add_argument("--out", default=f"{RESULTS}/recovery")
    a = ap.parse_args()

    R = pd.read_csv(a.ref)
    A = [pdb_chain(x) for x in R["name"]]
    # The second state is the whole point of a recovery test. Falling back to no partner at all
    # produces "both entries parsed: 0", every pair a miss, and exit 0 -- a run that looks like a
    # catastrophic recovery failure but is a mistyped column name. apo.csv calls it `holo`,
    # codnas.csv calls it `other`.
    if a.partner not in R.columns:
        sys.exit(f"--partner {a.partner!r} is not a column of {os.path.basename(a.ref)}; "
                 f"it has {sorted(R.columns)}")
    B = [pdb_chain(x) for x in R[a.partner]]
    want = {p for p, _ in A + B if p}
    S2A = sifts_for(a.sifts, want)
    hit = len({p for (p, _) in S2A})
    if hit < 0.5 * len(want):
        sys.exit(f"SIFTS matched only {hit}/{len(want)} requested entries -- the id namespace or case "
                 f"has changed; refusing to report a recovery rate built on failed lookups")
    cat = pd.read_csv(a.catalogue, sep="\t")
    cat_i = cat.set_index("accession")
    ch = pd.read_csv(a.chains, sep="\t", usecols=["pdb", "accession"], dtype=str)
    have_entry = set(ch["pdb"])
    analysed = set(cat["accession"])

    rows = []
    for k in range(len(R)):
        (pa, ca), (pb, cb) = A[k], B[k]
        sa, sb = S2A.get((pa, ca), set()), S2A.get((pb, cb), set())
        shared = sorted(sa & sb)
        # of the accessions both states share, prefer one the catalogue actually analysed: for a fusion
        # construct the question is about the domain this pipeline measured, not about the tag.
        acc = next((x for x in shared if x in analysed), shared[0] if shared else None)
        aa, ab = ";".join(sorted(sa)), ";".join(sorted(sb))
        r = dict(set=a.setname, name=R["name"].values[k], partner=(R[a.partner].values[k]
                 if a.partner in R.columns else ""), pdb_A=pa, chain_A=ca, pdb_B=pb, chain_B=cb,
                 acc_A=aa, acc_B=ab, accession=acc or "",
                 entry_A_parsed=pa in have_entry, entry_B_parsed=pb in have_entry)
        if acc and acc in analysed:
            c = cat_i.loc[acc]
            c = c.iloc[0] if isinstance(c, pd.DataFrame) else c
            r["in_catalogue"] = True
            for t in TIERS:
                r[t] = bool(c[t])
            for f in ("organism", "n_chains", "n_entries", "max_rmsd", "min_tm", "between_mean",
                      "n_conformers", "n_multi_conformers", "n_repl_conformers", "q", "p_floor"):
                r[f] = c[f] if f in c else np.nan
            r["in_any_scored"] = any(bool(c[t]) for t in SCORED)
        else:
            r["in_catalogue"] = False
            r["in_any_scored"] = False
            for t in TIERS:
                r[t] = False
        rows.append(r)
    D = pd.DataFrame(rows)

    # --- why each target is not in a scored tier. The order matters: the first rule that stops a target
    # is the one reported, so "below the 2 A threshold" never masks "never got into the catalogue".
    def why(r):
        if not r["accession"]:
            return "no common UniProt accession for the two states"
        if not r["in_catalogue"]:
            return "accession not analysed (needs >= 2 chains through the pair filters)"
        if r["in_any_scored"]:
            return "recovered"
        # Tier B* is IN the catalogue -- a large unbound-vs-bound difference the test could not resolve.
        # Without this branch such a target is reported as a threshold or replication failure, which
        # reads as a coverage gap when the protein is in fact present and marked (2oug, 17.7 A).
        if r.get("tierBstar_untested"):
            return "in catalogue as tier B* (context difference no test could resolve)"
        if float(r.get("max_rmsd", 0) or 0) < 2.0 and float(r.get("min_tm", 1) or 1) > 0.70:
            return "largest difference in the whole accession is below 2 A"
        if float(r.get("n_multi_conformers", 0) or 0) < 2:
            return "second conformer appears in only one PDB deposition"
        return "other"
    D["why"] = [why(r) for _, r in D.iterrows()]

    out = f"{a.out}_{a.setname}.tsv"
    os.makedirs(RESULTS, exist_ok=True)
    D.to_csv(out, sep="\t", index=False)

    n = len(D)
    nmap = int((D.accession != "").sum())
    print(f"\n=== {a.setname}: {n} reference pairs ===", flush=True)
    print(f"  both entries parsed by this pipeline : {int((D.entry_A_parsed & D.entry_B_parsed).sum())}")
    print(f"  both states on ONE UniProt accession : {nmap}"
          f"  ({D['accession'].replace('', np.nan).nunique()} distinct accessions)")
    print(f"  accession analysed here              : {int(D.in_catalogue.sum())}")
    # THE DENOMINATOR IS THE MAPPED SET, not the analysed one. "Analysed" already excludes targets this
    # pipeline's own >= 2-chain rule discarded, and quoting a rate over it would hide that rule's cost in
    # the denominator while still listing it as a miss reason -- scoring the exam and setting it.
    print(f"  RECOVERED (in a scored tier)         : {int(D.in_any_scored.sum())} of {nmap} mapped "
          f"({100*D.in_any_scored.sum()/max(nmap,1):.0f} %); "
          f"{int(D.in_any_scored.sum())} of {int(D.in_catalogue.sum())} analysed")
    print(f"  + marked tier B* (not counted above)  : "
          f"{int((D.tierBstar_untested & ~D.in_any_scored).sum())}")
    for t in TIERS:
        print(f"    {t:<22}: {int(D[t].sum())}")
    print("  miss reasons:")
    for k, v in D[~D.in_any_scored]["why"].value_counts().items():
        print(f"    {v:>4}  {k}")
    sc = D[D.in_catalogue]
    if len(sc):
        print(f"  in-scope targets: median max_rmsd {sc['max_rmsd'].median():.2f} A, "
              f"{int((sc['max_rmsd'] >= 2).sum())} of {len(sc)} reach 2 A somewhere in the accession")
    miss = D[D.in_catalogue & ~D.in_any_scored]
    if len(miss):
        cols = ["name", "partner", "accession", "organism", "max_rmsd", "min_tm", "n_conformers",
                "n_multi_conformers", "why"]
        print(f"  in scope but not recovered ({len(miss)}):")
        print(miss[cols].to_string(index=False), flush=True)
    print(f"  wrote {out}", flush=True)


if __name__ == "__main__":
    main()
