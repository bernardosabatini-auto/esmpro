"""cf04: from a pile of pairwise distances to a defensible list.

cf03 measured every pair. This decides which differences are real and which are artefacts, and then asks
the actual question: does a protein's conformation depend on WHAT IT IS BOUND TO, or is it just floppy?

The filters are constants at the top of this file so that changing one does not mean re-running the sweep,
and so that the list can be regenerated at a different stringency without touching the measurement.

THE TEST. For each accession we have a distance matrix over its chains and a label per chain (alone =
monomer or homo-oligomer; bound = hetero-complex). The question is whether the labels explain the matrix.
That is a PERMANOVA: pseudo-F from the between/within decomposition of the distance matrix, with a null
built by permuting the labels. It is the right test here for one specific reason -- a protein that is
simply mobile has a big matrix and a big within-group term, so it does not score. Ranking on raw RMSD
would put every floppy protein at the top, which is the failure mode this whole design is built to avoid.

WHAT COUNTS AS REPLICATED. A conformer must be seen in at least two entries that are not the same study:
different PDB id AND different first author or different primary citation. Crystal packing is the one
confound no amount of geometry can exclude, and a conformation that two independent groups obtained is the
only cheap evidence against it. Space group would be the textbook check, but RCSB assembly files do not
carry _symmetry (cf01), so provenance stands in for crystal form.
"""
import os, sys, json, zlib, math, argparse, collections
import numpy as np
import pandas as pd

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"       # large intermediates, gitignored
RESULTS = f"{PROJ}/results" # small, tracked outputs
CONF = WORK

# ---- filters (a pair failing any of these is not a measurement of anything)
COV_MIN = 0.70        # shared residues / observed residues, for BOTH chains. Confound #2: a "conformational
                      # change" at a domain boundary is usually a domain missing from one of the two models.
MAX_MISMATCH = 0.02   # fraction of shared positions where the residue type differs: mutants and chimeras
RES_MAX = 4.0         # A; a model worse than this cannot support a claim about a 2 A difference
# ---- what counts as a difference
SAME_CUT = 1.0        # A RMSD; chains closer than this are the same conformer
HIT_RMSD = 2.0        # A RMSD; the minimum difference worth calling a distinct conformation
FOLD_TM = 0.70        # TM below this, at high coverage, is a fold change rather than a motion
HINGE_CORE = 0.50     # core fraction above this means a rigid piece moved; below, the core itself differs
NPERM = 5000


def load(tag):
    ch = pd.read_csv(f"{CONF}/chains_{tag}.tsv", sep="\t")
    P = dict(np.load(f"{CONF}/pairs_{tag}.npz"))
    pr = pd.DataFrame({k: v for k, v in P.items()})
    return ch, pr


def apply_filters(ch, pr):
    """-> pr with a boolean `ok`, plus a per-reason tally. Nothing is dropped; the reasons are reportable."""
    nmr = ch["expt"].fillna("").str.upper().str.contains("NMR")
    res = ch["resolution"].values
    bad_res = (~np.isnan(res) & (res > RES_MAX))
    # an NMR entry has no resolution; it is allowed, but its 20 models are one state, and cf01 already
    # keeps only model 1, so nothing further is needed here.
    # NOTE the parentheses: `|` binds tighter than `<` in Python, so dropping them silently compares the
    # OR of two arrays against 1 and marks almost nothing bad.
    chain_bad = bad_res | (ch["n_obs"].values < 1)
    i, j = pr["i"].values, pr["j"].values
    # max, not min. "Covered for BOTH chains" is n_shared / the LONGER chain; dividing by the shorter one
    # asks only that the fragment be covered, so a 41-residue peptide superposed on a 4,453-residue chain
    # scored 1.00. Those pairs cleared the 2 A bar 38.6% of the time against 16.0% for fully covered pairs,
    # which is an artefact signature rather than a biological one.
    cov = pr["n_shared"].values / np.maximum(1, np.maximum(pr["n_obs_i"].values, pr["n_obs_j"].values))
    mism = pr["n_mismatch"].values / np.maximum(1, pr["n_shared"].values)
    reasons = {
        "resolution": chain_bad[i] | chain_bad[j],
        "coverage": cov < COV_MIN,
        "mismatch": mism > MAX_MISMATCH,
    }
    bad = np.zeros(len(pr), bool)
    tally = {}
    for k, v in reasons.items():
        tally[k] = int((v & ~bad).sum())
        bad |= v
    pr = pr.copy()
    pr["cov"] = cov
    pr["mism"] = mism
    pr["ok"] = ~bad
    pr["nmr"] = nmr.values[i] | nmr.values[j]
    return pr, tally


def group_label(ctx):
    return np.where(ctx == "hetero", "bound", "alone")


def method_label(expt):
    """X-ray vs cryo-EM.

    THE CONFOUND THIS EXISTS FOR. 64 % of chains here are cryo-EM and 90 % of cryo-EM chains are in a
    hetero-complex, because that is what cryo-EM is used for; unbound structures are overwhelmingly X-ray.
    So "bound" is very nearly "cryo-EM", and cryo-EM models at 3-4 A differ from 1.8 A crystal structures
    for reasons that have nothing to do with a partner. Any context effect has to be shown to survive the
    method, so the same permutation test is run with method as the label and reported beside it.
    """
    e = pd.Series(expt).fillna("").str.upper()
    return np.where(e.str.contains("ELECTRON MICROSCOPY"), "em",
                    np.where(e.str.contains("X-RAY"), "xray", "other"))


def permanova(D, lab, nperm=NPERM, rng=None, block=None):
    """Pseudo-F on a distance matrix with a permutation null. Returns (F, p, n_alone, n_bound).

    `block` makes the permutation respect depositions, and it is the difference between a test about
    biology and a test about how often something was deposited. Chains from one PDB entry are not
    independent observations -- a GroEL assembly contributes fourteen near-identical copies -- and the
    context label is constant within an entry, so permuting CHAINS breaks the clustering and treats
    fourteen copies as fourteen pieces of evidence. With `block` holding a per-chain entry id, labels are
    permuted at the entry level, which is the unit that was actually sampled. Pass block=None only for
    the method/ligand control tests, where the label genuinely varies within an entry.

    Anderson's statistic: SS_total from all pairs, SS_within from same-group pairs, F = (SSb/(g-1)) /
    (SSw/(n-g)). Permuting the labels and recomputing gives the null; no distributional assumption is made,
    which matters because these distances are nothing like normal.

    Every permutation is evaluated at once. For a group indicator m, the within-group sum of squared
    distances is just m^T D^2 m / 2, so B permutations are one einsum over a (B, n) indicator matrix --
    not B passes of Python. The loop version of this was 27 million calls and would have taken hours.
    """
    rng = rng or np.random.default_rng(0)
    n = len(lab)
    na = int((lab == "alone").sum()); nbd = int((lab == "bound").sum())
    if na < 2 or nbd < 2:
        return np.nan, np.nan, na, nbd
    D2 = (D ** 2).astype(np.float64)
    tot = D2.sum() / 2.0
    sst = tot / n

    # exact enumeration is impossible here, but the achievable p-value floor is 1/(nperm+1); when the
    # number of distinct label assignments is smaller than nperm the test is simply conservative.
    M = np.zeros((nperm + 1, n))
    M[0] = (lab == "alone").astype(float)
    if block is None:
        idx = np.argsort(rng.random((nperm, n)), axis=1)[:, :na]
        np.put_along_axis(M[1:], idx, 1.0, axis=1)
    else:
        # Permute whole depositions. Each entry carries its own label (constant within the entry by
        # construction), so a permutation is a reassignment of the entry-level label vector.
        b = np.asarray(block)
        uniq, inv = np.unique(b, return_inverse=True)
        blab = np.zeros(len(uniq))
        for k in range(len(uniq)):
            blab[k] = 1.0 if (lab[inv == k] == "alone").all() else 0.0
        nb_alone = int(blab.sum())
        if nb_alone < 1 or nb_alone >= len(uniq):
            # one side is a single deposition, or every entry is the same label: nothing to permute, and
            # the test cannot say anything. Report it rather than returning a p-value of 1/(nperm+1).
            return float("nan"), float("nan"), na, nbd
        bidx = np.argsort(rng.random((nperm, len(uniq))), axis=1)[:, :nb_alone]
        B = np.zeros((nperm, len(uniq)))
        np.put_along_axis(B, bidx, 1.0, axis=1)
        M[1:] = B[:, inv]
    Mb = 1.0 - M
    # Group sizes PER permutation. Under chain permutation they are constant at (na, nbd), but under block
    # permutation entries carry different numbers of chains, so a permuted split is not an (na, nbd) split.
    # Dividing by the observed sizes there would compare each null F against a differently-normalised
    # statistic and inflate significance.
    ka = M.sum(1); kb = n - ka
    with np.errstate(divide="ignore", invalid="ignore"):
        ssw = (np.einsum("bi,ij,bj->b", M, D2, M) / 2.0 / np.maximum(ka, 1)
               + np.einsum("bi,ij,bj->b", Mb, D2, Mb) / 2.0 / np.maximum(kb, 1))
        F = (sst - ssw) / (ssw / (n - 2))
        F[(ka < 2) | (kb < 2)] = np.nan
    if not np.isfinite(F[0]):
        return np.nan, np.nan, na, nbd
    p = (1 + np.sum(F[1:] >= F[0])) / (1 + np.isfinite(F[1:]).sum())
    return float(F[0]), float(p), na, nbd


def conformer_clusters(D, cut=SAME_CUT):
    """COMPLETE linkage at `cut` A: every member of a conformer is within `cut` of every other member.

    This was single linkage, and single linkage chains. A protein whose structures span a continuum gets
    merged end to end into one cluster, so it reports one conformer and is then discarded for not having
    two. That is how MAD2L1 -- the textbook fold-switcher, 12.4 A between its two states -- came out of the
    first run with n_conformers = 1.
    """
    n = D.shape[0]
    if n < 2:
        return np.zeros(n, int)
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    Z = linkage(squareform(D, checks=False), method="complete")
    return fcluster(Z, t=cut, criterion="distance") - 1


def n_entries_of(sub):
    """Distinct PDB depositions behind a set of chains."""
    return len(set(sub["pdb"]))


def independent(sub):
    """Supported by more than one STUDY: distinct PDB ids and distinct provenance.

    This is the crystal-packing defence and it is strict on purpose, but it is only *required* for the
    context tier, which is the novel claim. Requiring it everywhere threw away CLIC1, COMT, MAD2L1 and
    alpha-synuclein -- conformational changes that are real and independently documented, just not twice
    in the PDB by two different groups. For the isolation and fold-switch tiers it is reported, not
    imposed.
    """
    pdbs = set(sub["pdb"])
    prov = {(str(a), str(p)) for a, p in zip(sub["author"].fillna(""), sub["pubmed"].fillna(""))}
    return len(pdbs) >= 2 and len(prov) >= 2


def bh(p):
    """Benjamini-Hochberg q-values, NaN-safe."""
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    v = p[ok]
    if not len(v):
        return q
    o = np.argsort(v)
    m = len(v)
    qs = np.minimum.accumulate((v[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.clip(qs, 0, 1)
    q[ok] = out
    return q


def acc_rng(acc, seed, salt=0):
    """A generator depending only on this accession, the seed and which test it is for.

    There used to be one generator for all of analyse(), consumed in dict-insertion order, so an
    accession's permutation null depended on how many accessions ran before it and on whether each of
    those also ran the method test. Adding a species, or re-running with --xray-only, moved every
    subsequent p-value. `salt` keeps the context, method and ligand tests on separate streams so adding
    a control cannot shift the tests that already exist.
    """
    return np.random.default_rng([seed, salt, zlib.crc32(acc.encode())])


def analyse(ch, pr, nperm=NPERM, seed=0):
    use = pr[pr["ok"].values & ~pr["nmr"].values]
    rows = []
    by = collections.defaultdict(list)
    for t in use.itertuples(index=False):
        by[ch["accession"].values[t.i]].append(t)
    for acc, items in by.items():
        idx = sorted({t.i for t in items} | {t.j for t in items})
        pos = {g: k for k, g in enumerate(idx)}
        n = len(idx)
        if n < 2:
            continue
        D = np.zeros((n, n)); T = np.ones((n, n)); CF = np.ones((n, n))
        seen = np.zeros((n, n), bool)
        for t in items:
            a, b = pos[t.i], pos[t.j]
            D[a, b] = D[b, a] = t.rmsd
            T[a, b] = T[b, a] = t.tm
            CF[a, b] = CF[b, a] = t.core_frac
            seen[a, b] = seen[b, a] = True
        # An unmeasured pair (one a filter removed) is NOT a zero distance, and leaving it as zero would
        # make a filtered-out pair look like two identical conformers. The matrix has to be complete, so
        # chains are dropped until it is -- greedily, worst-connected first, rather than dropping every
        # chain that is missing any single link.
        adj = seen | np.eye(n, dtype=bool)
        alive = np.ones(n, bool)
        while alive.sum() >= 2:
            sub_adj = adj[np.ix_(alive, alive)]
            if sub_adj.all():
                break
            miss = (~sub_adj).sum(1)
            drop = np.where(alive)[0][int(np.argmax(miss))]
            alive[drop] = False
        if alive.sum() < 2:
            continue
        keep = np.where(alive)[0]
        idx = [idx[k] for k in keep]
        D, T, CF = D[np.ix_(keep, keep)], T[np.ix_(keep, keep)], CF[np.ix_(keep, keep)]
        sub = ch.iloc[idx]
        lab = group_label(sub["ctx"].values)
        ent = sub["pdb"].values
        # The context p-value permutes DEPOSITIONS, not chains (see permanova). Entry counts per group are
        # carried out so a reader can see when one side rests on a single deposit.
        F, p, na, nb = permanova(D, lab, nperm, acc_rng(acc, seed, 0), block=ent)
        e_alone = len(set(ent[lab == "alone"]))
        e_bound = len(set(ent[lab == "bound"]))
        # How many distinct entry-level label assignments exist at all. This is the resolution limit of
        # the test: p cannot fall below ~1/n_block_assign (and ~2/n for a balanced split, where an
        # assignment and its complement give identical F). A protein with 3 depositions per side has 20
        # assignments and a floor near 0.05-0.10 NO MATTER how large the conformational difference is, so
        # a non-significant p here often means "too few depositions", not "no effect". Carried as a column
        # so that distinction is visible in the table instead of inferred.
        n_block_assign = math.comb(e_alone + e_bound, e_alone) if (e_alone and e_bound) else 0
        # the same test with method as the label: if this is as strong as the context test, the context
        # result is not about partners. Method varies within a deposition, so this one permutes chains.
        ml = method_label(sub["expt"].values)
        ml2 = np.where(ml == "em", "bound", "alone")        # reuse the two-group machinery
        Fm, pm, nem, nxr = (permanova(D, ml2, nperm, acc_rng(acc, seed, 1))
                            if len(set(ml)) > 1 else (np.nan, np.nan, 0, 0))
        frac_em_bound = float(np.mean(ml[lab == "bound"] == "em")) if nb else np.nan
        frac_em_alone = float(np.mean(ml[lab == "alone"] == "em")) if na else np.nan
        cl = conformer_clusters(D)
        iu = np.triu_indices(len(idx), 1)
        # two senses of "this conformer was seen more than once", reported separately:
        #   multi-entry  - at least two PDB depositions (cheap, weak)
        #   independent  - at least two depositions from different studies (the crystal-packing defence)
        big = [c for c in np.unique(cl) if independent(sub.iloc[np.where(cl == c)[0]])]
        multi = [c for c in np.unique(cl) if n_entries_of(sub.iloc[np.where(cl == c)[0]]) >= 2]
        rows.append(dict(
            accession=acc, n_chains=len(idx), n_alone=na, n_bound=nb,
            n_entries_alone=e_alone, n_entries_bound=e_bound, n_block_assign=n_block_assign,
            n_entries=sub["pdb"].nunique(), n_studies=sub["pubmed"].nunique(),
            max_rmsd=float(D[iu].max()), med_rmsd=float(np.median(D[iu])), min_tm=float(T[iu].min()),
            min_core_frac=float(CF[iu].min()),
            alone_max=float(D[np.ix_(lab == "alone", lab == "alone")].max()) if na >= 2 else np.nan,
            bound_max=float(D[np.ix_(lab == "bound", lab == "bound")].max()) if nb >= 2 else np.nan,
            between_mean=float(D[np.ix_(lab == "alone", lab == "bound")].mean()) if na and nb else np.nan,
            F=F, p=p, F_method=Fm, p_method=pm,
            frac_em_bound=frac_em_bound, frac_em_alone=frac_em_alone,
            n_conformers=int(len(np.unique(cl))),
            n_repl_conformers=len(big), n_multi_conformers=len(multi)))
    return pd.DataFrame(rows)


def tier(S):
    """Three answers to three different questions; a protein can be in more than one.

    The replication bar differs by tier on purpose. The context tier (B) is the novel claim -- that a
    protein's conformation tracks what it is bound to -- so it carries the strict bar: an FDR-controlled
    permutation test AND both conformers seen by two different groups. Tiers A and C report states that
    are the product itself, and there a single careful study is evidence; `n_repl_conformers` is still in
    the table so a user can impose the strict bar themselves.
    """
    S = S.copy()
    S["q"] = bh(S["p"].values)
    A = ((S["alone_max"] >= HIT_RMSD) & (S["n_multi_conformers"] >= 2)).fillna(False)
    # Both groups must span at least two depositions. Without it a "context effect" can rest on one
    # deposit per side, where the comparison is between two experiments rather than between two states.
    B = ((S["q"] <= 0.05) & (S["between_mean"] >= HIT_RMSD) & (S["n_alone"] >= 2) &
         (S["n_bound"] >= 2) & (S["n_repl_conformers"] >= 2) &
         (S["n_entries_alone"] >= 2) & (S["n_entries_bound"] >= 2)).fillna(False)
    C = ((S["min_tm"] <= FOLD_TM) & (S["n_multi_conformers"] >= 2)).fillna(False)
    S["tierA_isolation"] = A
    S["tierB_context"] = B
    S["tierC_foldswitch"] = C
    # Does the partner explain more than the microscope? Reported, not imposed -- a protein can genuinely
    # be both (its bound forms really are the EM ones), so this is a flag for reading the row, not a gate.
    S["context_beats_method"] = (S["F"] > S["F_method"].fillna(0)).fillna(False)
    return S


def organisms(path=f"{WORK}/accession_organism.tsv"):
    """accession -> (taxid, organism name), from the UniProt FASTA headers cf07 fetched.

    The species label is DESCRIPTIVE ONLY. It says which organism's protein a row is about; it never
    joins two rows together. Every comparison in this pipeline is still between two structures of the
    SAME UniProt accession, so it is within one species by construction and no alignment exists anywhere.
    Asking the question "in each species" means partitioning the answers, not pooling the evidence.
    """
    if not os.path.exists(path):
        print(f"  no organism table at {path}; species columns will be blank", flush=True)
        return {}
    T = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    return {a: (t, o) for a, t, o in zip(T["accession"], T["taxid"], T["organism"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pass1")
    ap.add_argument("--label", default="human",
                    help="names the file written to results/; 'human' keeps the original catalogue name")
    ap.add_argument("--nperm", type=int, default=NPERM)
    ap.add_argument("--xray-only", action="store_true",
                    help="drop every non-X-ray chain: the control for the cryo-EM/bound confound")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    ch, pr = load(a.tag)
    pr, tally = apply_filters(ch, pr)
    print(f"pairs {len(pr)}; dropped {int((~pr['ok']).sum())} "
          f"({tally}); NMR-involving {int(pr['nmr'].sum())}", flush=True)
    if a.xray_only:
        xr = method_label(ch["expt"].values) == "xray"
        pr = pr[xr[pr["i"].values] & xr[pr["j"].values]]
        print(f"  X-RAY ONLY control: {int(xr.sum())}/{len(ch)} chains, {len(pr)} pairs kept", flush=True)
    S = tier(analyse(ch, pr, a.nperm))
    org = organisms()
    S["taxid"] = [org.get(x, ("", ""))[0] for x in S["accession"]]
    S["organism"] = [org.get(x, ("", ""))[1] for x in S["accession"]]
    S = S.sort_values(["tierB_context", "F"], ascending=False)
    sfx = a.suffix or ("_xray" if a.xray_only else "")
    S.to_csv(f"{CONF}/accessions_{a.tag}{sfx}.tsv", sep="\t", index=False)
    # the full catalogue is the real product, not just the tiers, so a compressed copy goes to
    # results/ where it is tracked; the uncompressed one stays in work/ with the intermediates.
    os.makedirs(RESULTS, exist_ok=True)
    S.to_csv(f"{RESULTS}/accessions_{a.label}{sfx}.tsv.gz", sep="\t", index=False, compression="gzip")
    if not sfx:
        pr.to_csv(f"{CONF}/pairs_{a.tag}_filtered.tsv.gz", sep="\t", index=False, compression="gzip")
    tested = int(np.isfinite(S["p"].values).sum())
    print(f"accessions analysed {len(S)}; context test run on {tested} "
          f"(needs >=2 chains in BOTH groups); p<=0.05 {int((S['p']<=0.05).sum())} "
          f"vs {0.05*tested:.0f} expected by chance; q<=0.05 {int((S['q']<=0.05).sum())}")
    for t in ("tierA_isolation", "tierB_context", "tierC_foldswitch"):
        print(f"  {t}: {int(S[t].sum())}")
    B = S[S["tierB_context"]]
    print(f"  of the {len(B)} context hits, {int(B['context_beats_method'].sum())} have F(context) > "
          f"F(method); median EM fraction bound {B['frac_em_bound'].median():.2f} vs "
          f"alone {B['frac_em_alone'].median():.2f}")
    # ---- the same question, asked separately in each species.
    # Partitioned, not pooled: a row is only ever compared with other structures of its own accession, so
    # a species' answer rests entirely on that species' own structures. The BH correction stays GLOBAL --
    # the catalogue is one experiment, and re-running BH inside each species would quietly buy back
    # significance by shrinking the family size.
    if S["organism"].astype(bool).any():
        S["species"] = S["organism"].str.replace(r"\s*\(strain.*", "", regex=True).replace("", "(unknown)")
        g = S.groupby("species")
        P = pd.DataFrame({
            "n_analysed": g.size(),
            "n_tested": g["p"].apply(lambda x: int(np.isfinite(x).sum())),
            "tierA_isolation": g["tierA_isolation"].sum(),
            "tierB_context": g["tierB_context"].sum(),
            "tierC_foldswitch": g["tierC_foldswitch"].sum(),
        })
        P["any_tier"] = g.apply(
            lambda d: int((d["tierA_isolation"] | d["tierB_context"] | d["tierC_foldswitch"]).sum()),
            include_groups=False)
        P = P.sort_values("any_tier", ascending=False)
        P.to_csv(f"{RESULTS}/species_{a.label}{sfx}.tsv", sep="\t")
        print(f"\nper species ({len(P)} organisms with >=1 analysed protein; "
              f"{int((P['any_tier'] > 0).sum())} have at least one hit):", flush=True)
        print(P.head(20).to_string())
        print(f"  ...tail: {int((P['any_tier'] == 0).sum())} organisms contribute no hit; "
              f"{int((P['n_analysed'] == 1).sum())} have only one analysable protein", flush=True)

    cols = ["accession", "organism", "n_chains", "n_alone", "n_bound", "n_entries", "n_studies",
            "max_rmsd", "between_mean", "min_tm", "min_core_frac", "F", "q", "F_method", "p_method",
            "frac_em_bound", "frac_em_alone", "n_conformers", "n_repl_conformers"]
    print()
    print(S[S["tierB_context"]].head(25)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
