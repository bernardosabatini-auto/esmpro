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

WHAT THE TEST CANNOT DO, AND WHY THAT GETS ITS OWN TIER. The permutation unit is the deposition, so with e
depositions unbound and b bound there are only C(e+b, e) distinct label assignments and the p-value has a
hard floor at `p_floor`. One apo structure and one holo structure that differ by 20 A return p = 1.0 -- not
because the difference is small but because a single example on each side cannot distinguish "binding did
this" from "two labs did different experiments". Those proteins are kept as TIER B*, marked as untested
rather than quietly dropped, because the measured difference is still a measurement and is often the most
interesting row in the table. Tier B* is excluded from the headline "in at least one tier" count.

WHAT TIER B* IS NOT. Tier B earns its name from a between/within comparison: a merely mobile protein has a
big between-group term AND a big within-group term, so it does not score. An untested row has no such test
behind it, so the comparison has to travel with it explicitly -- `within_alone_mean`, `within_bound_mean`
and `ctx_ratio` -- or the tier degenerates into a ranking of floppy proteins. Measured on proteins the test
actively calls null, drawing one unbound chain against one bound chain gives a >= 2 A difference about a
quarter of the time; ctx_ratio >= 1.5 cuts that to about 2 %. Rows are therefore sorted and sub-flagged on
the ratio (`context_suggestive`), never on the raw difference, and every row carries `evidence=untested`
as a machine-readable column so a consumer that loses the tier name still cannot mistake it for a result.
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
# ---- tier B*, where no p-value is attainable and the between/within comparison has to be explicit
RATIO_SUGGESTIVE = 1.5  # between_mean / the larger within-label mean. Calibrated on proteins the test
                        # actively calls null (p > 0.5): ~2 % of them exceed it, against ~66 % of tier B.
CORE_MIN_REAL = 0.20    # below this the masked superposition found no rigid core, so the RMSD is not a
                        # measurement of a motion -- it is a failed comparison wearing a number.
RATIO_FLOOR = 0.25      # A. The smallest within-group spread ctx_ratio will divide by. Two depositions
                        # CAN agree to 3e-6 A -- a redeposition of the same coordinates -- and without a
                        # floor that protein (Q97EM8) sorted top of the tier at a ratio of 1.0e6. No pair
                        # of independent models resolves a real difference below this, so a smaller
                        # denominator is measuring deposition practice, not rigidity.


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
    if block is not None:
        # The null is 5,000 RANDOM draws from the assignment space, not an enumeration of it, so the
        # Monte-Carlo p fluctuates AROUND the exact floor instead of being bounded below by it: on the
        # v2 run 344 of 2,759 tested proteins returned a p below their own floor, one as low as 0.52x.
        # The exact permutation p is (#assignments at least as extreme)/(#assignments) and the observed
        # assignment always counts itself, so it can never be smaller than 1/C -- 2/C for a balanced
        # split, where an assignment and its complement give the same F. Clamping restores that and is
        # conservative in the one direction that matters: it can only remove a hit, never create one.
        nblk = len(uniq)
        exact = math.comb(nblk, nb_alone)
        p = max(p, (2.0 if 2 * nb_alone == nblk else 1.0) / exact)
    return float(F[0]), float(p), na, nbd


def within_mean(D, m, ent):
    """Mean distance among chains carrying one label, over pairs from DIFFERENT depositions only.

    THE CONTROL A ROW WITH NO P-VALUE WOULD OTHERWISE LACK. A between-group mean on its own cannot tell a
    protein whose shape tracks its partner from one that is simply mobile -- that separation is the entire
    reason the selection is a PERMANOVA and not an RMSD ranking. When the test cannot run, the comparison
    has to travel with the row explicitly instead, or tier B* silently becomes the floppy-protein list.

    SAME-DEPOSITION PAIRS ARE EXCLUDED, and that is the whole correctness of this function. Two chains of
    one entry share a specimen and a refinement, and symmetry- or NCS-constrained copies sit 0.0007 A
    apart; using them as the yardstick puts a near-zero number in the denominator of ctx_ratio and
    manufactures ratios in the thousands. The first run of this control ranked Q14626 top at 3,734 on
    exactly that -- two bound chains from one deposition. It is the same mistake as permuting chains
    rather than depositions, reappearing inside the control added to fix it. The between-group comparison
    is across depositions by construction (the context label is constant within an entry), so the
    yardstick it is measured against has to be across depositions too. A group with no two chains from
    different entries has NO usable estimate, and says so with NaN rather than with a flattering number.
    """
    idx = np.where(m)[0]
    if len(idx) < 2:
        return np.nan
    sub = D[np.ix_(idx, idx)]
    e = np.asarray(ent)[idx]
    iu = np.triu_indices(len(idx), 1)
    v = sub[iu][(e[:, None] != e[None, :])[iu]]
    return float(v.mean()) if len(v) else np.nan


def bh_cutoff(p, alpha=0.05):
    """The largest p-value this family of tests would call significant under Benjamini-Hochberg.

    Needed because "can this protein ever be significant" has to be asked against the bar actually in use.
    Tier B requires q <= 0.05 across thousands of tests, and the realised BH cutoff is far below the
    nominal 0.05 -- so a protein whose p_floor is 0.04 is reported as "tested and failed" when in truth no
    effect size could ever have got it into the tier. Comparing p_floor against this value instead of
    against 0.05 fixes that, and the error only ever runs one way: a protein with p_floor above the cutoff
    could not have been significant, so nothing that was genuinely tested gets excused by this.
    """
    v = np.sort(p[np.isfinite(p)])
    if not len(v):
        return np.nan
    m = len(v)
    k = np.nonzero(v <= alpha * np.arange(1, m + 1) / m)[0]
    return float(v[k[-1]]) if len(k) else alpha / m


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
        # The smallest p this protein could ever return. An assignment and its complement give the same F
        # (the statistic is symmetric in the two groups), so a BALANCED split's floor is 2/C, not 1/C.
        p_floor = ((2.0 if e_alone == e_bound else 1.0) / n_block_assign) if n_block_assign else np.nan
        # Depositions are not the only constraint. PERMANOVA needs >= 2 CHAINS per group, so a protein with
        # a single unbound chain has NO attainable p however many depositions back the other side. Leaving
        # p_floor set from the deposition count there would mark such a row "testable" and plot it on the
        # resolvable side of the power figure while it is in fact untestable. `why_untested` keeps the two
        # reasons apart.
        if na < 2 or nb < 2:
            p_floor = np.nan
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
            p_floor=p_floor,
            n_entries=sub["pdb"].nunique(), n_studies=sub["pubmed"].nunique(),
            max_rmsd=float(D[iu].max()), med_rmsd=float(np.median(D[iu])), min_tm=float(T[iu].min()),
            min_core_frac=float(CF[iu].min()),
            alone_max=float(D[np.ix_(lab == "alone", lab == "alone")].max()) if na >= 2 else np.nan,
            bound_max=float(D[np.ix_(lab == "bound", lab == "bound")].max()) if nb >= 2 else np.nan,
            between_mean=float(D[np.ix_(lab == "alone", lab == "bound")].mean()) if na and nb else np.nan,
            within_alone_mean=within_mean(D, lab == "alone", ent),
            within_bound_mean=within_mean(D, lab == "bound", ent),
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
    # Tier B* -- a large alone-vs-bound difference in a protein the test could never have resolved.
    # These are NOT proteins that were tested and failed. With e depositions alone and b bound there are
    # only C(e+b, e) distinct entry-level label assignments, so the smallest p the test can return is
    # p_floor; when p_floor > 0.05 no conformational difference, however large, can come out significant.
    # One apo deposition and one holo deposition 20 A apart sit at p = 1.0 by construction. Dropping those
    # silently would hide exactly the examples a reader most wants to see, so they are KEPT AND MARKED.
    #
    # What the mark does NOT claim is causation. A single apo from one lab and a single holo from another
    # differ in construct, crystal form, temperature, resolution and method as well as in partner, and
    # nothing in this dataset separates those. `n_studies`, `n_entries_alone`, `n_entries_bound` and
    # `p_floor` travel with every such row so the reader can see precisely how thin the evidence is.
    # Testability is judged against the bar actually in use (BH over this whole family), not against a
    # nominal 0.05. Against 0.05 the pipeline called ~640 proteins "tested and failed" that could never
    # have reached q <= 0.05 at any effect size.
    cut = bh_cutoff(S["p"].values)
    # "Testable" must mean "could this row ever have ENTERED TIER B", not "did a p-value come back".
    # Tier B also demands two depositions on each side, so a protein with one unbound deposition against
    # twenty-seven bound ones has a usable p_floor, is barred from B by the deposition rule, and -- if
    # testability ignored that rule -- would be barred from B* by ~testable too, and vanish unmarked.
    # That is precisely the outcome this tier exists to prevent; P74903 (1 vs 27 depositions, 18.1 A) is
    # the largest single-apo difference in the catalogue and was being dropped silently.
    testable = ((S["p_floor"] <= cut) & S["p"].notna()
                & (S["n_entries_alone"] >= 2) & (S["n_entries_bound"] >= 2)).fillna(False)
    S["bh_cutoff"] = cut
    S["context_testable"] = testable
    both = (S["n_alone"] >= 1) & (S["n_bound"] >= 1)
    S["why_untested"] = np.where(
        testable, "tested",
        np.where(~both, "one_group_only",
                 np.where((S["n_alone"] < 2) | (S["n_bound"] < 2), "too_few_chains",
                          "too_few_depositions")))
    # How far above its own floor the observed labelling sat. 1.0 means the true labelling gave the highest
    # pseudo-F of EVERY achievable labelling -- the strongest statement the design can make about a protein
    # it cannot formally resolve. Values above ~2 mean the observed labelling sits in the worse half, which
    # is evidence AGAINST a context effect even with no significance available.
    S["p_over_floor"] = S["p"] / S["p_floor"]
    # between / within. Tier B earns its name from this ratio via the PERMANOVA; an untested row has to
    # carry it explicitly or the tier degenerates into a list of mobile proteins.
    # floored, so a protein deposited twice with identical coordinates cannot divide its way to the top
    wmax = S[["within_alone_mean", "within_bound_mean"]].max(axis=1, skipna=True)
    S["ctx_ratio"] = S["between_mean"] / wmax.clip(lower=RATIO_FLOOR)
    # "no control" means no usable estimate on EITHER side -- which is now a question about depositions,
    # not chain counts: five bound chains from one entry give five chains and still no yardstick.
    S["no_within_control"] = S[["within_alone_mean", "within_bound_mean"]].isna().all(axis=1)

    # `& ~B` is redundant TODAY -- the clamp guarantees p >= p_floor, so q<=0.05 implies p_floor <= cut
    # implies testable -- but it is the only thing standing between a future change to the clamp or to
    # bh_cutoff and cf05 emitting the SAME pair twice, once as `context` and once as `context_untested`,
    # with identical name/other and no error anywhere. It costs nothing; the assert says so out loud.
    Bs = (both & (S["between_mean"] >= HIT_RMSD) & ~testable & ~B).fillna(False)
    assert not (B & Bs).any(), "a protein is in both tier B and tier B*; the two must be disjoint"
    # Of the untested rows, the ones a reader should look at first: the context spread clearly exceeds the
    # spread within either label, the superposition found a real rigid core, and the underpowered test (if
    # it ran at all) put the true labelling at its own floor. RATIO_SUGGESTIVE is calibrated, not guessed:
    # on proteins the test actively calls null it is exceeded about 2 % of the time.
    S["tierA_isolation"] = A
    S["tierB_context"] = B
    S["tierBstar_untested"] = Bs
    S["context_suggestive"] = (Bs & (S["ctx_ratio"] >= RATIO_SUGGESTIVE)
                               & (S["min_core_frac"] >= CORE_MIN_REAL)
                               & ((S["p_over_floor"] <= 1.01) | S["p"].isna())).fillna(False)
    S["tierC_foldswitch"] = C
    # One machine-readable word, so a consumer that loses the tier name still cannot mistake these rows
    # for evidence. A tier string can be renamed or grepped wrong; this column is the filter that matters.
    # Same vocabulary as cf05's column of the same name. They diverged once -- cf04 wrote "" where cf05
    # wrote "threshold" -- so a consumer filtering `evidence == "threshold"` against the catalogue got
    # zero rows and no error. The whole point of this column is to survive a lost tier name; two
    # vocabularies defeat that.
    S["evidence"] = np.where(B, "tested", np.where(Bs, "untested", np.where(A | C, "threshold", "")))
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
    cut = float(S["bh_cutoff"].iloc[0]) if len(S) else float("nan")
    print(f"  BH cutoff for q<=0.05 over this family: p<={cut:.2g} (NOT 0.05); "
          f"context-TESTABLE against it: {int(S['context_testable'].sum())}")
    print(f"  reason not tested: "
          f"{S['why_untested'].value_counts().reindex(['tested','too_few_depositions','too_few_chains','one_group_only']).fillna(0).astype(int).to_dict()}")
    for t in ("tierA_isolation", "tierB_context", "tierBstar_untested", "tierC_foldswitch"):
        print(f"  {t}: {int(S[t].sum())}")
    Bs = S[S["tierBstar_untested"]]
    if len(Bs):
        print(f"  tier B* ({len(Bs)}): median between_mean {Bs['between_mean'].median():.2f} A, "
              f"{int((Bs['between_mean'] >= 5).sum())} at >=5 A; "
              f"{int(((Bs['n_entries_alone'] == 1) | (Bs['n_entries_bound'] == 1)).sum())} rest on a single "
              f"deposition on one side; {int((Bs['n_studies'] < 2).sum())} on a single study")
        print(f"    within-group control: {int(Bs['no_within_control'].sum())} have none at all; "
              f"of the rest, {int((Bs['ctx_ratio'] < 1).sum())} have a within-label spread AS LARGE as the "
              f"context effect they claim (ctx_ratio < 1)")
        print(f"    context_suggestive (ctx_ratio>={RATIO_SUGGESTIVE}, real core, p at its own floor): "
              f"{int(S['context_suggestive'].sum())}")
        print(f"    no rigid core (min_core_frac<{CORE_MIN_REAL}): {int((Bs['min_core_frac'] < CORE_MIN_REAL).sum())} "
              f"-- RMSD there is a failed comparison, not a motion")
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
            "tierBstar_untested": g["tierBstar_untested"].sum(),
            "tierC_foldswitch": g["tierC_foldswitch"].sum(),
        })
        # any_tier deliberately EXCLUDES tier B*: those rows carry a measured difference but no test, and
        # folding them into the headline count would let untested rows inflate a number readers take as
        # evidence. They are reported as their own column, right beside it.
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
    scols = ["accession", "organism", "n_alone", "n_bound", "n_entries_alone", "n_entries_bound",
             "p_floor", "why_untested", "between_mean", "within_alone_mean", "within_bound_mean",
             "ctx_ratio", "min_core_frac", "n_studies"]
    # Sorted on ctx_ratio, NOT on raw difference. Sorting a tier with no test on effect size alone puts
    # the most mobile proteins at the top and invites them to be read as the strongest results.
    print(f"\ntier B* (large alone-vs-bound difference, no test attainable) -- top 25 of "
          f"{int(S['tierBstar_untested'].sum())} by between/within ratio:")
    print(S[S["tierBstar_untested"]].nlargest(25, "ctx_ratio")[scols].to_string(index=False))


if __name__ == "__main__":
    main()
