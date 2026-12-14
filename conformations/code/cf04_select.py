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
import os, sys, json, zlib, math, argparse, collections, itertools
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
EXACT_MAX = 5000      # when the entry-level assignment space is no larger than this, ENUMERATE it instead
                      # of sampling it. Same cost (the einsum runs over the same number of rows), and the
                      # p-value stops being a random variable: it becomes the exact permutation p, which
                      # is what the floor arithmetic in this file has always assumed it was.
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
SHORT_AA = 80           # median observed residues. TM is length-normalised and is unforgiving below this,
                        # where a few angstroms of terminal movement is most of the molecule.
BIG_ASSEMBLY = 20       # distinct polymer chains. With nucleic acid present as well, this is the ribosome
                        # / spliceosome / polymerase regime, where a peripheral protein is built into
                        # density differently in every reconstruction.


PROV = ("nmax", "chain_seed", "budget")   # 0-d arrays cf03 stores beside the pair columns, not columns


def load(tag):
    ch = pd.read_csv(f"{CONF}/chains_{tag}.tsv", sep="\t")
    P = dict(np.load(f"{CONF}/pairs_{tag}.npz"))
    # The sweep's own parameters travel in the pair file so that a catalogue says which chain cap and
    # which chain draw produced it, rather than relying on a filename. Older pair tables predate this
    # and report nothing instead of guessing.
    prov = {k: int(P.pop(k)) for k in PROV if k in P}
    pr = pd.DataFrame({k: v for k, v in P.items()})
    print(f"  sweep provenance: {prov or 'absent (pair table predates it)'}", flush=True)
    return ch, pr, prov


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
    """Two groups, from whichever vocabulary the label column uses.

    `hetero` is the assembly/contact label's word for "has a partner chain"; `holo` is cf12's word for
    "has a ligand"; `bound` is accepted so a hand-made label file can say what it means. Everything else
    is the reference group. Listing the bound words rather than testing `!= "alone"` keeps a typo in a
    label file from silently becoming a second group with its own meaning.
    """
    return np.where(np.isin(np.asarray(ctx).astype(str), ("hetero", "holo", "bound")), "bound", "alone")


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


def permanova(D, lab, nperm=NPERM, rng=None, block=None, exact_max=EXACT_MAX):
    """Pseudo-F on a distance matrix with a permutation null. Returns (F, p, n_alone, n_bound, info).

    EXACT WHERE IT CAN BE. The entry-level assignment space is C(E, e), and for most proteins here that is
    a small number -- three depositions against four is 35 assignments, not 5,000. Sampling 5,000 draws
    from a space of 35 does not make the test finer; it makes the p-value a random variable with a
    resolution it does not have, and the error runs BOTH ways: the clamp below removes the half that falls
    under the exact floor, and nothing removes the half above it, so a protein whose exact p is 0.0046 can
    report 0.0054 and miss the bar. When the space is no larger than `exact_max` it is enumerated instead
    and the p-value is exact: no seed, no clamp, no noise. `info["mode"]` records which was used.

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
    info = dict(mode="", n_assign=0, p_floor=np.nan)
    if na < 2 or nbd < 2:
        return np.nan, np.nan, na, nbd, info
    D2 = (D ** 2).astype(np.float64)
    tot = D2.sum() / 2.0
    sst = tot / n

    obs = (lab == "alone").astype(float)
    nb_alone = nblk = 0
    if block is None:
        M = np.zeros((nperm + 1, n))
        M[0] = obs
        idx = np.argsort(rng.random((nperm, n)), axis=1)[:, :na]
        np.put_along_axis(M[1:], idx, 1.0, axis=1)
        info["mode"] = "mc"
    else:
        # RESTRICTED PERMUTATION, and the restriction has to follow the label.
        #
        # With the assembly label (cf01) every chain of one PDB entry carries the same label, so an entry
        # is the exchangeable unit and a permutation is a reassignment of entry-level labels. With the
        # per-chain CONTACT label (cf08) that is no longer true: GroEL's seven GroES-capped subunits and
        # its seven uncapped ones sit in one deposition with different labels. Collapsing such an entry to
        # a single label does not merely approximate -- it puts the OBSERVED labelling outside the space
        # being enumerated, and the exact p-value then counts zero assignments at least as extreme as the
        # one observed and returns p = 0 for a space of three. A permutation p-value of zero is not a
        # small p-value, it is a broken one, and it would have been an automatic tier B hit.
        #
        # So the space is a PRODUCT of independent components, chosen so the observed labelling is always
        # in it by construction:
        #   - entries whose chains all share one label are exchanged among themselves, as before. This is
        #     the between-deposition evidence, and it is confounded with lab, construct and method.
        #   - each MIXED entry has its own chain labels permuted within that entry, preserving its own
        #     label counts. This is within-deposition evidence: one specimen, one refinement, one lab, so
        #     it is the cleanest contrast in the dataset -- and it does not exist at all under the
        #     assembly label, which is the whole reason the contact label is worth computing.
        # When no entry is mixed the mixed component is empty and this is EXACTLY the old space, so the
        # assembly-label catalogue is unchanged.
        b = np.asarray(block)
        uniq, inv = np.unique(b, return_inverse=True)
        nblk = len(uniq)
        isal = (lab == "alone")
        pure_k, mixed_k = [], []
        for k in range(nblk):
            m = inv == k
            (pure_k if (isal[m].all() or not isal[m].any()) else mixed_k).append(k)
        pure_alone = [k for k in pure_k if isal[inv == k].all()]
        n_pure, a_pure = len(pure_k), len(pure_alone)
        # components: (chain positions, number of options, k of n for that component)
        comps = []
        # Chains whose label cannot move: every pure entry carries the same label, so there is nothing to
        # exchange between them. They still have to be WRITTEN -- leaving them out of the null means every
        # permuted row calls them `bound`, and when they are all `alone` the observed labelling is then
        # not in its own space. That is the same class of error as the mixed-entry one above, and the
        # assert below catches both.
        base = np.zeros(n)
        if n_pure and 0 < a_pure < n_pure:
            comps.append(("entries", np.array(pure_k), n_pure, a_pure))
        elif n_pure:
            base[np.isin(inv, pure_k)] = float(a_pure == n_pure)
        for k in mixed_k:
            pos = np.where(inv == k)[0]
            comps.append(("chains", pos, len(pos), int(isal[pos].sum())))
        n_assign = 1
        for _, _, nn, kk in comps:
            n_assign *= math.comb(nn, kk)
        info["n_assign"] = n_assign
        info["n_mixed_blocks"] = len(mixed_k)
        if n_assign < 2:
            # one side is a single deposition, or every entry carries the same label and none is mixed:
            # nothing to permute, and the test cannot say anything. Report it rather than returning
            # 1/(nperm+1).
            return float("nan"), float("nan"), na, nbd, info

        def options(nn, kk):
            """All C(nn, kk) indicator rows, enumerating the smaller side and complementing it.

            C(E, E-1) is only E assignments, but written out as (E-1)-subsets it costs E x (E-1) indices,
            which for E in the thousands is a 200 MB array for a test with E rows in it."""
            s = min(kk, nn - kk)
            cnt = math.comb(nn, s)
            idx = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(nn), s)),
                              dtype=np.int64, count=cnt * s).reshape(cnt, s) if s else np.zeros((1, 0), int)
            O = np.zeros((cnt, nn))
            np.put_along_axis(O, idx, 1.0, axis=1)
            return (1.0 - O) if s != kk else O

        def place(B, kind, where, O):
            """Add one component's option matrix (rows x its own units) into the chain-level indicator.

            An entry-level component is expanded through `inv` via a FULL-WIDTH entry vector. Indexing
            the component's own columns with `inv` directly would address column `inv[c]` of a matrix
            whose columns are positions within the component -- the right shape and the wrong chains.
            """
            if kind == "chains":
                B[:, where] += O
            else:
                BL = np.zeros((len(O), nblk))
                BL[:, where] = O
                B += BL[:, inv]

        if n_assign <= exact_max:
            info["mode"] = "exact"
            opts = [options(nn, kk) for _, _, nn, kk in comps]
            grids = np.meshgrid(*[np.arange(len(o)) for o in opts], indexing="ij")
            B = np.zeros((n_assign, n)) + base
            for (kind, where, _, _), o, g in zip(comps, opts, grids):
                place(B, kind, where, o[np.ravel(g)])
        else:
            info["mode"] = "mc"
            B = np.zeros((nperm, n)) + base
            for kind, where, nn, kk in comps:
                pick = np.argsort(rng.random((nperm, nn)), axis=1)[:, :kk]
                O = np.zeros((nperm, nn))
                np.put_along_axis(O, pick, 1.0, axis=1)
                place(B, kind, where, O)
        # The observed labelling is row 0 either way. Under enumeration it ALSO appears inside B -- the
        # identity draw of every component -- which is what makes the p-value below exact rather than
        # exact-plus-one: the observed assignment counts itself once, as the permutation definition
        # requires, and is not added a second time. The assert is the guard that finding cost a day.
        assert info["mode"] != "exact" or np.any(np.all(B == obs, axis=1)), \
            "the observed labelling is not in the enumerated space; the permutation units are wrong"
        M = np.vstack([obs[None, :], B])
        # A space contains the complement of every member -- and so gives each pseudo-F twice, which
        # doubles the floor -- only when EVERY component is balanced. One unbalanced component is enough
        # to break it, so this is an `all`, not the old single balanced-split test.
        # ...and only when there are no FIXED chains either: `base` holds pure entries that cannot move,
        # and flipping the whole labelling would have to flip those too, which the space does not allow.
        free_pure = (not n_pure) or (0 < a_pure < n_pure)
        info["sym"] = 2.0 if (free_pure and all(2 * kk == nn for _, _, nn, kk in comps)) else 1.0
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
        return np.nan, np.nan, na, nbd, info
    # NaN marks an assignment that leaves a group with fewer than two chains: it has no pseudo-F and is
    # not part of the space. +inf is a different thing entirely -- a null assignment whose within-group
    # sum of squares is exactly zero, which happens when a group is two copies of identical coordinates.
    # That assignment is MAXIMALLY extreme and must count as such. The two branches disagreed about it:
    # the exact numerator dropped it (p too small) and the MC numerator kept it.
    fin = ~np.isnan(F[1:])
    nfin = int(fin.sum())
    nge = int(np.sum(F[1:][fin] >= F[0]))
    sym = float(info.get("sym", 1.0))
    if info["mode"] == "exact":
        # Exact permutation p: the fraction of the WHOLE assignment space at least as extreme as the one
        # observed. Assignments that leave a group with fewer than two chains have no pseudo-F and are
        # dropped from the space, numerator and denominator alike -- which is why the floor is measured
        # off `nfin` rather than off C(E, e). No clamp is applied and none is needed: the observed
        # assignment is in the space and counts itself, so p >= sym/nfin by construction.
        p = float(nge / max(nfin, 1))
        info["p_floor"] = sym / max(nfin, 1)
    else:
        p = (1 + nge) / (1 + nfin)
        if block is not None:
            # The null is 5,000 RANDOM draws from the assignment space, not an enumeration of it, so the
            # Monte-Carlo p fluctuates AROUND the exact floor instead of being bounded below by it: on the
            # v2 run 344 of 2,759 tested proteins returned a p below their own floor, one as low as 0.52x.
            # Clamping restores the bound and is conservative in the one direction that matters: it can
            # only remove a hit, never create one. It cannot fix the error ABOVE the floor, which is why
            # the exact branch exists and why this branch now runs only on spaces too big to enumerate.
            # The ATTAINABLE floor, not the combinatorial one. A space of 10^9 assignments has a
            # theoretical floor of 1e-9, but 5,000 draws cannot report anything below 1/(nperm+1), and
            # leaving the theoretical value in the table made `p_over_floor` read ~10^7 for MC rows and a
            # real between/within ratio for exact ones -- one column, two meanings.
            info["p_floor"] = max(sym / info["n_assign"], 1.0 / (nperm + 1))
            p = max(p, info["p_floor"])
    return float(F[0]), float(p), na, nbd, info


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


def attach_contacts(ch, path, required=True):
    """Add `ctx_contact` to the chain table from cf08's per-chain contact lists.

    The join is a dict lookup and not a merge ON PURPOSE. cf03's pair table addresses chains by POSITION
    (`pr.i`, `pr.j` are row offsets into this frame), so any operation that reorders or re-indexes `ch`
    silently pairs every chain's label with another chain's coordinates. A merge preserves left order in
    pandas today; a lookup cannot do anything else.
    """
    import cf08_contacts as C8
    C = pd.read_csv(path, sep="\t", dtype={"pdb": str, "chain": str}).fillna({"contact_partners": ""})
    # astype(str) on BOTH sides. 146 chains in the all-species table are called "NA", which pandas reads
    # as a missing value on both sides; the lookup then matches only because the two NaNs happen to be
    # the same singleton object. Mapping both through str() makes the match deterministic instead.
    m = dict(zip(zip(C["pdb"].astype(str), C["chain"].astype(str)), C["contact_partners"]))
    key = list(zip(ch["pdb"].astype(str), ch["chain"].astype(str)))
    have = np.array([k in m for k in key])
    ch = ch.copy()
    ch["contact_partners"] = [m.get(k, "") for k in key]
    # A chain cf08 has no row for keeps its assembly label: that is the status quo, and it is marked so a
    # run that lost half its contact table cannot pass itself off as a contact-labelled run.
    ch["ctx_contact"] = np.where(have,
                                 [C8.contact_label(p, a) for p, a in zip(ch["contact_partners"],
                                                                         ch["accession"])],
                                 ch["ctx"].values)
    ch["ctx_source"] = np.where(have, "contact", "assembly_fallback")
    cov = float(have.mean())
    x = pd.crosstab(ch["ctx"][have], ch["ctx_contact"][have])
    print(f"  contact labels: {int(have.sum())}/{len(ch)} chains covered ({100*cov:.2f} %)", flush=True)
    print(x.to_string(), flush=True)
    print(f"  assembly says bound, contacts say otherwise: "
          f"{int(((ch['ctx'] == 'hetero') & (ch['ctx_contact'] != 'hetero') & have).sum())} chains",
          flush=True)
    if cov < 0.99 and required:
        sys.exit(f"contact coverage {100*cov:.1f} % -- refusing to label a run from a partial table")
    return ch


def attach_labels(ch, path):
    """Add `ctx_ext` from a cf12 label file: pdb, chain, accession, label.

    Same dict lookup as attach_contacts and for the same reason -- `pr.i`/`pr.j` are row POSITIONS in this
    frame, so nothing here may reorder it. The key carries the accession because one author chain can
    appear in the table twice under two accessions, and cf12's sham label is drawn per accession.

    Coverage must be EXACT. A contact table is allowed to miss an entry and fall back to the assembly
    label, because a missing contact row means "this entry failed to parse". A missing label row means the
    label file was built from a different chain table, and falling back would quietly mix two labellings
    inside one test.
    """
    # Read with pandas' DEFAULT na rules and push both sides through astype(str), exactly as
    # attach_contacts does. 146 chains in the all-species table are called "NA". The chain table is read
    # by load() with default rules, so those ids are already NaN there; reading this file with
    # keep_default_na=False would keep a literal "NA" on one side of the lookup and leave "nan" on the
    # other, and all 146 would miss. What matters is that the two sides agree, not which convention wins.
    L = pd.read_csv(path, sep="\t", dtype=str)
    need = {"pdb", "chain", "accession", "label"}
    if not need <= set(L.columns):
        sys.exit(f"{path}: needs columns {sorted(need)}, has {list(L.columns)}")
    m = dict(zip(zip(L["pdb"].astype(str), L["chain"].astype(str), L["accession"].astype(str)),
                 L["label"].astype(str)))
    key = list(zip(ch["pdb"].astype(str), ch["chain"].astype(str), ch["accession"].astype(str)))
    miss = sum(1 for k in key if k not in m)
    if miss:
        sys.exit(f"{path}: {miss}/{len(key)} chains have no label row -- this label file was built from a "
                 f"different chain table; rebuild it with cf12 --tag matching this run")
    ch = ch.copy()
    ch["ctx_ext"] = [m[k] for k in key]
    print(f"  external labels from {os.path.basename(path)}: "
          f"{ch['ctx_ext'].value_counts().to_dict()}", flush=True)
    print(pd.crosstab(ch["ctx"], ch["ctx_ext"]).to_string(), flush=True)
    return ch


def analyse(ch, pr, nperm=NPERM, seed=0, ctx_col="ctx"):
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
        lab = group_label(sub[ctx_col].values)
        ent = sub["pdb"].values
        # The context p-value permutes DEPOSITIONS, not chains (see permanova). Entry counts per group are
        # carried out so a reader can see when one side rests on a single deposit.
        F, p, na, nb, pinfo = permanova(D, lab, nperm, acc_rng(acc, seed, 0), block=ent)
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
        # Under enumeration the floor is MEASURED, not computed from C(E, e): assignments that leave a
        # group with fewer than two chains carry no pseudo-F and are not part of the space, so the true
        # floor is a little higher than the combinatorial one. Prefer the measured value where it exists.
        if np.isfinite(pinfo["p_floor"]):
            p_floor = pinfo["p_floor"]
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
        Fm, pm, nem, nxr, _ = (permanova(D, ml2, nperm, acc_rng(acc, seed, 1))
                               if len(set(ml)) > 1 else (np.nan, np.nan, 0, 0, {}))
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
            p_floor=p_floor, p_mode=pinfo["mode"],
            # Depositions carrying BOTH labels at once. Zero for the assembly label by construction;
            # under the contact label this is GroEL's cis and trans rings in one file, and it is the one
            # contrast in this dataset with no lab, construct, temperature or method difference in it.
            n_mixed_entries=int(pinfo.get("n_mixed_blocks", 0)),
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
            n_repl_conformers=len(big), n_multi_conformers=len(multi),
            # Three structural properties of the protein itself, carried so the fold-switch tier can be
            # read with its known contaminants separated out instead of quoted as one number. See tier().
            med_obs_len=float(np.median(sub["n_obs"].values)),
            med_n_poly=float(np.median(sub["n_poly"].values)),
            frac_nucleic=float(np.mean(sub["nucleic"].values > 0))))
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
    # REPLICATION, in the sense the context claim needs: the two labels must not be perfectly confounded
    # with two experiments. Two depositions on each side is one way to get there. A deposition carrying
    # BOTH labels is another, and a stronger one -- one specimen, one refinement, one lab, so the
    # difference between its groups cannot be a difference between experiments. It is only available
    # under the contact label (`n_mixed_entries` is identically zero for the assembly label), and two
    # such depositions are required for the same reason two are required on each side: one of anything
    # is a single structure's word.
    mixed_ok = (S.get("n_mixed_entries", pd.Series(0, index=S.index)).fillna(0) >= 2)
    rep_ok = (((S["n_entries_alone"] >= 2) & (S["n_entries_bound"] >= 2)) | mixed_ok).fillna(False)
    # Both groups must span at least two depositions. Without it a "context effect" can rest on one
    # deposit per side, where the comparison is between two experiments rather than between two states.
    B = ((S["q"] <= 0.05) & (S["between_mean"] >= HIT_RMSD) & (S["n_alone"] >= 2) &
         (S["n_bound"] >= 2) & (S["n_repl_conformers"] >= 2) & rep_ok).fillna(False)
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
    testable = ((S["p_floor"] <= cut) & S["p"].notna() & rep_ok).fillna(False)
    S["bh_cutoff"] = cut
    S["context_testable"] = testable
    both = (S["n_alone"] >= 1) & (S["n_bound"] >= 1)
    S["why_untested"] = np.where(
        testable, "tested",
        np.where(~both, "one_group_only",
                 np.where((S["n_alone"] < 2) | (S["n_bound"] < 2), "too_few_chains",
                          "too_few_depositions")))
    # a protein that reaches the bar ONLY through the within-deposition contrast, marked as such
    S["within_deposition"] = (mixed_ok & ~((S["n_entries_alone"] >= 2)
                                           & (S["n_entries_bound"] >= 2))).fillna(False)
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
    # The assert above cannot fail -- `& ~B` makes the two disjoint by construction -- so it documents the
    # invariant without testing it. THIS one tests it: a tier B hit whose own floor is above the cutoff
    # means p < p_floor, i.e. the permutation space and the p-value disagree. That is exactly what a
    # mis-specified permutation unit produces (a p of 0 from a space of three), and it would otherwise
    # surface as a silent, automatic hit.
    assert not (B & ~testable).any(), (
        "a tier B hit could not have reached the cutoff at its own floor: "
        + ", ".join(S.loc[B & ~testable, "accession"].head(5)))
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
    # --- what tier C is actually made of. TM <= 0.70 is a statement about a superposition, and three
    # classes of protein clear that bar for reasons that are not fold switching:
    #
    #   no rigid core   - the superposition found nothing to superpose (min_core_frac < CORE_MIN_REAL).
    #                     A disordered or multi-domain chain gives a low TM because the comparison failed,
    #                     not because the fold changed. 95 of 795 rows, against 25 of 1,978 in tier A.
    #   short           - TM is length-normalised and is unforgiving below ~80 residues, where a few
    #                     angstroms of terminal movement is most of the molecule.
    #   large nucleic   - a protein modelled into density as one of >= 20 chains around RNA or DNA, i.e.
    #     assembly        ribosomal and spliceosomal proteins. Their peripheral extensions are built
    #                     differently in every reconstruction. 199 of 795 rows, against 9 of 1,978 in
    #                     tier A -- a 55-fold enrichment, which is why this is a class and not a caveat.
    #
    # The rows are KEPT, not dropped: some of them are real, and the flags are the evidence either way.
    # The order is a priority order, so each row names its strongest reason to be doubted.
    low_core = (S["min_core_frac"] < CORE_MIN_REAL).fillna(False)
    short = (S.get("med_obs_len", pd.Series(np.nan, index=S.index)) < SHORT_AA).fillna(False)
    ribo = ((S.get("med_n_poly", pd.Series(np.nan, index=S.index)) >= BIG_ASSEMBLY)
            & (S.get("frac_nucleic", pd.Series(0.0, index=S.index)) > 0.5)).fillna(False)
    S["foldswitch_class"] = np.where(~C, "",
                                     np.where(low_core, "no_rigid_core",
                                              np.where(ribo, "large_nucleic_assembly",
                                                       np.where(short, "short_chain", "clean"))))
    S["tierC_clean"] = C & ~low_core & ~short & ~ribo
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
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds the permutation null only (the chain draw is cf03's --seed). Proteins whose "
                         "assignment space is enumerated are unaffected by it, which is the point.")
    ap.add_argument("--xray-only", action="store_true",
                    help="drop every non-X-ray chain: the control for the cryo-EM/bound confound")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--contacts", default="", help="cf08 contact table; enables --ctx-col ctx_contact")
    ap.add_argument("--labels", default="", help="cf12 label table; enables --ctx-col ctx_ext")
    ap.add_argument("--ctx-col", default="ctx", choices=["ctx", "ctx_contact", "ctx_ext"],
                    help="which label defines alone/bound: the ASSEMBLY's (default), the chain's own "
                         "contacts (cf08), or an external per-chain label (cf12: ligand, sham)")
    a = ap.parse_args()
    if a.ctx_col == "ctx_contact" and not a.contacts:
        sys.exit("--ctx-col ctx_contact needs --contacts <cf08 table>")
    if a.ctx_col == "ctx_ext" and not a.labels:
        sys.exit("--ctx-col ctx_ext needs --labels <cf12 table>")
    # Same trap as --contacts below: a label file attached but not used would write the main catalogue's
    # filenames from a variant run.
    # Every external-label run needs its own name said out loud. There is no sensible automatic suffix
    # here: the label file is chosen per run, so a default would collide the moment a second one is used.
    if a.labels and not a.suffix:
        sys.exit("--labels needs an explicit --suffix (e.g. _ligand, _sham); without one this run would "
                 "overwrite the main catalogue")
    # The natural CONTROL for the contact experiment -- same inputs, contacts attached, assembly labels
    # used -- gets no automatic suffix, and would therefore overwrite the committed catalogue and the
    # filtered pair table with whatever --seed/--nperm the variant ran at. Ask for the suffix instead.
    if a.contacts and a.ctx_col == "ctx" and not a.suffix:
        sys.exit("--contacts with --ctx-col ctx needs an explicit --suffix; without one this run would "
                 "overwrite the main catalogue")
    ch, pr, prov = load(a.tag)
    if a.contacts:
        ch = attach_contacts(ch, a.contacts, required=(a.ctx_col == "ctx_contact"))
    if a.labels:
        ch = attach_labels(ch, a.labels)
    pr, tally = apply_filters(ch, pr)
    print(f"pairs {len(pr)}; dropped {int((~pr['ok']).sum())} "
          f"({tally}); NMR-involving {int(pr['nmr'].sum())}", flush=True)
    if a.xray_only:
        xr = method_label(ch["expt"].values) == "xray"
        pr = pr[xr[pr["i"].values] & xr[pr["j"].values]]
        print(f"  X-RAY ONLY control: {int(xr.sum())}/{len(ch)} chains, {len(pr)} pairs kept", flush=True)
    S = tier(analyse(ch, pr, a.nperm, seed=a.seed, ctx_col=a.ctx_col))
    S["ctx_label"] = a.ctx_col
    # Which sweep this catalogue came from, on every row. `nmax` in particular is the difference between
    # two catalogues that are otherwise column-for-column identical.
    for k in PROV:
        S[k] = prov.get(k, pd.NA)
    S["null_seed"] = a.seed
    org = organisms()
    S["taxid"] = [org.get(x, ("", ""))[0] for x in S["accession"]]
    S["organism"] = [org.get(x, ("", ""))[1] for x in S["accession"]]
    S = S.sort_values(["tierB_context", "F"], ascending=False)
    # The suffix is what keeps a variant run from overwriting the committed catalogue, so a variant that
    # forgets to pass one gets a default rather than silently replacing the main result.
    sfx = a.suffix or (("_xray" if a.xray_only else "")
                       + ("_contact" if a.ctx_col == "ctx_contact" else ""))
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
    md = S["p_mode"].value_counts().to_dict()
    nex = int((S["p_mode"] == "exact").sum())
    print(f"  permutation null: {md} -- {nex} proteins got an EXACT p (space <= {EXACT_MAX} assignments, "
          f"enumerated, seed-independent); the rest are {a.nperm} random draws, clamped at their floor")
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
