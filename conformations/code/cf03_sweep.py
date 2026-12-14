"""cf03: parse every assembly, then superpose every pair of conformers of the same human protein.

CPU workers parse mmCIF (cf01); the GPU does all the geometry (cf02). The parse is ~15 ms per entry, so on
16 cores the whole PDB-human set is ~80 s -- the card is the long pole, not the cores, which is the right
shape for this job.

BATCHING. A pair's padded width is the number of UniProt positions its accession spans, which ranges from
~60 to tens of thousands. Launching one kernel per accession would run the card at single-digit occupancy
for the thousands of proteins with only two structures. Instead pairs are bucketed by padded width into
powers of two and flushed when a bucket reaches a fixed residue budget, so every launch is a full batch
whatever the protein. This is the same residue-budget batching the training code uses, for the same reason.

Positions observed in only one chain of an accession are dropped before padding: they can never be shared by
a pair, so they are pure padding waste. For a protein whose structures cover disjoint fragments this can
shrink the width several-fold.

Writes work/chains_<tag>.tsv (one row per chain) and work/pairs_<tag>.npz (one row per comparison, indexing
into the chain table). Nothing is selected or filtered here beyond the hard minimums -- cf04 does that, so
that the thresholds can be changed without re-running the sweep.
"""
import os, sys, time, json, zlib, argparse, collections
import numpy as np
import pandas as pd
import torch

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"       # large intermediates, gitignored
RESULTS = f"{PROJ}/results" # small, tracked outputs
sys.path.insert(0, f"{PROJ}/code")
import cf01_chains as C1
import cf02_geom as G

CONF = WORK
MIN_SHARED = 40          # fewer shared residues than this and a superposition means nothing
NMAX = 200               # chains per accession, stratified across context labels
BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
BUDGET = 24_000_000      # pair-residues per kernel launch

# NMAX was 40, and that number -- not the test -- was the largest source of instability in the catalogue:
# re-drawing the 40 gave 62 / 60 / 51 context hits, 63 % of the union. 3,084 accessions exceeded 40 and
# held 58 % of all chain rows, so most of the deep proteins were answered from a sample. At 200 only 473
# accessions (1.1 %) are still capped, for 22.5 M pairs against 4.6 M. Uncapped is 100.7 M pairs and is NOT
# a drop-in: `meta` is a Python list of tuples, one per pair, so the sweep would need tens of GB of host
# memory for the pair table alone.
#
# BUDGET is a BATCHING knob only -- every pair's geometry is computed independently inside a launch, so
# the numbers do not depend on it. 6 M filled 2.7 GiB of a 96 GB card at 53-66 % mean SM; 24 M makes each
# launch 4x larger for ~5.8 GiB resident, which is the same work in fewer, fuller kernels.

_G = {}


def _init(sifts, accessions, resolu, cif):
    _G["segs"], _G["chain_acc"] = C1.read_sifts(sifts, set(open(accessions).read().split()))
    _G["resolu"] = C1.read_resolu(resolu)
    _G["cif"] = cif


def _work(pdb):
    try:
        return C1.parse_entry(pdb, _G["segs"], _G["chain_acc"], _G["resolu"], _G["cif"])
    except Exception as e:
        return [], dict(pdb=pdb, err=f"exc:{type(e).__name__}")


def parse_all(entries, nproc, sifts, accessions, resolu, cif):
    from multiprocessing import Pool
    rows, errs = [], collections.Counter()
    t0 = time.time()
    with Pool(nproc, initializer=_init, initargs=(sifts, accessions, resolu, cif)) as p:
        for k, (r, info) in enumerate(p.imap_unordered(_work, entries, chunksize=64)):
            rows += r
            errs[info["err"]] += 1
            if (k + 1) % 20000 == 0:
                print(f"    parsed {k+1}/{len(entries)} entries, {len(rows)} chains, "
                      f"{time.time()-t0:.0f}s", flush=True)
    print(f"  parse: {len(entries)} entries -> {len(rows)} chains in {time.time()-t0:.0f}s "
          f"on {nproc} cores; status {dict(errs)}", flush=True)
    return rows


def stratified_cap(sub, nmax, rng):
    """At most nmax chains per accession, spread across context labels.

    Capping by any quality rank (resolution, coverage) would condition the sample on something correlated
    with the answer. Spreading across monomer/homo/hetero keeps the contrast the analysis is about, and
    within a label the draw is uniform at random under a fixed seed.
    """
    if len(sub) <= nmax:
        return np.arange(len(sub))
    out, groups = [], {k: np.where(sub["ctx"].values == k)[0] for k in ("monomer", "homo", "hetero")}
    groups = {k: v for k, v in groups.items() if len(v)}
    quota = {k: nmax // len(groups) for k in groups}
    for k, v in groups.items():
        take = min(quota[k], len(v))
        out += list(rng.choice(v, take, replace=False))
    left = nmax - len(out)
    if left > 0:
        rest = np.setdiff1d(np.arange(len(sub)), np.asarray(out, int))
        out += list(rng.choice(rest, min(left, len(rest)), replace=False))
    return np.sort(np.asarray(out, int))


class Bucket:
    """Accumulates pairs of one padded width and flushes a full batch to the GPU."""

    def __init__(self, M, dev, out):
        self.M, self.dev, self.out = M, dev, out
        self.cap = max(1, BUDGET // M)
        self.reset()

    def reset(self):
        self.X = torch.zeros(self.cap, self.M, 3, device=self.dev)
        self.Y = torch.zeros(self.cap, self.M, 3, device=self.dev)
        self.W = torch.zeros(self.cap, self.M, device=self.dev)
        self.A = torch.zeros(self.cap, self.M, dtype=torch.int8, device=self.dev)
        self.B = torch.zeros(self.cap, self.M, dtype=torch.int8, device=self.dev)
        self.meta, self.n = [], 0

    def add_many(self, x, y, w, ai, aj, metas):
        """Copy a whole accession's pairs in at once.

        The first version of this added one pair at a time and called .item() on each to get its shared
        count -- three GPU syncs per pair, millions of times. Everything here stays on the card and the
        only transfer per accession is the shared-count matrix.
        """
        L = x.shape[1]
        off = 0
        while off < len(metas):
            take = min(self.cap - self.n, len(metas) - off)
            k = self.n
            self.X[k:k + take, :L] = x[off:off + take]
            self.Y[k:k + take, :L] = y[off:off + take]
            self.W[k:k + take, :L] = w[off:off + take]
            self.A[k:k + take, :L] = ai[off:off + take]
            self.B[k:k + take, :L] = aj[off:off + take]
            if L < self.M:
                self.W[k:k + take, L:] = 0
            self.meta += metas[off:off + take]
            self.n += take
            off += take
            if self.n == self.cap:
                self.flush()

    def flush(self):
        if self.n == 0:
            return
        n = self.n
        X, Y, W = self.X[:n], self.Y[:n], self.W[:n]
        r = G.rmsd(X, Y, W)
        cf, cr, dev = G.rigid_core(X, Y, W)
        tm = G.tm_score(X, Y, W)
        mx = (dev * W).max(1).values
        mism = ((self.A[:n] != self.B[:n]) & (W > 0)).sum(1)
        self.out.append(dict(meta=self.meta,
                             rmsd=r.cpu().numpy(), core_frac=cf.cpu().numpy(), core_rmsd=cr.cpu().numpy(),
                             tm=tm.cpu().numpy(), max_dev=mx.cpu().numpy(), n_mismatch=mism.cpu().numpy()))
        self.reset()


def acc_rng(acc, seed):
    """A generator that depends ONLY on this accession and the seed.

    It used to be one generator for the whole sweep, drawn from in accession order. That made which 40
    chains an accession got depend on how many accessions happened to precede it, so adding other species
    to the run silently resampled every capped human protein: 586 human accessions changed chain set and
    41 moved in or out of the isolation tier, with no code change and no warning. Chains parsed identically
    both times -- only the draw moved. A protein's answer must rest on its own structures and nothing else,
    which is also what makes "ask the question in each species" mean anything.
    """
    return np.random.default_rng([seed, zlib.crc32(acc.encode())])


def sweep(df, coords, dev, nmax=NMAX, seed=0):
    """All within-accession pairs, bucketed by padded width."""
    out = []
    buckets = {M: Bucket(M, dev, out) for M in BUCKETS}
    upos, xyz, aa, off = coords
    t0 = time.time()
    n_pairs = n_acc = n_skip_wide = 0
    for ai, (acc, sub) in enumerate(df.groupby("accession", sort=False)):
        if len(sub) < 2:
            continue
        sel = stratified_cap(sub, nmax, acc_rng(acc, seed))
        sub = sub.iloc[sel]
        gi = sub.index.values
        # union of positions, keeping only those seen in >= 2 chains (a position in one chain only can
        # never be shared by a pair, so carrying it is pure padding waste).
        per = [upos[off[g]:off[g + 1]] for g in gi]
        allp = np.concatenate(per)
        u, c = np.unique(allp, return_counts=True)
        keep = u[c >= 2]
        if len(keep) < MIN_SHARED:
            continue
        M = len(keep)
        Mb = next((b for b in BUCKETS if b >= M), None)
        if Mb is None:
            n_skip_wide += 1
            continue
        n = len(gi)
        Xd = np.zeros((n, M, 3), np.float32); Od = np.zeros((n, M), np.float32)
        Ad = np.zeros((n, M), np.int8)
        for a, g in enumerate(gi):
            p = per[a]; s, e = off[g], off[g + 1]
            m = np.searchsorted(keep, p)                      # keep is sorted; no per-residue dict lookup
            m = np.clip(m, 0, M - 1)
            ok = keep[m] == p
            Xd[a, m[ok]] = xyz[s:e][ok]; Od[a, m[ok]] = 1.0; Ad[a, m[ok]] = aa[s:e][ok]
        Xt = torch.from_numpy(Xd).to(dev); Ot = torch.from_numpy(Od).to(dev)
        At = torch.from_numpy(Ad).to(dev)
        n_acc += 1

        ii, jj = torch.triu_indices(n, n, offset=1, device=dev)
        # THE CHAIN'S OWN LENGTH, not its length inside `keep`. cf04 divides n_shared by this to get the
        # pair's coverage and drops the pair below COV_MIN. `keep` holds only positions seen in >= 2
        # chains, so Od.sum(1) counted a chain's residues MINUS the ones unique to it -- a denominator
        # that shrinks exactly when a chain is unusual, overstating coverage for the pairs least like
        # each other. It also made the filter depend on the chain cap: more chains in an accession means
        # a wider `keep`, a larger denominator, and pairs that passed at one cap failing at another.
        nobs = (off[gi + 1] - off[gi]).astype(np.int32)
        ns_mat = (Ot @ Ot.T)                                   # shared counts for every pair, one matmul
        ns = ns_mat[ii, jj]
        sel = ns >= MIN_SHARED
        if not bool(sel.any()):
            continue
        ii, jj, ns = ii[sel], jj[sel], ns[sel]
        ic, jc = ii.cpu().numpy(), jj.cpu().numpy()            # ONE transfer per accession, not per pair
        nsc = ns.cpu().numpy().astype(np.int32)
        metas = [(int(gi[x]), int(gi[y]), int(s), int(nobs[x]), int(nobs[y]))
                 for x, y, s in zip(ic, jc, nsc)]
        CH = max(1, BUDGET // max(M, 1))                       # chunk so the gather never blows up memory
        for b0 in range(0, len(metas), CH):
            b1 = min(b0 + CH, len(metas))
            a_, b_ = ii[b0:b1], jj[b0:b1]
            buckets[Mb].add_many(Xt[a_], Xt[b_], Ot[a_] * Ot[b_], At[a_], At[b_], metas[b0:b1])
        n_pairs += len(metas)
        if n_acc % 500 == 0:
            print(f"    {n_acc} accessions, {n_pairs} pairs, {time.time()-t0:.0f}s", flush=True)
    for b in buckets.values():
        b.flush()
    print(f"  sweep: {n_acc} accessions, {n_pairs} pairs in {time.time()-t0:.0f}s "
          f"({n_pairs/max(time.time()-t0,1e-9):.0f} pair/s); {n_skip_wide} accessions too wide", flush=True)
    return out


def main():
    global BUDGET           # must precede every mention of BUDGET in this scope, including the default
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default=f"{CONF}/entries_cached.txt")
    ap.add_argument("--accessions", default=f"{CONF}/human_accessions.txt")
    ap.add_argument("--sifts", default=f"{ROOT}/data/external/sifts/pdb_chain_uniprot.tsv.gz")
    ap.add_argument("--resolu", default=f"{CONF}/resolu.idx")
    ap.add_argument("--cif", default=C1.CIF)
    ap.add_argument("--tag", default="pass1")
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--nmax", type=int, default=NMAX)
    ap.add_argument("--seed", type=int, default=0,
                    help="combined with crc32(accession) for the chain draw. Change it with --tag too: "
                         "work/ artefacts are keyed by tag alone, so a second seed at one tag overwrites "
                         "the inputs the committed results were derived from.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, default=BUDGET,
                    help="pair-residues per kernel launch. Batching only: every pair is computed "
                         "independently inside a launch, so this cannot change any number the sweep "
                         "writes, only how many kernels write them.")
    a = ap.parse_args()
    BUDGET = a.budget

    dev = torch.device("cuda")
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | {a.nproc} cores", flush=True)
    print("selftest:", flush=True)
    if not G.selftest("cuda"):
        print("SELFTEST_FAIL -- refusing to run the sweep", flush=True)
        sys.exit(2)

    ent = [e.strip() for e in open(a.entries) if e.strip()]
    if a.limit:
        ent = ent[:a.limit]
    rows = parse_all(ent, a.nproc, a.sifts, a.accessions, a.resolu, a.cif)
    if not rows:
        print("no chains parsed", flush=True); sys.exit(1)

    upos = np.concatenate([r["_upos"] for r in rows])
    xyz = np.concatenate([r["_xyz"] for r in rows])
    aa = np.concatenate([r["_aa"] for r in rows])
    n = np.array([r["n_obs"] for r in rows], np.int64)
    off = np.r_[0, np.cumsum(n)]
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    # CANONICAL ROW ORDER, and it is load-bearing. parse_all uses imap_unordered, so `rows` arrives in
    # worker-completion order, which varies with scheduling and --nproc. stratified_cap draws POSITIONAL
    # indices into each accession's block, so without this sort the 40-chain draw is a function of how the
    # pool happened to finish -- 3,084 accessions exceed the cap and hold 58% of all chain rows. Seeding the
    # generator per accession (acc_rng) fixes which generator is used; it does not fix what it indexes into.
    # Sorting here is what makes a rerun reproducible. The coordinate arrays are addressed through `off`,
    # which is built from the ORIGINAL row order, so take the permutation and reindex both together.
    order = np.lexsort((df["up_beg"].values, df["chain"].values.astype(str),
                        df["pdb"].values.astype(str), df["accession"].values.astype(str)))
    df = df.iloc[order].reset_index(drop=True)
    # Reindex the coordinates by the SAME permutation. sweep() slices upos/xyz/aa with off[g]:off[g+1]
    # where g is a df row position, so leaving the coordinates in parse order would silently pair every
    # chain's metadata with a different chain's atoms -- the worst possible version of this bug.
    take = np.concatenate([np.arange(off[k], off[k + 1]) for k in order]) if len(order) else np.empty(0, int)
    upos, xyz, aa = upos[take], xyz[take], aa[take]
    off = np.r_[0, np.cumsum(n[order])]
    assert off[-1] == len(upos) == len(xyz) == len(aa), "coordinate reindex lost residues"
    print(f"  chains {len(df)} | accessions {df['accession'].nunique()} | "
          f"ctx {df['ctx'].value_counts().to_dict()}", flush=True)
    nper = df.groupby("accession").size()
    print(f"  accessions with >=2 chains: {(nper>=2).sum()}", flush=True)
    print(f"  row order canonical (accession, pdb, chain, up_beg); seed {a.seed}, nmax {a.nmax}, "
          f"budget {BUDGET:,}", flush=True)
    over = int((nper > a.nmax).sum())
    print(f"  accessions still capped at nmax={a.nmax}: {over} "
          f"({100*over/max((nper>=2).sum(),1):.1f} % of analysable)", flush=True)

    out = sweep(df, (upos, xyz, aa, off), dev, nmax=a.nmax, seed=a.seed)

    meta = [m for blk in out for m in blk["meta"]]
    if not meta:
        print("no pairs", flush=True); sys.exit(1)
    cat = lambda k: np.concatenate([blk[k] for blk in out])
    P = dict(i=np.array([m[0] for m in meta], np.int32), j=np.array([m[1] for m in meta], np.int32),
             n_shared=np.array([m[2] for m in meta], np.int32),
             n_obs_i=np.array([m[3] for m in meta], np.int32),
             n_obs_j=np.array([m[4] for m in meta], np.int32),
             rmsd=cat("rmsd"), core_frac=cat("core_frac"), core_rmsd=cat("core_rmsd"),
             tm=cat("tm"), max_dev=cat("max_dev"), n_mismatch=cat("n_mismatch"))
    # PROVENANCE IN THE ARTEFACT, not just in the log. Two catalogues built at two chain caps are
    # otherwise distinguishable only by a filename convention and a line in a log that gets rotated.
    # cf04 reads these back and carries them into every row it writes.
    P.update(nmax=np.int64(a.nmax), chain_seed=np.int64(a.seed), budget=np.int64(BUDGET))
    np.savez_compressed(f"{CONF}/pairs_{a.tag}.npz", **P)
    df.to_csv(f"{CONF}/chains_{a.tag}.tsv", sep="\t", index=False)
    print(f"  wrote {CONF}/pairs_{a.tag}.npz ({len(P['rmsd'])} pairs) and chains_{a.tag}.tsv", flush=True)
    print(f"  peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    q = np.percentile(P["rmsd"], [50, 90, 99])
    print(f"  rmsd median/p90/p99 = {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f} A | "
          f"TM median {np.median(P['tm']):.3f} | pairs with TM<0.7: {(P['tm']<0.7).sum()}", flush=True)


if __name__ == "__main__":
    main()
