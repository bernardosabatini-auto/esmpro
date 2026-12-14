"""cf02: the GPU half. Batched superposition of every pair of conformers of the same protein.

SIFTS fixes the residue correspondence (cf01), so there is no alignment problem left -- only geometry. That
turns the whole sweep into one kernel applied millions of times:

    masked Kabsch:  centre, covariance, 3x3 SVD, rotate.

Everything here is that kernel in a loop. RMSD is one call. The rigid-core split is ~12 calls with a
shrinking weight mask. TM-score, because the correspondence is given, is not an alignment search at all --
it is the same iterative reweighting from a few dozen seed windows, so ~500 calls per pair. At a few million
pairs that is ~10^9 batched 3x3 SVDs, which is why this belongs on a card and not on a core.

Three quantities per pair, and they answer three different questions:
    rmsd        how far apart are these two conformers
    core_frac   is the difference a RIGID-BODY rearrangement of a conserved core (a hinge), or is the
                core itself different? Iteratively drop residues that do not superpose; what survives is
                the part that moved as one piece.
    tm          is it still the same fold at all (< ~0.7 with good coverage is fold-switch territory)

and one guard that is not geometry at all: n_mismatch, the number of shared UniProt positions where the two
chains disagree about the residue type. SIFTS maps engineered mutants and chimeras onto the wild-type
accession without comment, so a point mutant is otherwise indistinguishable from a conformational change.

NOTE ON THE TM-SCORE APPROXIMATION. The reference algorithm searches every seed window of every length.
This takes a fixed schedule of SEED_FRACS x SEED_STARTS windows and keeps the best score over all seeds and
all iterations. Because the score is a maximum over a SUBSET of the reference search's candidates, it can
only ever UNDERSTATE the true TM-score -- the error has a known sign, which is the direction that matters
for a filter that selects low TM. cf02 --selftest checks the gap against an exhaustive search on a sample.
"""
import os, time, math
import numpy as np
import torch

SEED_FRACS = (1.0, 0.5, 0.25, 0.125)   # seed window lengths, as a fraction of the shared-residue count
SEED_STARTS = 8                        # evenly spaced starts per length
TM_ITERS = 12                          # reweighting iterations per seed
CORE_ITERS = 12                        # iterations of trimmed superposition for the rigid core
CORE_CUT = 2.0                         # A; a residue further than this after superposition is not core
MIN_FIT = 4                            # never superpose on fewer than this many residues

SEED_BY_RANK = True
# A seed window is meant to be "Ls consecutive SHARED RESIDUES starting at residue beg". It used to be
# built by comparing a COLUMN index against beg and beg+Ls, while beg and Ls were counted in residues
# (Ls = L*f, L = W.sum(1)). Those two agree only when every column of the padded block carries a shared
# residue. They do not agree in cf03, where a pair's columns are the union of its accession's UniProt
# positions seen in >= 2 chains, and a pair that covers part of that union sits sparsely inside it.
#
# The visible consequence: at f = 1.0 the "whole chain" seed covered columns [0, L) rather than every
# residue, so for a pair spread over 2L columns the largest seed saw about half the molecule. The score
# is a maximum over seeds, so this could only ever LOSE score -- in the same direction as the documented
# approximation, but by an amount that depends on how many OTHER chains of that accession were sampled.
# TM and core_frac therefore moved when the chain cap moved, for pairs whose own two chains were identical.
#
# seed_mask() below indexes by rank among the shared residues, which is what the schedule always meant.
# The flag is here so the old behaviour can be measured against the new one rather than assumed.


def seed_mask(W, beg, Ls, idx):
    """(P,M) mask of Ls shared residues starting at shared-residue rank `beg`, per pair."""
    if SEED_BY_RANK:
        o = (W > 0).to(W.dtype)
        pos = o.cumsum(1) - o            # rank among this pair's shared residues; junk where W == 0
    else:
        pos = idx.to(W.dtype)            # the historical behaviour: rank among padded COLUMNS
    return ((pos >= beg.unsqueeze(-1)) & (pos < (beg + Ls).unsqueeze(-1))).to(W.dtype) * W


def _kabsch(X, Y, W, eps=1e-6):
    """Optimal rotation of X onto Y under weights W. X,Y (P,M,3); W (P,M) non-negative. -> per-residue
    deviation (P,M) and the weight total (P,).

    The deviation is returned for EVERY residue, including those with zero weight -- that is the point:
    fit on a subset, measure on all of it.
    """
    w = W.unsqueeze(-1)
    n = W.sum(1).clamp_min(eps)
    muX = (w * X).sum(1) / n.unsqueeze(-1)
    muY = (w * Y).sum(1) / n.unsqueeze(-1)
    Xc = X - muX.unsqueeze(1)
    Yc = Y - muY.unsqueeze(1)
    H = torch.einsum("pmi,pmj->pij", Xc * w, Yc)
    U, S, Vh = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(torch.einsum("pij,pjk->pik", Vh.transpose(1, 2), U.transpose(1, 2))))
    D = torch.eye(3, device=X.device, dtype=X.dtype).expand(X.shape[0], 3, 3).clone()
    D[:, 2, 2] = d
    R = torch.einsum("pij,pjk,pkl->pil", Vh.transpose(1, 2), D, U.transpose(1, 2))
    Xr = torch.einsum("pij,pmj->pmi", R, Xc)
    dev = torch.linalg.vector_norm(Xr - Yc, dim=-1)
    return dev, n


def rmsd(X, Y, W):
    dev, n = _kabsch(X, Y, W)
    return torch.sqrt((W * dev ** 2).sum(1) / n.clamp_min(1e-6))


def rigid_core(X, Y, W, cut=CORE_CUT, iters=CORE_ITERS, fracs=SEED_FRACS, starts=SEED_STARTS):
    """Largest subset of residues that superposes within `cut`. -> (core_frac, core_rmsd, dev).

    A hinge between two rigid domains gives a large global RMSD but a large, tight core: one domain
    superposes to near zero while the other swings away. A genuinely different structure has no such core.
    Distinguishing those two is the whole reason this is not just an RMSD ranking.

    THIS MUST BE SEEDED, and that is not a refinement. Iterating trimmed superposition from the GLOBAL fit
    finds nothing for exactly the case the measure exists for: with half the structure displaced, the
    all-residue superposition is a compromise that fits neither domain, no residue lands within the cutoff,
    and the search dies on the first step. A synthetic two-domain hinge scored 0.000 that way. Seeding from
    local windows -- the same schedule TM-score uses -- lets a seed fall inside one domain and converge to
    it, and the same synthetic then scores ~0.5.

    The core is counted as the residues that ACTUALLY superpose under the best fit found, not as the weight
    of the fit set. Those differ when the iteration collapses: the fit set reverts to everything, and
    reporting its weight scored the worst pairs in the dataset at core_frac = 1.0.
    """
    P, M = W.shape
    L = W.sum(1)
    n_all = L.clamp_min(1.0)
    best_n = torch.zeros(P, device=X.device, dtype=X.dtype)
    best_rms = torch.full((P,), float("inf"), device=X.device, dtype=X.dtype)
    best_dev = torch.zeros_like(W)
    idx = torch.arange(M, device=X.device).unsqueeze(0)

    for f in fracs:
        Ls = (L * f).long().clamp_min(MIN_FIT)
        for s in range(starts):
            beg = (((L - Ls).clamp_min(0) * s / max(starts - 1, 1)).long() if starts > 1
                   else torch.zeros_like(Ls))
            seed = seed_mask(W, beg, Ls, idx).to(X.dtype)
            cur = torch.where(seed.sum(1, keepdim=True) >= MIN_FIT, seed, W)
            for _ in range(iters):
                dev, _ = _kabsch(X, Y, cur)
                nxt = ((dev < cut) & (W > 0)).to(X.dtype)
                nxt = torch.where(nxt.sum(1, keepdim=True) >= MIN_FIT, nxt, cur)
                if torch.equal(nxt, cur):
                    break
                cur = nxt
            dev, _ = _kabsch(X, Y, cur)
            inside = ((dev < cut) & (W > 0)).to(X.dtype)
            nc = inside.sum(1)
            better = nc > best_n
            best_n = torch.where(better, nc, best_n)
            rms = torch.sqrt((inside * dev ** 2).sum(1) / nc.clamp_min(1e-6))
            best_rms = torch.where(better, rms, best_rms)
            best_dev = torch.where(better.unsqueeze(-1), dev, best_dev)
    best_rms = torch.where(torch.isfinite(best_rms), best_rms, torch.zeros_like(best_rms))
    return best_n / n_all, best_rms, best_dev


def tm_score(X, Y, W, d0=None, fracs=SEED_FRACS, starts=SEED_STARTS, iters=TM_ITERS):
    """TM-score at FIXED correspondence, normalised by the number of shared residues.

    Returns the best score over the seed schedule. See the module docstring: this is a maximum over a subset
    of the reference search, so it is a lower bound on the true TM-score, never an overestimate.
    """
    P, M = W.shape
    L = W.sum(1)                                           # shared residues per pair
    if d0 is None:
        d0 = (1.24 * (L - 15).clamp_min(1e-3) ** (1.0 / 3.0) - 1.8).clamp_min(0.5)
    d02 = (d0 ** 2).unsqueeze(-1)
    dcut = (d0 + 1.0).unsqueeze(-1)
    best = torch.zeros(P, device=X.device, dtype=X.dtype)

    idx = torch.arange(M, device=X.device).unsqueeze(0)    # (1,M)
    for f in fracs:
        Ls = (L * f).long().clamp_min(MIN_FIT)
        for s in range(starts):
            if starts > 1:
                beg = ((L - Ls).clamp_min(0) * s / (starts - 1)).long()
            else:
                beg = torch.zeros_like(Ls)
            seed = seed_mask(W, beg, Ls, idx).to(X.dtype)
            cur = torch.where(seed.sum(1, keepdim=True) >= MIN_FIT, seed, W)
            for _ in range(iters):
                dev, _ = _kabsch(X, Y, cur)
                sc = ((W / (1.0 + dev ** 2 / d02)).sum(1)) / L.clamp_min(1.0)
                best = torch.maximum(best, sc)
                nxt = ((dev < dcut) & (W > 0)).to(X.dtype)
                nxt = torch.where(nxt.sum(1, keepdim=True) >= MIN_FIT, nxt, cur)
                if torch.equal(nxt, cur):
                    break
                cur = nxt
    return best


def tm_exhaustive(X, Y, W, iters=20):
    """Reference search: EVERY seed window of every length, as the published algorithm does. Only used by
    --selftest, on a small sample, to measure what the fixed schedule gives up."""
    P, M = W.shape
    L = W.sum(1)
    d0 = (1.24 * (L - 15).clamp_min(1e-3) ** (1.0 / 3.0) - 1.8).clamp_min(0.5)
    best = torch.zeros(P, device=X.device, dtype=X.dtype)
    Lmax = int(L.max().item())
    ln = Lmax
    while ln >= MIN_FIT:
        for beg in range(0, Lmax - ln + 1):
            b = torch.full_like(L, beg).long()
            ls = torch.full_like(L, ln).long()
            idx = torch.arange(M, device=X.device).unsqueeze(0)
            seed = ((idx >= b.unsqueeze(-1)) & (idx < (b + ls).unsqueeze(-1))).to(X.dtype) * W
            cur = torch.where(seed.sum(1, keepdim=True) >= MIN_FIT, seed, W)
            for _ in range(iters):
                dev, _ = _kabsch(X, Y, cur)
                sc = ((W / (1.0 + dev ** 2 / (d0 ** 2).unsqueeze(-1))).sum(1)) / L.clamp_min(1.0)
                best = torch.maximum(best, sc)
                nxt = ((dev < (d0 + 1.0).unsqueeze(-1)) & (W > 0)).to(X.dtype)
                nxt = torch.where(nxt.sum(1, keepdim=True) >= MIN_FIT, nxt, cur)
                if torch.equal(nxt, cur):
                    break
                cur = nxt
        ln //= 2
    return best


# ----------------------------------------------------------------------------- self-test
def selftest(dev="cuda", seed=0):
    """Four checks. Each exists because the corresponding failure would be silent.

    1. invariance   a structure against a rotated+translated copy of itself must give RMSD 0 and TM 1.
                    (This project's bug 1 was exactly a loss that quietly measured pose.)
    2. known noise  isotropic noise of sigma must give RMSD ~ sigma*sqrt(3) and TM below 1.
    3. agreement    batched float32 kernel vs a float64 scipy/numpy reference, same inputs.
    4. tm schedule  the fixed seed schedule vs the exhaustive search: the gap must be >= 0 (never an
                    overestimate) and small.
    """
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    d = torch.device(dev)
    P, M = 64, 200
    X = torch.tensor(rng.normal(0, 12, (P, M, 3)), dtype=torch.float32, device=d)
    W = torch.ones(P, M, device=d)

    # 1. invariance
    q = torch.tensor(rng.normal(size=(P, 3, 3)), dtype=torch.float32, device=d)
    Rq, _ = torch.linalg.qr(q)
    det = torch.linalg.det(Rq)
    Rq[:, :, 2] *= torch.sign(det).unsqueeze(-1)
    t = torch.tensor(rng.normal(0, 30, (P, 1, 3)), dtype=torch.float32, device=d)
    Y = torch.einsum("pij,pmj->pmi", Rq, X) + t
    r0 = rmsd(X, Y, W); tm0 = tm_score(X, Y, W)
    ok1 = bool(r0.max() < 1e-2 and tm0.min() > 0.999)
    print(f"  1 invariance   rmsd max {r0.max():.2e} A, TM min {tm0.min():.6f}   {'PASS' if ok1 else 'FAIL'}")

    # 2. known noise
    sig = 1.0
    Yn = Y + torch.tensor(rng.normal(0, sig, (P, M, 3)), dtype=torch.float32, device=d)
    rn = rmsd(X, Yn, W).mean().item()
    ok2 = abs(rn - sig * math.sqrt(3)) < 0.12
    print(f"  2 known noise  sigma {sig} -> rmsd {rn:.3f} A (expect {sig*math.sqrt(3):.3f})   {'PASS' if ok2 else 'FAIL'}")

    # 3. float32 GPU vs float64 numpy
    Xn, Yn2, Wn = X.cpu().numpy().astype(np.float64), Yn.cpu().numpy().astype(np.float64), W.cpu().numpy()
    ref = []
    for p in range(P):
        a, b, w = Xn[p], Yn2[p], Wn[p]
        a = a - (w[:, None] * a).sum(0) / w.sum(); b = b - (w[:, None] * b).sum(0) / w.sum()
        H = (a * w[:, None]).T @ b
        U, S, Vt = np.linalg.svd(H)
        dd = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1, 1, dd]) @ U.T
        ref.append(np.sqrt((w * ((a @ R.T - b) ** 2).sum(1)).sum() / w.sum()))
    gap = np.abs(np.asarray(ref) - rmsd(X, Yn, W).cpu().numpy()).max()
    ok3 = gap < 1e-3
    print(f"  3 vs float64   max |gap| {gap:.2e} A   {'PASS' if ok3 else 'FAIL'}")

    # 4. seed schedule vs exhaustive, on a smaller batch (the exhaustive search is quadratic in M)
    Xs, Ys, Ws = X[:8, :80], Yn[:8, :80], W[:8, :80]
    fast = tm_score(Xs, Ys, Ws); full = tm_exhaustive(Xs, Ys, Ws)
    dgap = (full - fast)
    ok4 = bool(dgap.min() > -1e-4 and dgap.max() < 0.02)
    print(f"  4 tm schedule  full - fast in [{dgap.min():+.4f}, {dgap.max():+.4f}]   {'PASS' if ok4 else 'FAIL'}")

    # 5. rigid core: a two-domain hinge must report ~half a core; two unrelated structures must report ~none.
    #    The second half of this is the regression test for the collapse bug -- before the fix, a pair with
    #    nothing in common came back with core_frac = 1.0.
    H = X.clone()
    half = M // 2
    ang = torch.tensor(0.9, device=d)
    Rh = torch.tensor([[torch.cos(ang), -torch.sin(ang), 0.],
                       [torch.sin(ang), torch.cos(ang), 0.], [0., 0., 1.]], device=d)
    H[:, half:] = torch.einsum("ij,pmj->pmi", Rh, X[:, half:] - X[:, half:].mean(1, keepdim=True)) \
        + X[:, half:].mean(1, keepdim=True) + 25.0
    cf_h, _, _ = rigid_core(X, H, W)
    far = torch.tensor(rng.normal(0, 12, (P, M, 3)), dtype=torch.float32, device=d)
    cf_r, _, _ = rigid_core(X, far, W)
    ok5 = bool(0.35 < cf_h.mean() < 0.65 and cf_r.mean() < 0.10)
    print(f"  5 rigid core   hinge {cf_h.mean():.3f} (expect ~0.5), unrelated {cf_r.mean():.3f} "
          f"(expect ~0)   {'PASS' if ok5 else 'FAIL'}")

    # 6. LAYOUT INVARIANCE. A pair's TM and core_frac are properties of its two chains. In cf03 the padded
    #    width is the union of the accession's UniProt positions seen in >= 2 chains -- a property of the
    #    OTHER chains that happened to be sampled -- so any dependence on where a pair sits inside that
    #    block leaks the chain cap and the chain draw into every number the catalogue thresholds on.
    #
    #    This is the regression test for the seed-window bug. Checks 1-5 all passed with it present,
    #    because every one of them uses a DENSE W, where column index and residue rank are the same
    #    number. Scattering the same residues across a wider block moved core_frac by up to 0.31 and TM
    #    by up to 0.22. Padding alone was always inert; it is the scattering that bites.
    Xs2, Ys2, half_n = X[:16, :64], Yn[:16, :64], 64
    Wd = torch.ones(16, half_n, device=d)
    tm_t, (cf_t, _, _) = tm_score(Xs2, Ys2, Wd), rigid_core(Xs2, Ys2, Wd)
    M2 = half_n * 6
    cols = torch.linspace(0, M2 - 1, half_n).long()
    Xw = torch.zeros(16, M2, 3, device=d); Yw = torch.zeros(16, M2, 3, device=d)
    Ww = torch.zeros(16, M2, device=d)
    Xw[:, cols] = Xs2; Yw[:, cols] = Ys2; Ww[:, cols] = 1.0
    tm_s, (cf_s, _, _) = tm_score(Xw, Yw, Ww), rigid_core(Xw, Yw, Ww)
    dtm = float((tm_s - tm_t).abs().max()); dcf = float((cf_s - cf_t).abs().max())
    ok6 = dtm < 1e-5 and dcf < 1e-5
    print(f"  6 layout       scattered-vs-tight: max |dTM| {dtm:.2e}, max |dcore| {dcf:.2e}   "
          f"{'PASS' if ok6 else 'FAIL'}")
    return ok1 and ok2 and ok3 and ok4 and ok5 and ok6


def bench(dev="cuda", P=8192, M=256, reps=3):
    d = torch.device(dev)
    X = torch.randn(P, M, 3, device=d) * 12
    Y = torch.randn(P, M, 3, device=d) * 12
    W = torch.ones(P, M, device=d)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        rmsd(X, Y, W)
    torch.cuda.synchronize()
    t_r = (time.time() - t0) / reps
    t0 = time.time()
    for _ in range(reps):
        rigid_core(X, Y, W)
    torch.cuda.synchronize()
    t_c = (time.time() - t0) / reps
    t0 = time.time()
    for _ in range(reps):
        tm_score(X, Y, W)
    torch.cuda.synchronize()
    t_t = (time.time() - t0) / reps
    nk = len(SEED_FRACS) * SEED_STARTS * TM_ITERS
    print(f"  batch P={P} M={M}: rmsd {t_r*1e3:7.1f} ms ({P/t_r/1e6:6.2f} M pair/s) | "
          f"core {t_c*1e3:7.1f} ms | tm {t_t*1e3:7.1f} ms ({P*nk/t_t/1e6:7.1f} M kabsch/s)")
    print(f"  peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    return t_r, t_c, t_t


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    print(f"torch {torch.__version__} on {a.device}; "
          f"{torch.cuda.get_device_name(0) if a.device=='cuda' else 'cpu'}", flush=True)
    ok = True
    if a.selftest:
        print("selftest:")
        ok = selftest(a.device)
    if a.bench:
        print("bench:")
        for P, M in ((2048, 128), (8192, 256), (16384, 256), (8192, 512)):
            bench(a.device, P, M)
    print("SELFTEST_OK" if ok else "SELFTEST_FAIL")
