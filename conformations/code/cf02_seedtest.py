"""cf02_seedtest: does the seed schedule depend on how the pair sits inside its padded block?

It should not. A pair's TM and core_frac are properties of its two chains. In cf03 the padded width is
the union of the accession's UniProt positions seen in >= 2 chains, so it is a property of the OTHER
chains that happened to be sampled -- which means any dependence on it leaks the chain cap and the chain
draw into every number the catalogue thresholds on.

Each synthetic pair is scored three ways:
    tight      packed into the smallest power-of-two block, contiguous        <- the reference layout
    padded     the same residues, contiguous, inside a block several times larger
    scattered  the same residues, spread uniformly at random across that larger block

and under both seed conventions (cf02_geom.SEED_BY_RANK). Identical coordinates, identical correspondence;
only the layout changes. Any non-zero difference is the bug. tm_exhaustive gives the reference TM, so the
test also reports which convention lands closer to it.

  python cf02_seedtest.py --n 200
"""
import argparse, sys, os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf02_geom as G


def make_pair(rng, n, ndom, amp, noise):
    """A compact random chain, broken into ndom rigid pieces rotated against each other."""
    d = torch.from_numpy(rng.normal(size=(n, 3)).astype(np.float32))
    d = d / d.norm(dim=1, keepdim=True) * 3.8
    X = torch.cumsum(d, 0) * 0.6 + torch.from_numpy(rng.normal(size=(n, 3)).astype(np.float32)) * 2.0
    Y = X.clone()
    bnds = np.sort(rng.choice(np.arange(10, n - 10), ndom - 1, replace=False)) if ndom > 1 else []
    for s in np.split(np.arange(n), bnds)[1:]:
        th = torch.tensor(float(rng.uniform(-amp, amp)))
        ax = torch.from_numpy(rng.normal(size=3).astype(np.float32)); ax = ax / ax.norm()
        K = torch.tensor([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = torch.eye(3) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)
        c = X[s[0]]
        Y[s] = (X[s] - c) @ R.T + c
    Y += torch.from_numpy(rng.normal(size=(n, 3)).astype(np.float32)) * noise
    return X, Y


def pack(X, Y, M, cols):
    Xp = torch.zeros(1, M, 3); Yp = torch.zeros(1, M, 3); Wp = torch.zeros(1, M)
    Xp[0, cols] = X; Yp[0, cols] = Y; Wp[0, cols] = 1.0
    return Xp.to(DEV), Yp.to(DEV), Wp.to(DEV)


def score(p):
    cf, _, _ = G.rigid_core(*p)
    return float(G.tm_score(*p)[0]), float(cf[0]), float(G.rmsd(*p)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-mult", type=int, default=8)
    a = ap.parse_args()
    global DEV
    DEV = torch.device(a.device)
    rng = np.random.default_rng(0)

    res = {k: {m: [] for m in ("padded", "scattered", "ref")} for k in (True, False)}
    for t in range(a.n):
        n = int(rng.integers(60, 400))
        X, Y = make_pair(rng, n, int(rng.integers(1, 5)), rng.uniform(0.1, 1.5), rng.uniform(0.2, 1.5))
        M = int(2 ** np.ceil(np.log2(n)))
        M2 = M * int(rng.choice([2, 4, a.max_mult]))
        lay = dict(tight=pack(X, Y, M, np.arange(n)),
                   padded=pack(X, Y, M2, np.arange(n)),
                   scattered=pack(X, Y, M2, np.sort(rng.choice(M2, n, replace=False))))
        ref = float(G.tm_exhaustive(*lay["tight"])[0])
        for by_rank in (True, False):
            G.SEED_BY_RANK = by_rank
            base = score(lay["tight"])
            for m in ("padded", "scattered"):
                s = score(lay[m])
                res[by_rank][m].append([s[0] - base[0], s[1] - base[1], s[2] - base[2]])
            res[by_rank]["ref"].append(ref - base[0])
    G.SEED_BY_RANK = True

    print(f"\n=== layout dependence over {a.n} synthetic pairs ({a.device}) ===", flush=True)
    print("  'scattered - tight' is the same two chains in the same correspondence, moved around inside "
          "a wider block.\n", flush=True)
    for by_rank in (True, False):
        name = "SEED_BY_RANK=True  (residue rank)" if by_rank else "SEED_BY_RANK=False (padded column)"
        print(f"  {name}", flush=True)
        for m in ("padded", "scattered"):
            v = np.array(res[by_rank][m])
            for k, lbl in enumerate(("TM", "core_frac", "rmsd")):
                print(f"    {m:<10} {lbl:<10} mean {v[:,k].mean():+.6f}  max|d| {np.abs(v[:,k]).max():.6f}"
                      f"  |d|>0.01 in {int((np.abs(v[:,k])>0.01).sum()):>3}/{a.n}", flush=True)
        r = np.array(res[by_rank]["ref"])
        # The schedule is a maximum over a subset of the reference search, so the gap must be >= 0.
        # A convention that leaves a smaller gap is finding more of what the reference finds.
        print(f"    gap to tm_exhaustive on the TIGHT layout: mean {r.mean():+.5f}, max {r.max():+.5f}, "
              f"negative in {int((r < -1e-6).sum())}/{a.n} (must be 0)\n", flush=True)


if __name__ == "__main__":
    main()
