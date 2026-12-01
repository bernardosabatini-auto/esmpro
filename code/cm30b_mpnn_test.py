"""cm30b: does a LEARNED structural representation explain anything the sequence model misses?

Same decisive test as cm14, same harness, one new block. cm14 asked it of ~30 hand-designed structural
summary statistics and answered no. This asks it of ProteinMPNN's 128-dim encoder states (cm30), which are
learned, purely geometric, and sequence-blind.

PRE-REGISTERED, written before any number from this script existed (see reports/additional/PREREG_gibbs.md):

    Decision rule. The learned-structure block counts as adding something iff the mean gain in R2/ceiling
    over the 11 IP fold changes is >= +0.02 AND the paired cluster-bootstrap CI on that gain excludes 0.

    Calibration for that bar, from the campaign report: hand-crafted structure gave +0.0015 (0.2053 ->
    0.2068); mask pooling gave +0.0025; the complex-mate term moved 0.31 -> 0.41. So +0.02 is ~13x
    hand-crafted structure and about a fifth of the complex effect.

    What each outcome licenses.
      PASS -> a learned structural representation carries signal the embedding lacks. The Gibbs question
              ("do ensembles add more still?") becomes worth the ~100 GPU-hours, and this harness is ready.
      FAIL -> static learned structure adds nothing either. The surviving Gibbs hypothesis narrows to
              "conformational ensembles specifically, beyond any static geometry" -- a much weaker prior,
              and not worth 100 GPU-hours on weights that are not released.

    Either outcome gets written up. A pre-registered negative is the point of running it.

Writes data/campaign/cm30_mpnn.json.
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
C = f"{ROOT}/data/campaign"
THRESH = 0.02                                                                 # pre-registered, do not edit

meta = json.load(open(f"{C}/targets_meta.json")); Tz = np.load(f"{C}/targets.npz", allow_pickle=True)
names = list(Tz["names"].astype(str)); Y = Tz["Y"].astype(np.float64); n = len(Y)
F = np.load(f"{C}/folds.npz"); outer, grp = F["outer"], F["group"]
U = pd.read_csv(f"{C}/union.tsv", sep="\t")["accession"].astype(str).tolist()
pos = {a: i for i, a in enumerate(U)}
FC = ["GA20_salt75", "GA20_salt150", "GA22_ip_salt60", "GA22_ip_salt120", "GA24_ip_salt60", "GA24_ip_salt120",
      "GA33_A1_heat37", "GA33_A1_heat43", "GA33_B11_heat37", "GA33_B11_heat43", "FS76_mg"]

# out-of-fold sequence-model predictions, exactly as cm14 assembles them
P = np.full((n, len(names)), np.nan)
oof = np.load(f"{C}/runs/s2/full_oof.npy")
rows = (np.load(f"{C}/runs/s2/full_rows.npy") if os.path.exists(f"{C}/runs/s2/full_rows.npy")
        else np.nonzero(F["has_features"] & np.isfinite(Y).any(1))[0])
for j, t in enumerate(names): P[rows, names.index(t)] = oof[:, j]
o5 = np.load(f"{C}/runs/s5/ip_fold_changes_oof.npy"); r5 = np.load(f"{C}/runs/s5/ip_fold_changes_rows.npy")
for j, t in enumerate(FC): P[r5, names.index(t)] = o5[:, j]

# the new block
Z = np.load(f"{C}/mpnn_emb.npz", allow_pickle=True)
macc = Z["accession"].astype(str); M = Z["E"].astype(np.float64)
X_mpnn = np.full((n, M.shape[1]), np.nan)
for i, acc in enumerate(macc):
    if acc in pos: X_mpnn[pos[acc]] = M[i]
has_mpnn = np.isfinite(X_mpnn).all(1)

# the hand-crafted rival it has to beat
ST = pd.read_csv(f"{C}/struct.tsv", sep="\t", index_col=0).reindex(U)
SF = [c for c in ST.columns if c not in ("n_res_model", "seq_match", "seq_len_fasta")]
X_struct = ST[SF].values.astype(np.float64); has_struct = np.isfinite(X_struct).all(1)
print(f"{has_mpnn.sum()} of {n} proteins have ProteinMPNN states; "
      f"{(has_mpnn & has_struct).sum()} also have cm13 features", flush=True)


def cv_ridge(X, y, k):
    """cross-fitted ridge prediction of y from X; alpha chosen inside the training folds only (cm14)"""
    z = np.full(n, np.nan); mu = X[k].mean(0); sd = X[k].std(0) + 1e-9
    Xs = (X - mu) / sd
    for f in np.unique(outer):
        te, tr = k & (outer == f), k & (outer != f)
        if te.sum() < 5 or tr.sum() < 50: continue
        A, b = Xs[tr], y[tr] - y[tr].mean()
        best, ba = None, None
        for al in 10.0 ** np.arange(-1, 5):
            err = 0.0
            for g in np.unique(outer[tr])[:3]:
                i2, o2 = outer[tr] == g, outer[tr] != g
                if i2.sum() < 5: continue
                w = np.linalg.solve(A[o2].T @ A[o2] + al * np.eye(A.shape[1]), A[o2].T @ b[o2])
                err += ((A[i2] @ w - b[i2]) ** 2).mean()
            if best is None or err < best: best, ba = err, al
        w = np.linalg.solve(A.T @ A + ba * np.eye(A.shape[1]), A.T @ b)
        z[te] = Xs[te] @ w + y[tr].mean()
    return z


def r2c(y, p, k, t):
    return float(1 - ((y - p) ** 2)[k].sum() / ((y[k] - y[k].mean()) ** 2).sum()) / meta[t]["ceiling"]


def boot(y, pa, pb, k, seed0=0):
    """paired cluster bootstrap on the difference in R2 between two predictions (cm14)"""
    ug, gi = np.unique(grp[k], return_inverse=True); yy = y[k]; a, b = pa[k], pb[k]; d = []
    for s in range(400):
        w = np.random.default_rng(seed0 + s).multinomial(len(ug), np.ones(len(ug)) / len(ug))[gi].astype(float)
        mu = (w * yy).sum() / w.sum(); den = (w * (yy - mu) ** 2).sum()
        d.append(((w * (yy - a) ** 2).sum() - (w * (yy - b) ** 2).sum()) / den)
    return np.array(d)


J = {}
for t in names:
    j = names.index(t); y, p = Y[:, j], P[:, j]
    k = np.isfinite(y) & np.isfinite(p) & has_mpnn
    if k.sum() < 300: continue
    res = y - p
    gm = cv_ridge(X_mpnn, res, k)
    ks = k & has_struct
    gs = cv_ridge(X_struct, res, ks) if ks.sum() >= 300 else np.full(n, np.nan)
    base = r2c(y, p, k, t)
    d = boot(y, p, p + gm, k)
    rho = np.array([spearmanr(X_mpnn[k, i], res[k]).correlation for i in range(X_mpnn.shape[1])])
    J[t] = dict(kind=meta[t]["kind"], n=int(k.sum()), ceiling=meta[t]["ceiling"], base=base,
                plus_mpnn=r2c(y, p + gm, k, t),
                plus_struct=(r2c(y, p + gs, ks, t) - r2c(y, p, ks, t) + base) if np.isfinite(gs).any() else None,
                gain_mpnn=r2c(y, p + gm, k, t) - base,
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                max_abs_rho=float(np.nanmax(np.abs(rho))))
    e = J[t]
    ps = f"{e['plus_struct']:6.3f}" if e["plus_struct"] is not None else "   -  "
    print(f"{t:22} {e['kind']:11} n {e['n']:5} base {base:6.3f} | +mpnn {e['plus_mpnn']:6.3f} "
          f"(gain {e['gain_mpnn']:+.4f} [{e['ci'][0]:+.4f},{e['ci'][1]:+.4f}]) | +cm13struct {ps} "
          f"| max|rho| {e['max_abs_rho']:.3f}", flush=True)

fc = [t for t in FC if t in J]
gains = np.array([J[t]["gain_mpnn"] for t in fc])
mean_gain = float(gains.mean())
# bootstrap the MEAN gain across the 11 fold changes, sharing the bootstrap seed so draws are paired
D = []
for t in fc:
    j = names.index(t); y, p = Y[:, j], P[:, j]
    k = np.isfinite(y) & np.isfinite(p) & has_mpnn
    D.append(boot(y, p, p + cv_ridge(X_mpnn, y - p, k), k, seed0=0))
Dm = np.mean(np.vstack(D), 0)
ci = [float(np.percentile(Dm, 2.5)), float(np.percentile(Dm, 97.5))]
excl = ci[0] > 0 or ci[1] < 0
verdict = "PASS" if (mean_gain >= THRESH and ci[0] > 0) else "FAIL"

print(f"\n{'='*100}")
print(f"mean over the {len(fc)} IP fold changes: base {np.mean([J[t]['base'] for t in fc]):.4f} "
      f"-> +mpnn {np.mean([J[t]['plus_mpnn'] for t in fc]):.4f}")
print(f"mean gain {mean_gain:+.4f}  cluster-bootstrap CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  "
      f"(excludes 0: {excl})")
print(f"largest |Spearman| of any of the {X_mpnn.shape[1]} MPNN dims with any residual: "
      f"{max(J[t]['max_abs_rho'] for t in J):.3f}   (cm13 hand-crafted: 0.092)")
print(f"\nPRE-REGISTERED THRESHOLD  gain >= {THRESH:+.3f} AND CI excludes 0   -->   {verdict}")
print(f"{'='*100}")

json.dump(dict(threshold=THRESH, mean_gain=mean_gain, ci=ci, verdict=verdict,
               n_fold_changes=len(fc), per_target=J),
          open(f"{C}/cm30_mpnn.json", "w"), indent=1)
print(f"wrote {C}/cm30_mpnn.json", flush=True)
