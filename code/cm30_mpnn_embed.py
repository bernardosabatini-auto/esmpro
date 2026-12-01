"""cm30: a LEARNED structural representation, to test the one caveat cm13/cm14 left open.

cm14 concluded AlphaFold structure adds nothing over the ESMC-6B embedding: the largest residual correlation
of any structural feature with any target is 0.092, and the whole block moves R2/ceiling on the 11 fold
changes from 0.2053 to 0.2068. The campaign report states the limit of that claim precisely:

    "nothing these **summary statistics** extract from a predicted single-chain, unbound, unmodified
     structure is missing from the embedding."

cm13 computed ~30 hand-designed numbers. That is not the same question as whether a *learned* structural
representation adds anything. ProteinMPNN's encoder is exactly that: three message-passing layers over the
backbone k-nearest-neighbour graph, trained on PDB for inverse folding, giving a 128-dim per-residue state
optimised to carry whatever about local geometry predicts sequence identity.

Why now: Gibbs (Verma et al. 2026, OpenProtein.AI) claims conformational-ensemble representations beat PLM
embeddings on stability (Spearman 0.83 vs ESM2 0.79) and on GO terms. Gibbs weights are not released ("in
preparation, released on publication"). Before committing ~100 GPU-hours if they ever are, this asks the
cheaper half of the same question: does ANY learned structural representation add over ESMC-6B here? A null
narrows the surviving hypothesis to "conformational ensembles specifically, beyond static geometry", which
is a far weaker prior than "structure helps".

Two properties make this a clean probe:
  * **The encoder never sees the sequence.** ProteinMPNN.forward initialises h_V to zeros and feeds only
    edge features W_e(E); residue identity enters later, at the decoder, via W_s. So this block cannot
    launder sequence information the ESMC embedding already has -- the usual confound in cm13/cm14.
  * **augment_eps is forced to 0.** The shipped weights were trained with 0.2 A coordinate noise; leaving it
    on would make the representation stochastic and the whole comparison irreproducible.

Writes data/campaign/mpnn_emb.npz: accession, E (n x 256 = 128 mean-pooled + 128 sd-pooled encoder states).
Run: slurm/cm30.sbatch (kempner_rtx, 1 GPU -- small model, the tar stream is the bottleneck).
"""
import os, sys, gzip, tarfile, time, argparse
import numpy as np, pandas as pd, torch

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
C = f"{ROOT}/data/campaign"
TAR = f"{ROOT}/data/external/afdb_human/UP000005640_9606_HUMAN_v6.tar"
MPNN = f"{ROOT}/tools/ProteinMPNN"
sys.path.insert(0, MPNN)
from protein_mpnn_utils import ProteinMPNN                                   # noqa: E402

BB = ("N", "CA", "C", "O")
AA3 = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=f"{MPNN}/vanilla_model_weights/v_48_020.pt")
ap.add_argument("--budget", type=int, default=120000, help="padded residues per batch")
ap.add_argument("--out", default=f"{C}/mpnn_emb.npz")
ap.add_argument("--limit", type=int, default=0, help="stop after N proteins (smoke test)")
a = ap.parse_args()


def parse_backbone(txt):
    """ATOM records of an AlphaFold model -> (L,4,3) N/CA/C/O and the residue order. None if incomplete."""
    xyz, order = {}, []
    for l in txt.splitlines():
        if not l.startswith("ATOM"):
            continue
        an, rn, ri = l[12:16].strip(), l[17:20].strip(), int(l[22:26])
        if an not in BB or rn not in AA3:
            continue
        if ri not in xyz:
            xyz[ri] = {}; order.append(ri)
        xyz[ri][an] = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
    keep = [r for r in order if len(xyz[r]) == 4]
    if len(keep) < 20:
        return None
    X = np.array([[xyz[r][b] for b in BB] for r in keep], dtype=np.float32)
    return X, np.array(keep, dtype=np.int64)


def main():
    want = set(pd.read_csv(f"{C}/union.tsv", sep="\t")["accession"].astype(str))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    # augment_eps=0: the shipped weights trained with 0.2 A noise; inference must be deterministic.
    model = ProteinMPNN(num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
                        num_encoder_layers=3, num_decoder_layers=3,
                        k_neighbors=ck["num_edges"], augment_eps=0.0)
    model.load_state_dict(ck["model_state_dict"]); model.to(dev).eval()
    print(f"ProteinMPNN {os.path.basename(a.weights)} on {dev}: k={ck['num_edges']}, "
          f"train noise {ck['noise_level']} A -> inference 0.0 A, "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M params", flush=True)
    print(f"{len(want)} campaign accessions wanted; streaming {TAR}", flush=True)

    @torch.no_grad()
    def encode(batch):
        """batch: list of (acc, X[L,4,3], ridx[L]) -> {acc: 256-vector}. Replicates ProteinMPNN.forward's
        encoder stack exactly; h_V starts at zeros so nothing but geometry enters."""
        L = max(len(x) for _, x, _ in batch); B = len(batch)
        Xb = np.zeros((B, L, 4, 3), np.float32); mb = np.zeros((B, L), np.float32)
        rb = np.zeros((B, L), np.int64)
        for i, (_, X, ri) in enumerate(batch):
            Xb[i, :len(X)] = X; mb[i, :len(X)] = 1.0; rb[i, :len(X)] = ri
        Xt = torch.from_numpy(Xb).to(dev); mt = torch.from_numpy(mb).to(dev)
        rt = torch.from_numpy(rb).to(dev); ch = torch.ones_like(rt)
        E, E_idx = model.features(Xt, mt, rt, ch)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=dev)
        h_E = model.W_e(E)
        from protein_mpnn_utils import gather_nodes
        ma = gather_nodes(mt.unsqueeze(-1), E_idx).squeeze(-1)
        ma = mt.unsqueeze(-1) * ma
        for layer in model.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mt, ma)
        out = {}
        w = mt.unsqueeze(-1)
        s = w.sum(1)                                                          # residues per protein
        mu = (h_V * w).sum(1) / s
        var = ((h_V - mu.unsqueeze(1)) ** 2 * w).sum(1) / s
        V = torch.cat([mu, var.clamp_min(0).sqrt()], -1).float().cpu().numpy()
        for i, (acc, _, _) in enumerate(batch):
            out[acc] = V[i]
        return out

    got, pend, seen, bad, t0 = {}, [], 0, 0, time.time()

    def flush():
        nonlocal pend
        if pend:
            got.update(encode(pend)); pend = []

    tf = tarfile.open(TAR, "r|")
    for m in tf:
        if not m.name.endswith("-model_v6.pdb.gz") or "-F1-" not in m.name:
            continue
        acc = m.name.split("-")[1]
        if acc not in want or acc in got:
            continue
        seen += 1
        try:
            r = parse_backbone(gzip.decompress(tf.extractfile(m).read()).decode())
            if r is None:
                bad += 1
            else:
                X, ri = r
                pend.append((acc, X, ri))
                Lm = max(len(x) for _, x, _ in pend)
                if Lm * len(pend) >= a.budget:
                    flush()
        except Exception as e:
            bad += 1
            if bad < 5:
                print(f"  {acc}: {type(e).__name__} {e}", flush=True)
        if seen % 2000 == 0:
            print(f"  {seen} parsed, {len(got) + len(pend)} encoded, {time.time()-t0:.0f} s", flush=True)
        if a.limit and len(got) + len(pend) >= a.limit:
            break
    flush()

    acc = np.array(sorted(got)); E = np.stack([got[k] for k in acc]).astype(np.float32)
    np.savez_compressed(a.out, accession=acc, E=E)
    print(f"\n{len(acc)} of {len(want)} campaign proteins embedded ({len(acc)/len(want):.1%}), "
          f"{bad} unparseable, {time.time()-t0:.0f} s", flush=True)
    print(f"E {E.shape}, finite {np.isfinite(E).all()}, "
          f"mean |mu| {np.abs(E[:, :128]).mean():.3f}, mean sd {E[:, 128:].mean():.3f}", flush=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
