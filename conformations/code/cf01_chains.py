"""cf01: one row per PDB chain of a human protein, with its conformation and its company.

Stage 0 of the conformational-benchmark build. The product is, per chain, (a) C-alpha coordinates indexed by
UNIPROT residue position and (b) a label for what else was in the biological assembly. Everything downstream
is then a masked superposition between two columns of the same accession, with no sequence alignment and no
structural alignment anywhere -- SIFTS already states which PDB residue is which UniProt residue, so the
correspondence is given, not inferred. That is what makes the pairwise sweep affordable.

Why label_seq and not the author numbering. SIFTS' RES_BEG/RES_END are SEQRES indices (label_seq_id);
PDB_BEG/PDB_END are author numbers, which carry insertion codes, negative values and gaps. Mapping through
label_seq makes uniprot_pos = SP_BEG + (label_seq - RES_BEG) exact arithmetic. Author numbering would need
insertion-code handling, and this project's history says a silent off-by-one in a residue mapping is the kind
of bug that survives for weeks because every plot still looks reasonable.

Context labels. Three, not two:
    monomer  - one polymer chain in the assembly
    homo     - more than one chain, all the same accession
    hetero   - at least one chain of a different accession (or a nucleic acid chain)
A homodimer is "in isolation" in the sense the question means, but it is NOT a monomer, and lumping the two
is the most common way to manufacture a fake partner effect: half the "alone" conformers are really dimers.

Ligands are recorded, never ignored. Apo/holo is a real axis and it is CORRELATED with the partner axis
(partners arrive with cofactors), so it has to be carried as a covariate or it masquerades as the effect.
Crystallisation junk is filtered by an explicit list; anything else counts as a ligand.

Writes one shard per call: <out>.npz  (concatenated coords + an index) and <out>.tsv (one row per chain).
"""
import os, sys, gzip, json, collections
import numpy as np

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"       # large intermediates, gitignored
RESULTS = f"{PROJ}/results" # small, tracked outputs
CIF = f"{ROOT}/data/external/pdb_assemblies/cif"

AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L",
           LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V",
           MSE="M", SEC="U", PYL="O")
AAI = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}          # 20; anything else -> 20
NUC = {"A", "C", "G", "U", "DA", "DC", "DG", "DT", "DI", "DU"}

# Buffer, cryoprotectant, ion and crystallisation additive codes. Present because someone grew a crystal,
# not because the protein binds them. Kept as an explicit list so the filter is auditable and arguable.
JUNK_HET = {
    "HOH", "DOD", "H2O", "SO4", "PO4", "GOL", "EDO", "PEG", "PG4", "PGE", "1PE", "2PE", "P6G", "MPD", "ACT",
    "ACY", "FMT", "CIT", "FLC", "TRS", "TRIS", "EPE", "MES", "BTB", "IMD", "DMS", "DTT", "BME", "MRD", "IPA",
    "ETA", "EOH", "MOH", "ACE", "NH2", "NH4", "AZI", "SCN", "NO3", "CO3", "BCT", "OXL", "TAR", "MLA", "MLI",
    "NA", "K", "LI", "RB", "CS", "MG", "CA", "ZN", "MN", "FE", "FE2", "CU", "CU1", "NI", "CO", "CD", "HG",
    "PT", "AU", "AG", "SR", "BA", "CL", "BR", "IOD", "F", "YB", "GD", "EU", "SM", "LU", "W", "MO", "V",
    "PB", "TL", "AS", "SE", "XE", "KR", "AR", "NO", "O", "OH", "UNX", "UNL", "PGO", "BU3", "SIN", "MAE",
}
MIN_RES = 20          # a chain shorter than this is a peptide tag or a fragment, not a conformer
LIG_CUT = 5.0         # A, het atom to chain atom
MAX_CHAINS = 300      # ribosome / capsid scale: skipped, and counted


def base_chain(name):
    """'A-2' (an RCSB assembly symmetry copy) -> 'A' (what SIFTS calls it).

    Matching on the raw name silently drops exactly the symmetry-generated partners that matter most: a
    homodimer that is absent from the asymmetric unit and exists only in the assembly.
    """
    return name.split("-")[0]


def read_sifts(path, keep=None):
    """-> {(pdb, chain): [(res_beg, res_end, sp_beg, accession), ...]}, and {pdb: {chain: acc}}.

    `keep` restricts to a set of accessions (the human proteome here). Chains of OTHER species are still
    returned in the second map, because a partner's identity matters even when the partner is not a target.
    """
    segs = collections.defaultdict(list)
    chain_acc = collections.defaultdict(dict)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line[0] == "#" or line.startswith("PDB\t"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            pdb, ch, acc = f[0], f[1], f[2]
            try:
                rb, re_, sb = int(f[3]), int(f[4]), int(f[7])
            except ValueError:
                continue
            chain_acc[pdb].setdefault(ch, acc)
            if keep is None or acc in keep:
                segs[(pdb, ch)].append((rb, re_, sb, acc))
    return segs, chain_acc


def read_resolu(path):
    """wwPDB derived_data/index/resolu.idx -> {pdbid_lower: resolution}. -1.00 means NMR or 'other', which
    the file states explicitly; it is kept as NaN so it can never be compared against a real resolution."""
    out = {}
    with open(path) as fh:
        for line in fh:
            f = line.split(";")
            if len(f) != 2:
                continue
            k = f[0].strip().lower()
            if len(k) != 4:
                continue
            try:
                v = float(f[1])
            except ValueError:
                continue
            out[k] = v if v > 0 else np.nan
    return out


def _cif_meta(block):
    """Experiment type and provenance, from the assembly file itself.

    RCSB assembly files carry _exptl.method, _audit_author and _citation, but NOT _refine, _cell or
    _symmetry -- so resolution comes from resolu.idx and the space group is simply unavailable. Author and
    citation stand in for crystal form as the independence check: two entries from different labs is a
    stronger claim of independent observation than two space groups from the same deposition group.
    Note also that _entry.id is masked to XXXX in assembly files, so the PDB id comes from the filename.
    """
    g = lambda t: (block.find_value(t) or "").strip().strip('"').strip("'")
    expt = g("_exptl.method")
    au = block.find_values("_audit_author.name")
    first_author = (au[0].strip().strip('"') if len(au) else "")
    pm = g("_citation.pdbx_database_id_PubMed")
    yr = g("_citation.year")
    if not expt:
        v = block.find_values("_exptl.method")
        expt = (v[0].strip().strip('"') if len(v) else "")
    return expt, first_author, (pm if pm not in ("?", ".") else ""), (yr if yr not in ("?", ".") else "")


def parse_entry(pdb, segs, chain_acc, resolu=None, cif_dir=CIF):
    """One assembly -> a list of per-chain dicts. Pure CPU; this is the only stage that touches mmCIF."""
    import gemmi
    from scipy.spatial import cKDTree
    path = f"{cif_dir}/{pdb}.cif.gz"
    if not os.path.exists(path):
        return [], dict(pdb=pdb, err="missing")
    try:
        # read the document ONCE and build the structure from it; read_structure would reparse the file.
        doc = gemmi.cif.read(path)
        block = doc.sole_block()
        st = gemmi.make_structure_from_block(block)
        st.setup_entities()
    except Exception as e:
        return [], dict(pdb=pdb, err=f"read:{type(e).__name__}")
    if len(st) == 0:
        return [], dict(pdb=pdb, err="nomodel")
    mdl = st[0]
    if len(mdl) > MAX_CHAINS:
        return [], dict(pdb=pdb, err="toobig", n=len(mdl))

    expt, author, pubmed, year = _cif_meta(block)
    res = (resolu or {}).get(pdb.lower(), np.nan)
    nmodels = len(st)

    # --- one pass over the whole assembly: polymer chains, het atoms, nucleic chains
    acc_of = chain_acc.get(pdb, {})
    poly, het_xyz, het_code, nucleic = [], [], [], 0
    for ch in mdl:
        b = base_chain(ch.name)
        n_aa = 0
        pos, lab, aa, ca = [], [], [], []
        is_nuc = False
        for r in ch:
            nm = r.name.strip()
            one = AA3.get(nm)
            if one is not None:
                n_aa += 1
                a = r.find_atom("CA", "*")
                if a is not None and r.label_seq is not None:
                    lab.append(int(r.label_seq)); aa.append(one)
                    ca.append((a.pos.x, a.pos.y, a.pos.z))
            elif nm in NUC:
                is_nuc = True
            elif nm not in JUNK_HET:
                for a in r:
                    if a.element.name != "H":
                        het_xyz.append((a.pos.x, a.pos.y, a.pos.z)); het_code.append(nm)
        if is_nuc:
            nucleic += 1
        if n_aa >= MIN_RES:
            poly.append(dict(name=ch.name, base=b, acc=acc_of.get(b), lab=np.asarray(lab, np.int32),
                             aa="".join(aa), ca=np.asarray(ca, np.float32)))

    if not poly:
        return [], dict(pdb=pdb, err="nopoly")

    # --- assembly composition, computed over DISTINCT base chains so symmetry copies do not inflate it
    seen_base, comp = set(), []
    for c in poly:
        if c["base"] in seen_base:
            continue
        seen_base.add(c["base"]); comp.append(c["acc"])
    n_poly = len(comp)
    accs = [a for a in comp if a]

    het_xyz = np.asarray(het_xyz, np.float32).reshape(-1, 3)
    htree = cKDTree(het_xyz) if len(het_xyz) else None

    out, done = [], set()
    for c in poly:
        key = (c["base"], c["acc"])
        if key in done:                       # symmetry copies are identical by construction
            continue
        skey = (pdb, c["base"])
        if skey not in segs:
            continue
        done.add(key)

        # SIFTS segments -> UniProt position for every observed CA
        lab = c["lab"]
        for (rb, re_, sb, acc) in segs[skey]:
            sel = (lab >= rb) & (lab <= re_)
            if sel.sum() < MIN_RES:
                continue
            upos = sb + (lab[sel] - rb)
            xyz = c["ca"][sel]
            seq = np.frombuffer(c["aa"].encode(), dtype="S1")[sel]
            aai = np.array([AAI.get(s.decode(), 20) for s in seq], np.int8)

            others = [a for a in accs if a != acc]
            if n_poly == 1 and nucleic == 0:
                ctx = "monomer"
            elif not others and nucleic == 0:
                ctx = "homo"
            else:
                ctx = "hetero"

            if htree is not None:
                near = htree.query_ball_point(xyz, LIG_CUT)
                codes = sorted({het_code[j] for lst in near for j in lst})
            else:
                codes = []

            out.append(dict(pdb=pdb, chain=c["base"], accession=acc, ctx=ctx, n_poly=n_poly,
                            n_partners=len(set(others)), nucleic=nucleic,
                            partners=";".join(sorted(set(others))), resolution=res, nmodels=nmodels,
                            expt=expt, author=author, pubmed=pubmed, year=year, n_obs=int(sel.sum()),
                            up_beg=int(upos[0]), up_end=int(upos[-1]),
                            ligands=";".join(codes), n_lig=len(codes),
                            _upos=upos.astype(np.int32), _xyz=xyz.astype(np.float32), _aa=aai))
    return out, dict(pdb=pdb, err="", n_chains=len(out))


def write_shard(rows, out):
    """Concatenated ragged arrays + an index; one .npz and one .tsv."""
    import pandas as pd
    if not rows:
        np.savez_compressed(out + ".npz", upos=np.zeros(0, np.int32), xyz=np.zeros((0, 3), np.float32),
                            aa=np.zeros(0, np.int8), off=np.zeros(1, np.int64))
        pd.DataFrame().to_csv(out + ".tsv", sep="\t", index=False)
        return
    upos = np.concatenate([r.pop("_upos") for r in rows])
    xyz = np.concatenate([r.pop("_xyz") for r in rows])
    aa = np.concatenate([r.pop("_aa") for r in rows])
    n = np.array([r["n_obs"] for r in rows], np.int64)
    off = np.r_[0, np.cumsum(n)]
    np.savez_compressed(out + ".npz", upos=upos, xyz=xyz, aa=aa, off=off)
    pd.DataFrame(rows).to_csv(out + ".tsv", sep="\t", index=False)


if __name__ == "__main__":
    import argparse, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default=f"{WORK}/entries_needed.txt")
    ap.add_argument("--accessions", default=f"{WORK}/human_accessions.txt")
    ap.add_argument("--sifts", default=f"{ROOT}/data/external/sifts/pdb_chain_uniprot.tsv.gz")
    ap.add_argument("--resolu", default=f"{WORK}/resolu.idx")
    ap.add_argument("--out", default=f"{WORK}/smoke")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    keep = set(open(a.accessions).read().split())
    segs, chain_acc = read_sifts(a.sifts, keep)
    resolu = read_resolu(a.resolu)
    ent = [e.strip() for e in open(a.entries) if e.strip()]
    if a.limit:
        ent = ent[:a.limit]
    rows, errs = [], collections.Counter()
    for p in ent:
        r, info = parse_entry(p, segs, chain_acc, resolu)
        rows += r; errs[info["err"]] += 1
    print(f"{len(ent)} entries -> {len(rows)} chains; status {dict(errs)}", flush=True)
    if rows:
        df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
        print(df["ctx"].value_counts().to_string())
        print(df.head(8).to_string())
    write_shard(rows, a.out)
