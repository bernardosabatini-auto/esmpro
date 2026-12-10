"""cf08: the context label as a property of the CHAIN, not of the assembly.

WHY THIS EXISTS. cf01 labels a chain by what else is in its biological assembly: any chain of a different
accession anywhere in the file makes it `hetero`. That is a statement about the deposition, not about the
molecule. GroEL is the clean counter-example -- fourteen subunits, seven of which are bound to GroES and
seven of which are not, all fourteen labelled `hetero`. The unbound ring's conformation then sits inside
the `bound` group, inflating the within-group term and making the PERMANOVA CONSERVATIVE for exactly the
asymmetric allosteric machines it should be sharpest on. Measured over same-deposition chain pairs, 6.6 %
differ by more than 2 A and 9.4 % of `hetero` pairs do, so this is not a rare edge.

WHAT A CONTACT IS HERE. Two chains are in contact when at least three distinct residue pairs have a
heavy-atom pair within 5 A. One atom pair within 5 A is a brush, not an interface; three residue pairs is
the smallest number that distinguishes a real interface from a crystallographic graze, and the count is
carried out per chain (`max_contact_res`) so a stricter bar can be applied downstream without re-running.

LABEL, per chain, from its own contacts only:
    monomer - contacts no other polymer chain of >= 20 residues
    homo    - contacts only chains of the SAME accession (symmetry copies included: a homodimer formed by
              the assembly operation is a contact, which is why the chain-level identity used here is the
              gemmi chain, never the base name)
    hetero  - contacts a chain of a different accession, a chain with no SIFTS accession, or a nucleic acid

Three deliberate asymmetries with cf01's assembly label, all of them reported rather than hidden:
  - a chain with no accession in SIFTS counts as DIFFERENT. It is a polymer this protein touches and the
    pipeline cannot show it is the same protein; calling it `homo` would be the optimistic error.
  - peptides shorter than 20 residues do not set the label, because they do not set cf01's either and the
    comparison between the two labellings has to differ in ONE thing. They are counted (`n_contact_pep`)
    so a peptide-ligand tier could be built later.
  - nucleic acid counts as a partner only when it is in CONTACT, where cf01 counts any nucleic chain in
    the assembly.

Output: work/contacts_<tag>.tsv, one row per (pdb, chain) -- the accession comparison is deferred to cf04,
which knows which accession each row is about, so a chimeric chain is labelled correctly for each segment.
"""
import os, sys, time, argparse, collections
import numpy as np
import pandas as pd

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"
sys.path.insert(0, f"{PROJ}/code")
import cf01_chains as C1

CONTACT_D = 5.0        # A, heavy atom to heavy atom
MIN_CONTACT_RES = 3    # distinct residue pairs before two chains count as touching
NUC_TAG = "NUC"        # stands in for an accession in the partner list
UNK_TAG = "?"          # a polymer chain SIFTS gives no accession for

_G = {}


def _init(sifts, accessions, cif):
    _G["segs"], _G["chain_acc"] = C1.read_sifts(sifts, set(open(accessions).read().split()))
    _G["cif"] = cif


def entry_contacts(pdb, chain_acc, cif_dir):
    """-> (rows, info). One row per distinct (base chain, accession) kept by cf01, same representative."""
    import gemmi
    path = f"{cif_dir}/{pdb}.cif.gz"
    if not os.path.exists(path):
        return [], dict(pdb=pdb, err="missing")
    try:
        doc = gemmi.cif.read(path)
        block = doc.sole_block()
        st = gemmi.make_structure_from_block(block)
        st.setup_entities()
        # setup_entities SPLITS each chain into polymer, ligand and water parts -- separate Chain objects
        # that all carry the SAME name. Classifying chains in a loop over mdl then lets a chain's ligand
        # part overwrite its polymer part: any entry with a free amino acid bound (1ubs has a free SER)
        # had the protein chain demoted to "peptide", and an entry with one in every chain (5tin, free
        # glycine in a glycine receptor) was thrown out as "nopoly" entirely. That selects for
        # neurotransmitter receptors, amino-acid transporters and PLP enzymes -- the allosteric machines
        # this label exists to get right. Merging the parts back gives one Chain per name, which is also
        # what makes Ignore.SameChain exclude a chain's contacts with its own ligands.
        st.merge_chain_parts()
    except Exception as e:
        return [], dict(pdb=pdb, err=f"read:{type(e).__name__}")
    if len(st) == 0:
        return [], dict(pdb=pdb, err="nomodel")
    mdl = st[0]
    if len(mdl) > C1.MAX_CHAINS:
        return [], dict(pdb=pdb, err="toobig")

    acc_of = chain_acc.get(pdb, {})
    # --- classify every chain once, by residue content. Same universe as cf01: a polymer chain counts as
    # a labelling partner only at >= MIN_RES residues, shorter ones are tracked as peptides.
    kind = {}
    for ch in mdl:
        n_aa = sum(1 for r in ch if r.name.strip() in C1.AA3)
        n_nuc = sum(1 for r in ch if r.name.strip() in C1.NUC)
        if n_nuc and n_nuc >= n_aa:
            kind[ch.name] = "nuc"
        elif n_aa >= C1.MIN_RES:
            kind[ch.name] = "poly"
        elif n_aa > 0:
            kind[ch.name] = "pep"
    if not any(v == "poly" for v in kind.values()):
        return [], dict(pdb=pdb, err="nopoly")

    # --- inter-chain contacts, in C++. Only the chains above go into the search, so water and buffer
    # never reach the contact list; Ignore.SameChain is applied at gemmi-chain level, so a symmetry copy
    # (chain "A-2" against chain "A") is correctly an inter-chain contact and not ignored.
    ns = gemmi.NeighborSearch(mdl, st.cell, CONTACT_D)
    for ch in mdl:
        if kind.get(ch.name):
            ns.add_chain(ch, include_h=False)      # NOT populate(): that adds every atom in the model on
                                                   # top of these, so each selected atom would be indexed
                                                   # twice and every contact reported twice over.
    cs = gemmi.ContactSearch(CONTACT_D)
    cs.ignore = gemmi.ContactSearch.Ignore.SameChain
    res_pairs = collections.defaultdict(set)
    for c in cs.find_contacts(ns):
        a, b = c.partner1, c.partner2
        ka, kb = kind.get(a.chain.name), kind.get(b.chain.name)
        if not ka or not kb or a.chain.name == b.chain.name:
            continue      # Ignore.SameChain compares chain OBJECTS, not names; after the merge above the
                          # two are equivalent, and this line keeps them equivalent if that ever changes.
                          # Without it a chain carrying a free amino acid can "contact itself" and come
                          # out homo.
        na, nb = a.residue.name.strip(), b.residue.name.strip()
        if (na not in C1.AA3 and na not in C1.NUC) or (nb not in C1.AA3 and nb not in C1.NUC):
            continue                                   # a ligand riding inside a polymer chain
        ra = (a.residue.seqid.num, a.residue.seqid.icode)
        rb = (b.residue.seqid.num, b.residue.seqid.icode)
        res_pairs[(a.chain.name, b.chain.name)].add((ra, rb))
        res_pairs[(b.chain.name, a.chain.name)].add((rb, ra))

    touching = collections.defaultdict(list)           # chain name -> [(partner name, n residue pairs)]
    for (u, v), s in res_pairs.items():
        if len(s) >= MIN_CONTACT_RES:
            touching[u].append((v, len(s)))

    # --- one row per BASE chain, taking the first copy in model order, which is the copy cf01 keeps.
    # Keyed on the base alone and not on (base, accession) as cf01 is: the contact list is a property of
    # the chain, identical for every SIFTS segment of it, and two rows with the same (pdb, chain) key
    # would duplicate every chain row they merge onto in cf04.
    rows, done = [], set()
    for ch in mdl:
        if kind.get(ch.name) != "poly":
            continue
        base = C1.base_chain(ch.name)
        if base in done:
            continue
        done.add(base)
        parts, npep, mx = [], 0, 0
        for (other, nres) in touching.get(ch.name, []):
            k = kind.get(other)
            if k == "pep":
                npep += 1
                continue    # max_contact_res exists so a stricter bar can be applied to the LABEL later;
                            # letting a short peptide set it would let a chain with no labelling partner
                            # at all report a 100-residue interface.
            mx = max(mx, nres)
            if k == "nuc":
                parts.append(NUC_TAG)
            else:
                parts.append(acc_of.get(C1.base_chain(other)) or UNK_TAG)
        rows.append(dict(pdb=pdb, chain=base, contact_partners=";".join(sorted(set(parts))),
                         n_contact_chains=len(parts), n_contact_pep=npep, max_contact_res=mx))
    return rows, dict(pdb=pdb, err="")


def _work(pdb):
    try:
        return entry_contacts(pdb, _G["chain_acc"], _G["cif"])
    except Exception as e:
        return [], dict(pdb=pdb, err=f"exc:{type(e).__name__}")


def contact_label(partners, acc):
    """The per-chain context label. Deferred to here so a chimeric chain is labelled per SEGMENT accession,
    the same way cf01 computes `others = [a for a in accs if a != acc]` per segment."""
    ps = [p for p in str(partners or "").split(";") if p]
    if not ps:
        return "monomer"
    return "hetero" if any(p != acc for p in ps) else "homo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default=f"{WORK}/chains_allspecies_v2.tsv",
                    help="the chain table to cover; only its entries are parsed")
    ap.add_argument("--sifts", default=f"{ROOT}/data/external/sifts/pdb_chain_uniprot.tsv.gz")
    ap.add_argument("--accessions", default=f"{WORK}/accessions_all_species.txt")
    ap.add_argument("--cif", default=C1.CIF)
    ap.add_argument("--out", default=f"{WORK}/contacts_allspecies_v2.tsv")
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--entries", default="", help="optional file of PDB ids: run on these only (a probe)")
    a = ap.parse_args()

    from multiprocessing import Pool
    need = pd.read_csv(a.chains, sep="\t", usecols=["pdb", "chain", "accession", "ctx"], dtype=str)
    ent = sorted(set(need["pdb"]))
    if a.entries:
        want = {e.strip().lower() for e in open(a.entries) if e.strip()}
        ent = [e for e in ent if e.lower() in want]
        need = need[need["pdb"].str.lower().isin(want)]
        print(f"  --entries: {len(ent)} of {len(want)} requested entries are in the chain table", flush=True)
    if a.limit:
        ent = ent[:a.limit]
    print(f"{len(need)} chain rows over {len(ent)} entries; {a.nproc} cores", flush=True)

    rows, errs, t0 = [], collections.Counter(), time.time()
    with Pool(a.nproc, initializer=_init, initargs=(a.sifts, a.accessions, a.cif)) as p:
        for k, (r, info) in enumerate(p.imap_unordered(_work, ent, chunksize=64)):
            rows += r
            errs[info["err"]] += 1
            if (k + 1) % 20000 == 0:
                print(f"  {k+1}/{len(ent)} entries, {len(rows)} chains, {time.time()-t0:.0f}s", flush=True)
    print(f"  parsed {len(ent)} entries -> {len(rows)} chain rows in {time.time()-t0:.0f}s; "
          f"status {dict(errs)}", flush=True)
    C = pd.DataFrame(rows)
    C.to_csv(a.out, sep="\t", index=False)
    print(f"  wrote {a.out}", flush=True)

    # --- what changed, measured against the assembly label on the SAME chains. This is the headline of
    # the stage and it belongs in the log, not in a later notebook.
    M = need.merge(C, on=["pdb", "chain"], how="left")
    hit = M["contact_partners"].notna()
    print(f"  matched {int(hit.sum())}/{len(M)} chain rows ({100*hit.mean():.1f} %)", flush=True)
    M = M[hit].copy()
    M["ctx_contact"] = [contact_label(p, acc) for p, acc in
                        zip(M["contact_partners"].fillna(""), M["accession"])]
    print("  assembly label -> contact label:", flush=True)
    x = pd.crosstab(M["ctx"], M["ctx_contact"])
    print(x.to_string(), flush=True)
    same = float((M["ctx"] == M["ctx_contact"]).mean())
    print(f"  identical for {100*same:.1f} % of chains; "
          f"{int(((M['ctx']=='hetero') & (M['ctx_contact']!='hetero')).sum())} chains called BOUND by the "
          f"assembly are not in contact with any partner", flush=True)
    print(f"  contacting a short peptide only: {int((M['n_contact_pep'] > 0).sum())} chains", flush=True)


if __name__ == "__main__":
    main()
