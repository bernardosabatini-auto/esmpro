"""cf12: alternative per-chain labels for the same permutation test -- ligand occupancy, and a sham.

cf04 asks whether a protein's conformation tracks a two-level label. Until now the label has always been
about PARTNER CHAINS: the assembly's composition (`ctx`) or the chain's own contacts (cf08). Two other
labels are worth running against exactly the same distances and the same permutation design.

LIGAND (`--kind ligand`) -- apo vs holo. This is the question the Saldano set asks, and it is the one
label for which this catalogue is far better powered than for partners: 7,175 accessions have at least two
depositions on each side, against 599 proteins that could ever reach the bar under the partner label.

  WHAT COUNTS AS A LIGAND. cf01 records every het residue within 5 A of a CA that is not in its
  crystallisation-junk list, which is the right rule for an annotation and the wrong one for this label:

    - MODIFIED POLYMER RESIDUES are not ligands. Phosphoserine, formylmethionine and pseudouridine are
      parts of a chain, not things bound to one. 45,112 chain-hits carry one, and pseudouridine alone
      would have marked 4,009 chains "holo" for sitting next to rRNA.
    - GLYCANS are a property of the expression system. NAG is the single most common code in the whole
      table (29,852 chains); a protein is not in a different functional state because it was made in
      insect cells.
    - LIPIDS AND DETERGENTS track the preparation, not the state. A membrane protein in LMT and the same
      protein in digitonin are not apo and holo.

  Each class is an explicit, auditable list, every run prints how many chains each one moved, and
  `--ligand-set all` keeps the glycans and lipids so the choice can be argued with rather than assumed.
  Modified residues are excluded under both settings: that one is not a judgement call.

SHAM (`--kind sham`) -- the control the catalogue did not have. A label drawn at random from inside the
very permutation space the test uses: per accession, the observed number of "bound" DEPOSITIONS is
reassigned to depositions uniformly at random. By construction there is nothing to find, so the whole
pipeline downstream of the label -- the pseudo-F, the exact enumeration, the floor, Benjamini-Hochberg,
the tier rules -- must return essentially no tier B. If it returns a pile of hits, the hits were never
about context. This tests the CODE, where re-seeding the null only tests the null.

  python cf12_labels.py --tag allspecies_v2 --kind ligand
  python cf12_labels.py --tag allspecies_v2 --kind sham --seed 0

Writes work/labels_<tag>_<kind>.tsv: pdb, chain, label. cf04 --labels attaches it by (pdb, chain).
"""
import os, sys, zlib, argparse, collections
import numpy as np
import pandas as pd

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"

# Sugars that are almost always N- or O-linked glycosylation rather than a bound ligand. A lectin really
# binding a free sugar is misread by this list, which is the price of not calling 29,852 glycosylated
# chains holo; `--ligand-set all` is there for anyone who wants to pay the other price instead.
GLYCAN = {
    "NAG", "NDG", "NGA", "A2G", "BMA", "MAN", "BGC", "GLC", "GAL", "GLA", "FUC", "FUL", "SIA", "NAN",
    "NGC", "XYP", "XYS", "RAM", "RIP", "GCU", "BDP", "IDS", "SGN", "MUB", "KDO", "G6D", "ADA", "GTR",
    "MBG", "AMU", "M3M", "GYP", "TYV", "ABE", "FCA", "FCB", "GXL", "LXZ", "LAT", "SUC", "TRE", "MAL",
}
# Lipids, detergents and the cholesterol-like additives that come with a membrane-protein preparation.
# Chlorophylls, carotenoids and hemes are deliberately NOT here: they are cofactors of the protein.
LIPID_DETERGENT = {
    "CDL", "LHG", "LMG", "PGV", "PGW", "PGT", "SQD", "DGD", "DGA", "MGD", "3PE", "6PE", "PEE", "PEF",
    "PEH", "PEK", "PC1", "PCW", "PCF", "PLC", "PX4", "POV", "PEV", "PSC", "PGM", "SPH",
    "OLC", "OLA", "OLB", "PLM", "MYR", "STE", "PAM", "DAO", "DKA", "LPP", "TGL",
    "LMT", "LDA", "BOG", "BNG", "C8E", "C10", "DDQ", "TRD", "UND", "D12", "D10", "HEX", "HEZ", "HP6",
    "SDS", "NHE", "7PE", "12P", "15P", "ETE", "OCT", "MPG", "F09", "JEF", "Y01", "CLR", "CHD", "CHS",
    "DTV", "DTU", "BU1", "BU2", "MB3", "P33", "P4C", "PX8", "LI1", "UNU",
}


def classify(codes):
    """Split the het codes seen in the chain table into the four classes above, once per distinct code."""
    import gemmi
    out = {}
    for code in codes:
        if code in GLYCAN:
            out[code] = "glycan"
            continue
        if code in LIPID_DETERGENT:
            out[code] = "lipid_detergent"
            continue
        ri = gemmi.find_tabulated_residue(code)
        # gemmi's table covers the standard and commonly modified polymer residues, which is exactly the
        # class that has to come out. It does NOT cover the long tail of real ligands -- 45,986 of the
        # 46,232 distinct codes here are unknown to it -- so "unknown" means ligand, not "unclassified".
        if ri is not None and ri.found() and (ri.is_amino_acid() or ri.is_nucleic_acid() or ri.is_water()):
            out[code] = "polymer_residue"
            continue
        out[code] = "ligand"
    return out


def ligand_labels(ch, ligand_set="strict"):
    """`holo` when the chain has at least one het group that counts as a ligand, else `apo`."""
    lig = ch["ligands"].fillna("").astype(str).values
    codes = sorted({c for s in lig if s for c in s.split(";")})
    cls = classify(codes)
    keep = {"ligand"} | ({"glycan", "lipid_detergent"} if ligand_set == "all" else set())
    good = {c for c, k in cls.items() if k in keep}
    lab = np.array(["holo" if (s and any(c in good for c in s.split(";"))) else "apo" for s in lig])

    n = collections.Counter(cls.values())
    hits = collections.Counter()
    for s in lig:
        if s:
            for c in set(s.split(";")):
                hits[cls[c]] += 1
    print(f"  het codes: {len(codes)} distinct -> " +
          ", ".join(f"{k} {n[k]} codes / {hits[k]:,} chain-hits" for k in sorted(n)), flush=True)
    print(f"  ligand set '{ligand_set}': counts as a ligand = {sorted(keep)}", flush=True)
    # What the exclusions actually cost, stated rather than assumed: chains that would have been holo
    # under the permissive reading and are apo under this one.
    loose = {c for c, k in cls.items() if k in ({"ligand", "glycan", "lipid_detergent"})}
    would = np.array([bool(s) and any(c in loose for c in s.split(";")) for s in lig])
    print(f"  holo {int((lab == 'holo').sum()):,}/{len(lab):,} chains ({100*(lab=='holo').mean():.1f} %); "
          f"{int((would & (lab == 'apo')).sum()):,} chains carry only excluded groups", flush=True)
    return lab.astype(str)


def sham_labels(ch, seed=0):
    """A label with the observed per-accession structure and no information in it.

    The reassignment is over DEPOSITIONS, not chains, because that is the unit the test permutes: a sham
    that varied within a deposition would be testing a different design from the one it is controlling.
    Each accession keeps its own observed number of bound depositions, so n_entries_alone/n_entries_bound,
    the size of the assignment space and the p-value floor are all unchanged -- only which depositions
    carry which label moves. Seeded per accession for the same reason cf03 is: a protein's answer must not
    depend on how many other proteins preceded it.
    """
    lab = np.array(["apo"] * len(ch), dtype=object)
    bound = (ch["ctx"].values == "hetero")
    n_mixed = n_moved = 0
    for acc, idx in ch.groupby("accession").indices.items():
        ent = ch["pdb"].values[idx]
        uniq = np.unique(ent)
        # a deposition counts as bound if ANY of its chains is, matching how the assembly label behaves
        obs = np.array([bool(bound[idx][ent == e].any()) for e in uniq])
        k = int(obs.sum())
        rng = np.random.default_rng([seed, zlib.crc32(str(acc).encode())])
        pick = set(uniq[rng.choice(len(uniq), k, replace=False)]) if 0 < k < len(uniq) else \
            (set(uniq) if k == len(uniq) else set())
        lab[idx] = np.where(np.isin(ent, list(pick)), "holo", "apo")
        if 0 < k < len(uniq):
            n_mixed += 1
            n_moved += int(set(uniq[obs]) != pick)
    print(f"  sham: {int((lab == 'holo').sum()):,}/{len(lab):,} chains labelled bound "
          f"(observed {int(bound.sum()):,}); per-accession bound-DEPOSITION counts preserved exactly, "
          f"chain counts only approximately (depositions differ in how many chains they hold)", flush=True)
    # The sham agrees with the truth wherever there is nothing to permute -- an accession whose every
    # deposition is bound has one assignment, and it is the observed one. Those accessions are untestable
    # anyway. What matters is that the sham MOVED on the accessions that can be tested.
    print(f"  accessions with both labels present: {n_mixed:,}; sham differs from observed in "
          f"{n_moved:,} of them ({100*n_moved/max(n_mixed,1):.1f} %)", flush=True)
    return lab.astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="allspecies_v2")
    ap.add_argument("--kind", required=True, choices=["ligand", "sham"])
    ap.add_argument("--ligand-set", default="strict", choices=["strict", "all"])
    ap.add_argument("--seed", type=int, default=0, help="sham only")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    src = f"{WORK}/chains_{a.tag}.tsv"
    # keep_default_na=False, and it is not cosmetic: 146 chains in this table are called "NA". With
    # pandas' default rules both the chain id here and the chain id in the label file this writes become
    # NaN, the label file then carries an empty chain id, and cf04's lookup misses all 146.
    ch = pd.read_csv(src, sep="\t", dtype={"pdb": str, "chain": str, "ligands": str},
                     keep_default_na=False)
    print(f"cf12 {a.kind}: {len(ch):,} chains from {src}", flush=True)
    lab = ligand_labels(ch, a.ligand_set) if a.kind == "ligand" else sham_labels(ch, a.seed)

    x = pd.crosstab(ch["ctx"].values, lab)
    print("  against the assembly label:", flush=True)
    print(x.to_string(), flush=True)
    sfx = a.kind + ("_all" if (a.kind == "ligand" and a.ligand_set == "all") else "")
    out = a.out or f"{WORK}/labels_{a.tag}_{sfx}.tsv"
    # KEYED BY (pdb, chain, accession), not by (pdb, chain). One author chain can appear twice in the
    # chain table under two accessions -- a fusion construct, a chimera -- and the sham label is drawn per
    # ACCESSION, so those two rows can legitimately disagree. A two-column key would silently give both
    # rows whichever label was written last.
    pd.DataFrame(dict(pdb=ch["pdb"].astype(str), chain=ch["chain"].astype(str),
                      accession=ch["accession"].astype(str), label=lab)).to_csv(out, sep="\t", index=False)
    print(f"  wrote {out}", flush=True)


if __name__ == "__main__":
    main()
