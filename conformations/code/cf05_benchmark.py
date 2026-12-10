"""cf05: turn the selected accessions into a benchmark set gate22 can read without modification.

Output columns are `name`, `other` and `seqres` -- the schema gate22_build_ensembles.py already consumes
for the CoDNaS set (partner_col="other") -- plus annotation columns it ignores. The annotation is the point
of this set: unlike the Saldano apo/holo and CoDNaS sets it replaces, every pair records WHAT EACH STATE WAS
BOUND TO, so "does the model reach the bound conformation" becomes a question that can be asked.

Two reductions, both of which remove targets and neither of which is optional:
  - gate22's own limits: 32 <= len(seqres) <= 512, standard residues only.
  - redundancy: the PDB is massively redundant, and a benchmark with forty kinase domains in it measures
    kinase domains. Sequences are clustered at 30 % identity with mmseqs2 and one target is kept per
    cluster -- the one with the largest conformational difference, since the set exists to be hard.

The 30 % threshold is the one this project already uses to separate training from evaluation. It is applied
WITHIN the set here; separating it from a training set has to wait until there is a training set again
(the ESM-ProteinAE data was deleted on 2026-11-20).

EVIDENCE, NOT JUST TIER. Every row carries an `evidence` column: `tested` (a permutation test backs the
context claim), `threshold` (tiers A and C, which are thresholds on a measurement and never claimed a
test), or `untested` (tier B* -- a large unbound-vs-bound difference in a protein that could never have
reached the significance bar at any effect size). Note that most tier-B* rows DO carry a p-value; it
simply cannot fall low enough, so a blank `p` is not the mark and must not be used as one. Half of them
sit at p = 1.0 by construction, which is what one apo deposition against one holo deposition returns no
matter how far apart the two structures are. Untested rows are real measurements and are shipped, in their own file and
in `_all_with_untested.csv`; they are kept OUT of `_all.csv`, because that is the file a consumer loads
when it does not want to think about tiers, and there are an order of magnitude more untested rows than
tested context hits. A caveat that outnumbers the result by 18 to 1 stops being a caveat.
"""
import os, sys, gzip, json, argparse, subprocess, collections
import numpy as np
import pandas as pd

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK = f"{PROJ}/work"       # large intermediates, gitignored
RESULTS = f"{PROJ}/results" # small, tracked outputs
CONF = WORK
MMSEQS = os.environ.get("MMSEQS_BIN", "/n/home08/bsabatini/.conda/envs/proteinae/bin/mmseqs")
MIN_LEN, MAX_LEN = 32, 512
IDENT = 0.30


def read_fasta(path):
    seqs, name, buf = {}, None, []
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                parts = line[1:].split("|")
                name = parts[1] if len(parts) > 2 else line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def prov(ch, k):
    """(first author, pubmed) for a chain, with missing values normalised so two unknowns compare equal."""
    g = lambda c: ("" if pd.isna(ch[c].values[k]) else str(ch[c].values[k]).strip())
    return g("author"), g("pubmed")


def pick_pairs(ch, pr, S):
    """One representative pair per accession per tier.

    Tier B wants the pair that most cleanly contrasts alone against bound, so it takes the largest
    alone-vs-bound difference. Tier A takes the largest difference between two UNBOUND chains. Tier C takes
    the lowest TM. A protein can appear in more than one tier and is emitted once per tier it qualifies for.
    """
    use = pr[pr["ok"].values & ~pr["nmr"].values].copy()
    acc_i = ch["accession"].values[use["i"].values]
    use["accession"] = acc_i
    ctx = ch["ctx"].values
    use["ai"] = np.where(ctx[use["i"].values] == "hetero", "bound", "alone")
    use["aj"] = np.where(ctx[use["j"].values] == "hetero", "bound", "alone")
    out = []
    byacc = {a: g for a, g in use.groupby("accession", sort=False)}
    for r in S.itertuples(index=False):
        g = byacc.get(r.accession)
        if g is None or not len(g):
            continue
        for tname, sel, key, asc in (
            ("context", (g["ai"].values != g["aj"].values), "rmsd", False),
            # same selection as `context`; the tier name is the mark that no p-value backs this row
            ("context_untested", (g["ai"].values != g["aj"].values), "rmsd", False),
            ("isolation", (g["ai"].values == "alone") & (g["aj"].values == "alone"), "rmsd", False),
            ("foldswitch", np.ones(len(g), bool), "tm", True),
        ):
            flag = {"context": r.tierB_context, "context_untested": r.tierBstar_untested,
                    "isolation": r.tierA_isolation, "foldswitch": r.tierC_foldswitch}[tname]
            if not flag:
                continue
            sub = g[sel]
            if not len(sub):
                continue
            k = sub[key].idxmin() if asc else sub[key].idxmax()
            row = sub.loc[k]
            i, j = int(row["i"]), int(row["j"])
            # state A is the unbound one where that is meaningful, so "other" is the bound state
            if tname.startswith("context") and ctx[i] == "hetero":
                i, j = j, i
            out.append(dict(
                accession=r.accession, tier=tname,
                name=f"{ch['pdb'].values[i]}.{ch['chain'].values[i]}",
                other=f"{ch['pdb'].values[j]}.{ch['chain'].values[j]}",
                ctx_A=ctx[i], ctx_B=ctx[j],
                partners_A=ch["partners"].values[i], partners_B=ch["partners"].values[j],
                lig_A=ch["ligands"].values[i], lig_B=ch["ligands"].values[j],
                res_A=ch["resolution"].values[i], res_B=ch["resolution"].values[j],
                expt_A=ch["expt"].values[i], expt_B=ch["expt"].values[j],
                rmsd=float(row["rmsd"]), tm=float(row["tm"]), core_frac=float(row["core_frac"]),
                core_rmsd=float(row["core_rmsd"]), n_shared=int(row["n_shared"]),
                F=r.F, p=r.p, n_chains=r.n_chains, n_studies=r.n_studies,
                # `evidence` is the column that matters: "tested" means a permutation test backs this row,
                # "untested" means it could never have reached the bar. Most untested rows still HAVE a
                # p, so a blank p is not the mark. A tier name can be renamed or grepped wrong; this one
                # word cannot be mistaken.
                evidence={"context": "tested", "context_untested": "untested"}.get(tname, "threshold"),
                why_untested=r.why_untested, p_floor=r.p_floor, p_over_floor=r.p_over_floor,
                # which null the p came from: an enumerated space (exact, seed-independent) or
                # 5,000 random draws. A consumer comparing two p-values needs to know.
                p_mode=getattr(r, "p_mode", ""),
                n_entries_alone=r.n_entries_alone, n_entries_bound=r.n_entries_bound,
                n_block_assign=r.n_block_assign,
                # the between/within control, without which an untested row cannot be told from a
                # floppy protein; and the confounds a 1-vs-1 comparison cannot exclude
                within_alone_mean=r.within_alone_mean, within_bound_mean=r.within_bound_mean,
                ctx_ratio=r.ctx_ratio, suggestive=bool(r.context_suggestive),
                # missing provenance counts as the SAME study: the column exists to warn, so an unknown
                # has to fall on the cautious side rather than quietly asserting independence
                same_study=(prov(ch, i) == prov(ch, j)),
                len_gap=abs(int(ch["n_obs"].values[i]) - int(ch["n_obs"].values[j])),
                p_method=r.p_method, frac_em_alone=r.frac_em_alone, frac_em_bound=r.frac_em_bound))
    return pd.DataFrame(out)


def dedup(df, workdir, ident=IDENT):
    """mmseqs2 easy-cluster at `ident`; keep the hardest target per cluster."""
    os.makedirs(workdir, exist_ok=True)
    fa = f"{workdir}/sel.fasta"
    with open(fa, "w") as fh:
        for k, r in df.iterrows():
            fh.write(f">{k}\n{r['seqres']}\n")
    pref = f"{workdir}/clu"
    cmd = [MMSEQS, "easy-cluster", fa, pref, f"{workdir}/tmp",
           "--min-seq-id", str(ident), "-c", "0.8", "--cov-mode", "0", "-v", "1"]
    # Do NOT fall back to "undeduplicated". The whole purpose of this benchmark is that it is not forty
    # near-identical kinase domains, so a silent fallback ships exactly the artefact the stage exists to
    # prevent -- and the caller then prints "after 30% identity clustering", which would be false.
    # capture_output hides mmseqs' own diagnosis, so surface stderr before failing.
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(f"mmseqs not found at {MMSEQS}; set MMSEQS_BIN. Refusing to write an "
                           f"undeduplicated benchmark.")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"mmseqs easy-cluster failed (exit {e.returncode}). Refusing to write an "
                           f"undeduplicated benchmark.\nstderr:\n{(e.stderr or '')[-2000:]}")
    rep = {}
    with open(f"{pref}_cluster.tsv") as fh:
        for line in fh:
            a, b = line.split()
            rep[int(b)] = int(a)
    df = df.copy()
    df["cluster"] = [rep.get(k, k) for k in df.index]
    # hardest = largest rmsd (or lowest tm for the fold-switch tier)
    df["_hard"] = np.where(df["tier"] == "foldswitch", 1.0 - df["tm"], df["rmsd"])
    keep = df.sort_values("_hard", ascending=False).groupby(["tier", "cluster"], sort=False).head(1)
    return keep.drop(columns=["_hard"]).sort_values(["tier", "_hard"] if False else ["tier", "rmsd"],
                                                    ascending=[True, False])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pass1")
    ap.add_argument("--fasta", default=f"{CONF}/human_canonical.fasta.gz")
    ap.add_argument("--out", default=f"{RESULTS}/conf_benchmark")
    ap.add_argument("--taxid", default="",
                    help="restrict to one organism (e.g. 9606) BEFORE clustering. Needed because the 30% "
                         "clustering spans species, so the human rows of the all-species benchmark are not "
                         "the same set as a human-only benchmark: a human target can lose its cluster to a "
                         "homologue from another organism.")
    a = ap.parse_args()

    ch = pd.read_csv(f"{CONF}/chains_{a.tag}.tsv", sep="\t")
    pr = pd.read_csv(f"{CONF}/pairs_{a.tag}_filtered.tsv.gz", sep="\t")
    S = pd.read_csv(f"{CONF}/accessions_{a.tag}.tsv", sep="\t")
    scored = S["tierA_isolation"] | S["tierB_context"] | S["tierC_foldswitch"]
    S = S[scored | S["tierBstar_untested"]]
    # cf04's headline deliberately excludes tier B*, so this stage must use the same definition of
    # "in at least one tier" or the untested count gets quoted downstream as a hit count.
    print(f"{int(scored.sum())} accessions in at least one SCORED tier (A/B/C); "
          f"{int(S['tierBstar_untested'].sum())} more carry an untested tier-B* difference", flush=True)

    df = pick_pairs(ch, pr, S)
    print(f"{len(df)} candidate targets before sequence filters: "
          f"{df['tier'].value_counts().to_dict()}", flush=True)

    if a.taxid:
        T = pd.read_csv(f"{CONF}/accession_organism.tsv", sep="\t", dtype=str).fillna("")
        keep = set(T.loc[T["taxid"] == a.taxid, "accession"])
        n0 = len(df)
        df = df[df["accession"].isin(keep)]
        print(f"  taxid {a.taxid}: {n0} -> {len(df)} candidate targets", flush=True)

    seqs = read_fasta(a.fasta)
    df["seqres"] = [seqs.get(x, "") for x in df["accession"]]
    n0 = len(df)
    df = df[df["seqres"].str.len().between(MIN_LEN, MAX_LEN)]
    df = df[~df["seqres"].str.contains(r"[^ACDEFGHIKLMNPQRSTVWY]", regex=True)]
    print(f"  {n0} -> {len(df)} after seqres present, length {MIN_LEN}-{MAX_LEN}, standard residues",
          flush=True)

    # The sequence must actually span the residues its own reference structures use. SIFTS sometimes maps a
    # chain past the canonical length -- fusion constructs (T4 lysozyme at positions 165-173 inside a GPCR)
    # and precursor numbering -- and a target whose seqres stops short of its own coordinates is a benchmark
    # entry whose sequence and conformations disagree. Five of 1537 targets failed this; they are dropped,
    # not clipped, because which numbering is wrong is not something this stage can decide.
    mx = ch.groupby("accession")["up_end"].max()
    short = df["accession"].map(mx) > df["seqres"].str.len()
    if int(short.sum()):
        print(f"  dropping {int(short.sum())} target(s) whose seqres is shorter than their highest observed "
              f"UniProt position: {sorted(df.loc[short, 'accession'].unique())[:8]}", flush=True)
    df = df[~short]

    # 30 % identity clustering runs ACROSS species, and that is deliberate and is NOT a cross-species
    # comparison. It is sequence de-duplication for benchmark hygiene: a human protein and a bacterial
    # homologue above 30 % identity are near-duplicate test items and only one should be scored. No
    # structure is superposed across species anywhere -- every conformational pair behind every row is two
    # structures of one accession. The consequence to remember when reading the table: per-species counts
    # after this step do not sum to the per-species counts in the catalogue, because clusters span species.
    # Cluster EACH TIER SEPARATELY. mmseqs easy-cluster is a set cover over whatever it is handed, so
    # clustering all tiers together makes one tier's membership depend on which other tiers exist: adding
    # the tier-B* sequences bridged two previously separate isolation clusters and silently moved the
    # isolation count 1011 -> 1010 and foldswitch 451 -> 452, for a reason having nothing to do with
    # either definition. Per-tier clustering makes every tier's target list independent of the others,
    # so the committed counts only change when that tier's own rule changes.
    df = pd.concat([dedup(g, f"{CONF}/mmseqs_{a.tag}/{t}") for t, g in df.groupby("tier", sort=True)])
    print(f"  -> {len(df)} after 30% identity clustering (per tier): "
          f"{df['tier'].value_counts().to_dict()}", flush=True)

    org = {}
    opath = f"{CONF}/accession_organism.tsv"
    if os.path.exists(opath):
        T = pd.read_csv(opath, sep="\t", dtype=str).fillna("")
        org = {a_: (t_, o_) for a_, t_, o_ in zip(T["accession"], T["taxid"], T["organism"])}
    df["taxid"] = [org.get(x, ("", ""))[0] for x in df["accession"]]
    df["organism"] = [org.get(x, ("", ""))[1] for x in df["accession"]]
    if org:
        top = df["organism"].value_counts().head(5).to_dict()
        print(f"  species of the kept targets (top 5): {top}", flush=True)

    cols = (["name", "other", "seqres", "accession", "organism", "taxid",
             "tier", "ctx_A", "ctx_B", "partners_A", "partners_B",
             "lig_A", "lig_B", "res_A", "res_B", "expt_A", "expt_B", "rmsd", "tm", "core_frac",
             "core_rmsd", "n_shared", "evidence", "F", "p", "p_mode", "p_floor", "p_over_floor", "why_untested",
             "n_entries_alone", "n_entries_bound", "n_block_assign",
             "within_alone_mean", "within_bound_mean", "ctx_ratio", "suggestive",
             "same_study", "len_gap", "p_method", "frac_em_alone", "frac_em_bound",
             "n_chains", "n_studies", "cluster"])
    for t, g in df.groupby("tier"):
        g[cols].to_csv(f"{a.out}_{t}.csv", index=False)
        print(f"  wrote {a.out}_{t}.csv  ({len(g)} targets, evidence={g['evidence'].iloc[0]})", flush=True)
    # `_all.csv` is what a consumer loads when it does not want to think about tiers, and gate22 reads
    # name/other/seqres and ignores the rest -- so an untested row dropped in here is scored as evidence
    # by default. There are an order of magnitude more of them than there are tested context hits, which
    # would make the caveat, numerically, the benchmark. They ship in their own file and in
    # `_all_with_untested.csv`; `_all.csv` stays the tested/threshold set it has always been.
    keep = df["evidence"] != "untested"
    df[keep][cols].to_csv(f"{a.out}_all.csv", index=False)
    print(f"  wrote {a.out}_all.csv  ({int(keep.sum())} targets; {int((~keep).sum())} untested rows "
          f"held back)", flush=True)
    # written unconditionally: a run with no untested rows would otherwise leave the PREVIOUS run's copy
    # on disk looking current, which is the same stale-artefact failure the labelled filenames exist for
    df[cols].to_csv(f"{a.out}_all_with_untested.csv", index=False)
    print(f"  wrote {a.out}_all_with_untested.csv  ({len(df)} targets; filter on `evidence`)", flush=True)


if __name__ == "__main__":
    main()
