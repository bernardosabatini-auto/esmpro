"""cf13: what the context tier survives -- one table per label definition, compared on the same distances.

Every run compared here used the SAME superpositions. Only the label changed, so a difference between
them is a difference between questions, not between measurements.

  assembly   what else is in the deposition          (the catalogue's definition)
  contact    what this chain actually touches        (cf08)
  ligand     whether this chain has a ligand bound   (cf12 -- the apo/holo question)
  sham       a label drawn from inside the test's own permutation space (cf12 -- the negative control)

THE NEGATIVE CONTROL IS THE POINT. Re-seeding the permutation null tests the null; it cannot tell you
whether the pipeline downstream of the p-value manufactures hits. The sham can: per accession it keeps the
observed number of bound DEPOSITIONS and reassigns which ones they are, so the assignment space, the
p-value floor, the deposition counts and every tier rule are unchanged and there is nothing to find. A
tier-B count near zero is the only acceptable result. Anything else means the tier is reading the design
rather than the data.

THE LIGAND RUN IS TWO THINGS AT ONCE. It is the apo/holo tier this catalogue never had -- and it is the
confound control for the partner claim, because a protein whose partner label and ligand label coincide
cannot distinguish "the shape tracks the partner" from "the shape tracks the ligand". For every partner
hit this reports the phi coefficient between the two labels over that protein's own chains.

  python cf13_controls.py --label allspecies \
      --runs assembly=results/accessions_allspecies.tsv.gz contact=... ligand=... sham=...
"""
import os, sys, argparse
import numpy as np
import pandas as pd

ROOT = os.environ.get("ESM_PROAE_ROOT", "/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae")
PROJ = os.environ.get("CONF_ROOT", f"{ROOT}/conformations")
WORK, RESULTS = f"{PROJ}/work", f"{PROJ}/results"
TIERS = ["tierA_isolation", "tierB_context", "tierBstar_untested", "tierC_foldswitch"]


def load(path):
    return pd.read_csv(path, sep="\t", low_memory=False).set_index("accession")


def phi(a, b):
    """Phi coefficient between two boolean labellings of the same chains; nan when either is constant."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.all() or (~a).all() or b.all() or (~b).all():
        return np.nan
    n = len(a)
    n11, n10, n01, n00 = (a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()
    den = np.sqrt(float(n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    return float((n11 * n00 - n10 * n01) / den) if den else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=path, assembly first")
    ap.add_argument("--chains", default=f"{WORK}/chains_allspecies_v2.tsv")
    ap.add_argument("--ligand-labels", default=f"{WORK}/labels_allspecies_v2_ligand.tsv")
    ap.add_argument("--label", default="allspecies")
    a = ap.parse_args()

    runs = {}
    for spec in a.runs:
        name, _, path = spec.partition("=")
        if not path or not os.path.exists(path):
            sys.exit(f"--runs {spec}: no such file")
        runs[name] = load(path)
    if "assembly" not in runs:
        sys.exit("--runs must include assembly=<the catalogue>, the run everything is compared against")

    # --- 1. tier counts, and how much of each run could be tested at all
    print(f"\n=== tier counts by label definition ({a.label}) ===", flush=True)
    hdr = f"{'label':<12}{'rows':>8}{'tested':>8}{'testable':>9}  " + "".join(f"{t.split('_')[0]:>9}" for t in TIERS)
    print(hdr, flush=True)
    for name, S in runs.items():
        tested = int(S["p"].notna().sum())
        able = int(S["context_testable"].sum())
        print(f"{name:<12}{len(S):>8}{tested:>8}{able:>9}  " +
              "".join(f"{int(S[t].sum()):>9}" for t in TIERS), flush=True)

    # --- 2. THE CONTROL. A sham label must not produce hits.
    if "sham" in runs:
        S, R = runs["sham"], runs["assembly"]
        tested = S[S["p"].notna()]
        print(f"\n=== negative control: a label with nothing in it ===", flush=True)
        print(f"  tested {len(tested)} proteins; tier B {int(S['tierB_context'].sum())} "
              f"against {int(R['tierB_context'].sum())} under the real label", flush=True)
        for t in (0.05, 0.01, 0.001):
            o = int((tested["p"] <= t).sum())
            print(f"    p <= {t:<6}: {o:>6} observed, {t*len(tested):>8.0f} expected if uniform "
                  f"(ratio {o/max(t*len(tested),1e-9):.2f})", flush=True)
        # The p-values are discrete -- most of them are enumerated exactly over a space of a few dozen
        # assignments -- so they are CONSERVATIVE rather than uniform, and a ratio below 1 is the
        # expected result, not a surprise. A ratio near or above 1 at q-level significance is not.
        print(f"    q <= 0.05: {int((S['q'] <= 0.05).sum())}; "
              f"BH cutoff {float(S['bh_cutoff'].iloc[0]):.2g} "
              f"(real run {float(R['bh_cutoff'].iloc[0]):.2g})", flush=True)
        shared = S.index.intersection(R.index)
        both = int((S.loc[shared, "tierB_context"] & R.loc[shared, "tierB_context"]).sum())
        print(f"    of the sham's tier B, {both} are also tier B under the real label "
              f"(the sham can redraw the observed labelling when the space is tiny)", flush=True)

    # --- 3. tier B membership across definitions
    R = runs["assembly"]
    base = set(R.index[R["tierB_context"]])
    print(f"\n=== tier B membership, against the assembly label ({len(base)} hits) ===", flush=True)
    for name, S in runs.items():
        if name == "assembly":
            continue
        hit = set(S.index[S["tierB_context"]])
        print(f"  {name:<10} {len(hit):>5} hits | shared {len(base & hit):>4} | "
              f"only {name} {len(hit - base):>4} | only assembly {len(base - hit):>4}", flush=True)

    # --- 4. the confound: is the partner label the ligand label in disguise?
    out = None
    if "ligand" in runs and os.path.exists(a.chains) and os.path.exists(a.ligand_labels):
        ch = pd.read_csv(a.chains, sep="\t", usecols=["pdb", "chain", "accession", "ctx"], dtype=str)
        L = pd.read_csv(a.ligand_labels, sep="\t", dtype=str)
        m = dict(zip(zip(L["pdb"], L["chain"], L["accession"]), L["label"]))
        ch["lig"] = [m.get(k, "") for k in zip(ch["pdb"], ch["chain"], ch["accession"])]
        G = runs["ligand"]
        rows = []
        for acc, sub in ch[ch["accession"].isin(base)].groupby("accession"):
            r = dict(accession=acc, n_chains=len(sub),
                     phi=phi(sub["ctx"].values == "hetero", sub["lig"].values == "holo"),
                     F_partner=float(R.loc[acc, "F"]), p_partner=float(R.loc[acc, "p"]),
                     frac_holo=float((sub["lig"].values == "holo").mean()))
            if acc in G.index:
                r.update(F_ligand=float(G.loc[acc, "F"]), p_ligand=float(G.loc[acc, "p"]),
                         tierB_ligand=bool(G.loc[acc, "tierB_context"]))
            rows.append(r)
        out = pd.DataFrame(rows).sort_values("phi", ascending=False)
        print(f"\n=== is the partner label the ligand label in disguise? ({len(out)} partner hits) ===",
              flush=True)
        pv = out["phi"].dropna()
        print(f"  phi(partner, ligand) over each protein's own chains: median {pv.median():.2f}, "
              f"|phi| >= 0.8 in {int((pv.abs() >= 0.8).sum())} proteins, "
              f"undefined (one label constant) in {int(out['phi'].isna().sum())}", flush=True)
        if "F_ligand" in out:
            w = out.dropna(subset=["F_ligand"])
            print(f"  of {len(w)} also analysed under ligand labels, F(partner) > F(ligand) in "
                  f"{int((w['F_partner'] > w['F_ligand']).sum())}; "
                  f"{int(w['tierB_ligand'].fillna(False).sum())} are tier B under ligand labels too",
                  flush=True)
        os.makedirs(RESULTS, exist_ok=True)
        p = f"{RESULTS}/controls_{a.label}.tsv"
        out.to_csv(p, sep="\t", index=False)
        print(f"  wrote {p}", flush=True)

    # --- 5. the apo/holo tier in its own right
    if "ligand" in runs:
        G = runs["ligand"]
        print(f"\n=== apo/holo as a question in its own right ===", flush=True)
        print(f"  proteins with a p-value under ligand labels: {int(G['p'].notna().sum())} "
              f"(partner label: {int(R['p'].notna().sum())})", flush=True)
        print(f"  testable against this run's own BH cutoff: {int(G['context_testable'].sum())} "
              f"(partner label: {int(R['context_testable'].sum())})", flush=True)
        print(f"  tier B under ligand labels: {int(G['tierB_context'].sum())}; "
              f"tier B* {int(G['tierBstar_untested'].sum())}", flush=True)


if __name__ == "__main__":
    main()
