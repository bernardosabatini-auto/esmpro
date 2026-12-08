---
title: "Additional text 15: proteins that change shape — a human conformational catalogue"
date: "8 December 2026"
geometry: margin=2.2cm
fontsize: 10pt
---

# 1. Question

Which human proteins are seen in more than one conformation when alone, and which adopt a *different*
conformation when bound to a partner? The second question has no catalogue. CoDNaS records conformational
diversity and the Saldaño apo/holo set records ligand-induced change, but neither annotates what else was in
the assembly, so "does this protein's shape depend on who it is bound to" cannot be asked of either.

This also replaces something lost: `data/ensembles/` — the apo/holo and fold-switch splits behind every
number in `reports/generative_benchmarks.md` — was deleted on 2026-11-20 with the rest of the ESM-ProteinAE
data. A benchmark set is 195 KB of CSV and outlives any model, which is an argument for rebuilding it before
rebuilding anything else.

# 2. The method, and why it is cheap

The expensive-looking part of this problem is establishing which residue of one structure corresponds to
which residue of another. It is already solved: SIFTS maps every PDB chain segment to UniProt residue
numbers, so for two structures of the same protein **the correspondence is given, not inferred**. There is
no sequence alignment and no structural alignment anywhere in this pipeline.

What remains is pure geometry — a masked Kabsch superposition, repeated:

| quantity | what it answers | cost per pair |
|:--|:--|:--|
| RMSD | how far apart are the two conformers | 1 superposition |
| rigid-core fraction | a hinge between rigid pieces, or a different core | ~400 superpositions |
| TM-score | is it still the same fold | ~500 superpositions |

Neither the core search nor TM-score is an alignment search; both are iterative reweighting from a schedule
of seed windows. Across the sweep that is on the order of **10⁹ batched 3×3 SVDs**, which is why the work
belongs on a GPU and not on a core.

Each chain is also labelled by its company — `monomer`, `homo` (several copies of itself) or `hetero` (at
least one different protein or a nucleic acid) — and by the ligands within 5 Å. Three context labels rather
than two matters: a homodimer is unbound in the sense the question means but is not a monomer, and merging
them is the easiest way to manufacture a partner effect out of nothing.

The decisive statistic is a **PERMANOVA**: pseudo-F from the between/within decomposition of each protein's
own distance matrix, with the null built by permuting the context labels. This is the right test for one
specific reason — a protein that is simply floppy has a large matrix *and* a large within-group term, so it
does not score. Ranking on RMSD would return a list of flexible proteins and nothing else (Figure 1).

# 3. Scale and cost

| | |
|:--|--:|
| human accessions with ≥ 2 PDB entries | 7,015 |
| PDB biological assemblies parsed | 76,663 |
| chains mapped to a human accession | 191,881 |
| accessions with ≥ 2 chains | 6,806 |
| pairwise comparisons | 1,072,851 |

The parse costs ~26 ms of CPU per entry — 76,663 assemblies in 123 s of wall time on 16 cores. The GPU sweep is 309 s at
3,467 pairs/s. The card ran at a **median 96 % SM occupancy** (62 % averaged over the whole job, the
difference being the CPU parse at the start) and peaked at 2.7 GiB. The memory figure is low and honestly
so: this is compute-bound on 3×3 decompositions, not memory-bound, and no batch size changes that.

The 43,224 assemblies that had to be downloaded (18 GB total cache, 2 failures) ran as a **separate job on a
partition with no GPU**, because HTTPS transfer has no GPU work in it and should not hold a card. Selection,
the permutation test and mmseqs clustering likewise run with no GPU allocated.

# 4. Guards

This project's history is of silent measurement bugs, so the kernels refuse to run until five checks pass,
and they are in the log of every run:

1. **Invariance.** A structure against a rotated and translated copy of itself: RMSD 1.8 × 10⁻⁵ Å, TM 1.000000.
2. **Known noise.** Isotropic noise of σ = 1 Å must read 1.732 Å (σ times the square root of 3):
   measured 1.722.
3. **Float32 against float64.** The batched GPU kernel against a NumPy reference: max gap 1.0 × 10⁻⁶ Å.
4. **The TM-score shortcut.** The fixed seed schedule against the exhaustive search: the gap is in
   [+0.0000, +0.0006] and is non-negative by construction, so the approximation can only ever understate
   TM-score. This is the one that matters most — an overestimate would hide exactly the fold changes the
   fold-switch tier exists to find.
5. **Rigid core.** A synthetic two-domain hinge must score ~0.5 and two unrelated structures ~0: measured
   0.500 and 0.005.

Checks 1–4 passed on the first launch. **Check 5 did not**, and §7 describes what it caught. A sixth guard
also fired on the first launch: the kernels aborted on an RTX PRO 6000 because the installed torch had no
sm_120 binary, which would otherwise have surfaced much later as wrong numbers.

# 5. Results

| tier | what it is | accessions |
|:--|:--|--:|
| A — isolation | ≥ 2 Å between two *unbound* structures, each conformer in ≥ 2 entries | 772 |
| B — context | conformation tracks the partner (FDR q ≤ 0.05, ≥ 2 Å, both conformers independently replicated) | 77 |
| C — fold switch | TM ≤ 0.70 between two conformers | 380 |

The context test could only run on the **1,093** accessions with at least two chains in both groups. Of
those, 473 reach p ≤ 0.05 against 55 expected by chance, and 345 survive Benjamini–Hochberg correction — a
large genuine excess. Tier B adds effect-size and replication requirements on top, which reduces it to 77.

The top of the context tier is its own validation: it recovers textbook cases of partner-induced
conformational change with no prior knowledge supplied to the pipeline.

| accession | protein | unbound | bound | max RMSD (Å) | unbound→bound (Å) | min TM | F | q |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| P06396 | gelsolin | 8 | 14 | 24.01 | 7.40 | 0.338 | 1504 | 0.0022 |
| Q02880 | TOP2B | 2 | 23 | 6.23 | 5.84 | 0.750 | 186 | 0.0163 |
| P10809 | HSPD1 (HSP60) | 20 | 19 | 12.62 | 8.31 | 0.633 | 146 | 0.0022 |
| O75475 | PSIP1 | 10 | 11 | 16.54 | 13.03 | 0.650 | 110 | 0.0022 |
| P24941 | CDK2 | 20 | 20 | 7.89 | 3.81 | 0.817 | 102 | 0.0022 |
| P08238 | HSP90AB1 | 13 | 19 | 10.02 | 8.07 | 0.790 | 96 | 0.0022 |
| P61604 | HSPE1 (HSP10) | 7 | 20 | 4.69 | 3.84 | 0.536 | 70 | 0.0022 |
| P08631 | HCK | 22 | 6 | 11.41 | 2.74 | 0.612 | 64 | 0.0036 |
| Q07889 | SOS1 | 15 | 22 | 7.05 | 3.29 | 0.722 | 53 | 0.0022 |
| P07900 | HSP90AA1 | 18 | 10 | 10.37 | 6.47 | 0.801 | 48 | 0.0022 |
| P54646 | AMPK α2 | 5 | 9 | 5.72 | 4.57 | 0.884 | 43 | 0.0086 |
| P01112 | HRAS | 25 | 13 | 3.60 | 2.62 | 0.852 | 33 | 0.0022 |
| P62826 | RAN | 4 | 32 | 14.51 | 9.94 | 0.745 | 32 | 0.0059 |

Four chaperones appear unprompted — HSPD1, HSPE1, HSP90AA1 and HSP90AB1 — which is worth noting in a project
built on chaperone pull-downs, and is the one result here that connects to the rest of this work.

# 6. The confound that nearly sank this

**50.6 % of the chains are cryo-EM and 76.5 % of those are in a hetero-complex, against 26.7 % of X-ray
chains.** So "bound" is close to "imaged by cryo-EM at 3–4 Å", and cryo-EM models
differ from 1.8 Å crystal structures for reasons that have nothing to do with a partner. Any context effect
has to survive this or it is not a result. Two controls, both reported per protein (Figure 2):

- The **same permutation test with method as the label**. 54 of the 77 context hits have F(context) >
  F(method). But the median cryo-EM fraction among their bound chains is **0.80**, against 0.00 among their
  unbound chains — the confound is substantial in this list, and worse than it looked on the smaller
  first pass (0.12), because the added structures are disproportionately EM complexes.
- The analysis **re-run on X-ray chains only**, which discards 59 % of the pairs. **26 of 77 survive**,
  including CDK2, SOS1, AMPK-α2, HRAS, RAN, gelsolin, TOP2B and PDCD10. Of the 51 lost, **37 become
  untestable** because their only bound structures are cryo-EM, and **13 are tested and fail** — among them
  DDB1, transferrin, EIF4A3, p38α and two opioid receptors.

That last number is the honest headline of this section: **a sixth of the context tier is refuted when
cryo-EM is removed**, and for another half the question cannot currently be answered at all without trusting
EM models against crystal structures. The GPCRs are the clearest case — their active states exist almost
only as cryo-EM complexes with G proteins, so the comparison is unavoidably confounded.

# 7. Three faults found, and what they cost

**The rigid-core measure was wrong twice, and only plotting it revealed either.** First, when fewer than
four residues superposed the fit set reverted to *all* residues and reported a perfect core — so pairs at
TM < 0.5 and RMSD > 4 Å appeared at core fraction 1.0, scoring the worst pairs in the dataset as the best.
Fixing that by counting the residues that actually superpose then exposed a deeper fault: iterating from the
*global* superposition finds nothing for a large hinge, because the all-residue fit is a compromise that
fits neither domain. A synthetic two-domain hinge scored 0.000. The measure now searches from seed windows,
like TM-score, and the same synthetic scores 0.500. Guard 5 exists because of this and would have caught it
at the start.

**Single-linkage conformer clustering chained.** A protein whose structures span a continuum merged end to
end into one cluster and was then discarded for not having two conformers; MAD2L1, the textbook
fold-switcher, came out of the first run with one. Complete linkage fixed it.

**No multiple-testing correction.** The first version selected on raw p over ~1,000 tests. BH q-values are
now used throughout.

# 8. What it recovers, and what it does not

Validating against the two sets this replaces is only partly possible, because both are mostly non-human:
15 of 86 apo/holo entries and 18 of 68 CoDNaS entries are in scope at all.

- **CoDNaS: 9 of 19 accessions.** Recovered include CLIC1 and α-synuclein. **MAD2L1 and COMT are missed**,
  with 12.4 and 16.7 Å of entirely real motion, because their second conformer exists in only one PDB entry
  and the replication rule requires two. The rule is doing its job and it costs two true positives.
- **apo/holo: 3 of 15.** Most have a maximum RMSD below 2.2 Å. That set is about *ligand*-induced change,
  which is mostly sub-2 Å and falls below the 2 Å threshold by construction. Ligands are annotated on every
  chain, so an apo/holo tier could be added — but as built, this catalogue does not ask that question and
  should not be cited as if it did.

# 9. Critical evaluation

- **Crystal packing cannot be excluded from coordinates.** The defence is requiring a conformer in two
  independent studies, imposed only on Tier B. RCSB assembly files carry no `_symmetry` record, so space
  group — the textbook check — is unavailable and provenance stands in for crystal form.
- **Intrinsically disordered proteins will dominate Tier C.** α-Synuclein appears at TM 0.177, which is
  correct and is not a fold switch. The rigid-core fraction separates the cases and is in the table, but no
  disorder filter is applied.
- **The cap is 40 chains per accession**, drawn stratified across context labels under a fixed seed. Capping
  on any quality rank would condition the sample on something correlated with the answer.
- **Assembly 1 only**, as in cm17/cm18; entries with several deposited assemblies contribute their first.
- **48,583 pairs were dropped for sequence mismatch** and 180,411 for resolution. The mismatch filter
  removes engineered mutants that SIFTS maps onto the wild-type accession without comment; it cannot
  distinguish a designed mutant from a natural variant.
- **Nothing here has been checked against a model**, because there is no model: every `pf_459M` checkpoint
  was deleted on 2026-11-20. The set is built to be used, not yet used.

# 10. What it is for

`data/conf/conf_benchmark_{context,isolation,foldswitch}.csv` are written in the schema
`gate22_build_ensembles.py` already reads (`name`, `other`, `seqres`), with the context annotation added as
extra columns it ignores. **561 targets** survive the length, standard-residue and 30 % identity filters:
323 isolation, 203 fold-switch, 35 context. The 30 % clustering is applied *within* the set; separating it
from a training set has to wait until there is a training set again.

The obvious extension is the one the scope decision deferred: the same sweep over all 43,293 non-human
accessions. The pipeline is species-agnostic — only the accession list changes — and the GPU cost is
unchanged at well under an hour. The download is the only real expense.

---

*Code: `code/cf01_chains.py` (parse + context labels), `code/cf02_geom.py` (GPU kernels + selftest),
`code/cf03_sweep.py` (sweep), `code/cf04_select.py` (filters, PERMANOVA, tiers), `code/cf05_benchmark.py`
(packaging), `code/cf06_figures.py`. Jobs: cf03 166858 (1 RTX), cf_fetch 147631 (no GPU), cf04 170720 (no
GPU). Data: `data/conf/`.*

![A protein that is merely flexible lies on the diagonal: its unbound structures differ from each other as much as they differ from its bound ones. The context tier is selected off the diagonal.](../../conformations/figures/f1_context_vs_floppy.png)

![The cryo-EM confound, tested directly. Each point is one protein, scored twice on its own distance matrix: once with unbound/bound as the label, once with X-ray/cryo-EM. Above the line the partner explains more than the microscope; proteins imaged by only one method have no point.](../../conformations/figures/f2_method_confound.png)

![Hinge or refold. A large RMSD with a large rigid core is two rigid pieces moving; a large RMSD with no core is a different structure. TM-score colours the same distinction.](../../conformations/figures/f3_hinge_vs_refold.png)

![Where the 2 Å threshold cuts the distribution of all pairwise differences between two structures of the same human protein.](../../conformations/figures/f4_rmsd_distribution.png)
