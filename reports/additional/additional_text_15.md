---
title: "Additional text 15: proteins that change shape — a conformational catalogue across 4,230 species"
date: "8 December 2026"
geometry: margin=2.2cm
fontsize: 10pt
---

# 1. Question

Which proteins are seen in more than one conformation when alone, and which adopt a *different*
conformation when bound to a partner? The second question has no catalogue. CoDNaS records conformational
diversity and the Saldaño apo/holo set records ligand-induced change, but neither annotates what else was in
the assembly, so "does this protein's shape depend on who it is bound to" cannot be asked of either.

This also replaces something lost: `data/ensembles/` — the apo/holo and fold-switch splits behind every
number in `reports/generative_benchmarks.md` — was deleted on 2026-11-20 with the rest of the ESM-ProteinAE
data. A benchmark set is a few hundred KB of CSV and outlives any model, which is an argument for rebuilding
it before rebuilding anything else.

An earlier version of this document reported a **human-only** catalogue. It is superseded on two counts: the
sweep now covers every species, and a reproducibility defect in the chain sampling (§7) means the earlier
human numbers were one arbitrary draw rather than a stable result. Where numbers have moved, both are given.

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

## 2b. Every species, and no comparison between any two of them

The extension to all species changes the accession list and nothing else. **Each comparison is still between
two structures of one UniProt accession**, and an accession belongs to one organism, so every species'
answer rests entirely on that species' own structures. There is no orthologue grouping and no cross-species
superposition. That was built and then deleted: it would have required a *constructed* residue
correspondence, and a difference between a human and a mouse structure is partly sequence divergence rather
than conformation. The `organism` column partitions results; it never joins two rows.

Two consequences, both deliberate:

- **Mixed-species assemblies are kept.** A target chain's partners are read from SIFTS for every chain in
  the assembly, independent of the target list, so a human protein solved with a mouse partner or a camelid
  nanobody is labelled `hetero` and analysed normally. The partner's species is irrelevant to the question.
  (One edge case: a protein bound to its own orthologue from another species is `hetero`, because the
  accessions differ, though it is structurally a homodimer. It is rare and it is not corrected.)
- **The 30 % identity clustering in the benchmark does span species.** That is sequence de-duplication for
  benchmark hygiene — near-duplicate test items should not be scored twice — and involves no structure. It
  does mean per-species counts after clustering do not sum to the per-species counts in the catalogue.

# 3. Scale and cost

| | human only | all species |
|:--|--:|--:|
| accessions with ≥ 2 PDB entries | 7,015 | 43,293 |
| PDB biological assemblies parsed | 76,663 | **221,842** |
| chains mapped to a target accession | 191,881 | **734,093** |
| accessions with ≥ 2 chains | 6,806 | **41,844** |
| pairwise comparisons | 1,072,851 | **4,151,661** |
| distinct organisms | 1 | **4,230** |

Context split over 734,093 chains: 405,115 `hetero`, 216,838 `homo`, 112,140 `monomer`.

The parse is 593 s of wall time on 16 cores. The GPU sweep is 1,132 s at 3,669 pairs/s, at a **median 96 %
SM occupancy** (62 % averaged over the whole job, the difference being the CPU parse at the start) and a
peak of 2.7 GiB. The memory figure is low and honestly so: this is compute-bound on 3×3 decompositions, not
memory-bound, and no batch size changes that.

The 145,112 assemblies that had to be downloaded (86 GB cache, 8 failures) ran as a **separate job on a
partition with no GPU**, as did the UniProt sequence fetch, selection, the permutation test, mmseqs and
plotting. HTTPS transfer and CPU statistics have no GPU work in them and should not hold a card.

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

A sixth guard fired on the first launch: the kernels aborted on an RTX PRO 6000 because the installed torch
had no sm_120 binary, which would otherwise have surfaced much later as wrong numbers.

**None of these caught the three faults found in this round** (§7). All five are properties of the geometry
kernels, and all three faults were in the plumbing around them — sampling, file paths, a default argument.
That is the lesson of this round rather than a footnote to it.

# 5. Results

| tier | what it is | accessions |
|:--|:--|--:|
| A — isolation | ≥ 2 Å between two *unbound* structures, each conformer in ≥ 2 entries | 2,232 |
| B — context | conformation tracks the partner (FDR q ≤ 0.05, ≥ 2 Å, both conformers independently replicated) | 151 |
| C — fold switch | TM ≤ 0.70 between two conformers | 1,108 |

**2,987 accessions are in at least one tier.** The context test could only run on the **3,157** accessions
with at least two chains in both groups. Of those, 1,273 reach p ≤ 0.05 against 158 expected by chance, and
830 survive Benjamini–Hochberg correction — a large genuine excess. Tier B adds effect-size and replication
requirements on top, which reduces it to 151.

The Benjamini–Hochberg correction is applied **globally**, across all species at once, because the catalogue
is one experiment. Re-running it within each species would shrink the family size and quietly buy back
significance; it is also why human Tier B is 72 here against 77 in the human-only run on 1,093 tests.

## 5a. The same question, asked separately in each species

| species | analysed | tested | isolation | context | fold switch | ≥ 1 tier |
|:--|--:|--:|--:|--:|--:|--:|
| *Homo sapiens* | 6,201 | 1,098 | 771 | 72 | 394 | **1,023** |
| *Escherichia coli* K12 | 1,606 | 272 | 182 | 16 | 98 | 240 |
| *Saccharomyces cerevisiae* | 1,603 | 137 | 47 | 7 | 141 | 182 |
| *Mus musculus* | 1,376 | 132 | 63 | 3 | 27 | 79 |
| *Mycobacterium tuberculosis* | 622 | 52 | 58 | 6 | 13 | 65 |
| *Pseudomonas aeruginosa* | 623 | 51 | 40 | 3 | 12 | 48 |
| *Rattus norvegicus* | 401 | 42 | 36 | 4 | 17 | 45 |
| *Thermus thermophilus* | 454 | 35 | 21 | 2 | 27 | 43 |

**571 of 4,230 organisms have at least one hit.** The tail is thin and should be read as such: 2,463
organisms have only a single analysable protein, so for most species this answers nothing. The question
needs several structures of the *same* protein, and only a few hundred organisms have that. The breadth is
real but it is concentrated — human, *E. coli* and yeast supply over half of everything.

## 5b. What the top of the context tier recovers

Nothing in the pipeline is told what any of these proteins are. The list is its own validation, and going
beyond human is what produced most of it.

| accession | protein | organism | unbound | bound | max RMSD (Å) | min TM | F | q |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| P0A7G6 | RecA | *E. coli* | 14 | 12 | 7.03 | 0.832 | 1090 | 0.0023 |
| P0A937 | BamE | *E. coli* | 3 | 12 | 12.35 | 0.362 | 777 | 0.0154 |
| P06396 | gelsolin | human | 10 | 13 | 23.24 | 0.347 | 580 | 0.0023 |
| P9WFX9 | tryptophan synthase β | *M. tuberculosis* | 4 | 24 | 8.26 | 0.608 | 538 | 0.0040 |
| G0S616 | ribosomal protein uL10 | *T. thermophila* | 2 | 17 | 6.81 | 0.717 | 498 | 0.0275 |
| P07700 | β1-adrenergic receptor | turkey | 9 | 6 | 3.01 | 0.892 | 498 | 0.0040 |
| P10809 | HSPD1 (HSP60) | human | 20 | 18 | 12.67 | 0.630 | 400 | 0.0023 |
| P00514 | PKA RIα regulatory subunit | bovine | 10 | 9 | 15.65 | 0.410 | 353 | 0.0023 |
| P9WJF1 | DprE1 | *M. tuberculosis* | 27 | 8 | 3.83 | 0.930 | 279 | 0.0023 |
| P0ACP7 | PurR repressor | *E. coli* | 4 | 22 | 3.22 | 0.829 | 254 | 0.0023 |
| P05102 | M.HhaI methyltransferase | *H. parahaemolyticus* | 5 | 27 | 3.98 | 0.935 | 237 | 0.0023 |
| Q548M1 | GroEL | *E. coli* | 20 | 20 | 13.65 | 0.635 | 209 | 0.0023 |
| P07900 | HSP90AA1 | human | 18 | 9 | 9.95 | 0.810 | 191 | 0.0023 |
| Q02880 | TOP2B | human | 2 | 23 | 6.23 | 0.750 | 186 | 0.0225 |

These are textbook partner-induced changes: RecA free against the filament, PurR and M.HhaI free against
DNA-bound, uL10 free against assembled into the ribosome, tryptophan synthase β against the α subunit, PKA
RIα against the catalytic subunit, β1AR inactive against the G-protein complex. Chaperonins appear twice
(GroEL and its human counterpart HSPD1) alongside HSP90AA1, which is worth noting in a project built on
chaperone pull-downs.

# 6. The confound that nearly sank this

**50.7 % of the chains are cryo-EM and 78.3 % of those are in a hetero-complex, against 32.1 % of X-ray
chains.** So "bound" is close to "imaged by cryo-EM at 3–4 Å", and cryo-EM models differ from 1.8 Å crystal
structures for reasons that have nothing to do with a partner. Any context effect has to survive this or it
is not a result. Two controls, both reported per protein (Figure 2):

- The **same permutation test with method as the label**. 114 of the 151 context hits have F(context) >
  F(method). But the median cryo-EM fraction among their bound chains is **0.72**, against 0.00 among their
  unbound chains — the confound is substantial in this list.
- The analysis **re-run on X-ray chains only**, which keeps 350,418 of 734,093 chains and 1.74 M of 4.15 M
  pairs. **60 of 151 survive.** Of the 91 lost, **62 become untestable** because their only bound structures
  are cryo-EM, and **29 are tested and fail**.

That last number is the honest headline of this section: **a fifth of the context tier is refuted when
cryo-EM is removed**, and for another 41 % the question cannot currently be answered at all without trusting
EM models against crystal structures. The GPCRs are the clearest case — their active states exist almost
only as cryo-EM complexes with G proteins, so the comparison is unavoidably confounded. That the turkey
β1-adrenergic receptor reaches this list at all is because it is one of the few receptors with inactive-state
*crystal* structures.

# 7. Three faults found this round, and what they cost

All three were in plumbing, not in the measurement, and none was caught by the five kernel guards.

**The chain sampling was not reproducible.** The 40-chains-per-accession cap drew from a single generator
created once per sweep and consumed in accession order, so which 40 chains a protein got depended on how
many accessions happened to precede it. Adding other species to the run therefore resampled every capped
human protein: **586 human accessions changed chain set and 41 moved in or out of the isolation tier**, with
no code change, no warning and plausible numbers either way. The parsed chain tables were byte-identical
between the two runs, which is what localised it. The crosstab was unambiguous — all 586 changed accessions
were capped, and zero uncapped accessions changed. Each accession now seeds its own generator from a hash of
its name, so a protein's answer rests on its own structures and nothing else. **This invalidates the
previously reported human numbers as a stable result**, though not as a valid draw; human Tier A moved
772 → 771 and ≥ 1 tier 1,011 → 1,023 under the corrected seeding.

**The benchmark packager read the human proteome FASTA.** Every non-human target therefore got an empty
sequence and was silently dropped: 635 of 3,491 candidates survived instead of 2,160. The symptom was a
benchmark that barely grew when the catalogue tripled.

**Outputs were not labelled by run.** Neither the benchmark path nor the figure filenames carried the run
label, so the all-species run overwrote the committed human benchmark and figures in place. They were
recovered from git. Both now take an explicit label.

A fourth, smaller fault was caught by a check rather than by accident: five benchmark targets had a `seqres`
**shorter than the highest UniProt position their own structures occupy** — fusion constructs such as T4
lysozyme at positions 165–173 inside a GPCR, and precursor-numbered entries. A target whose sequence does
not span its own reference conformations is a broken benchmark row. They are dropped rather than clipped,
because which numbering is wrong is not decidable at that stage.

## 7b. Faults from the previous round, retained for the record

**The rigid-core measure was wrong twice, and only plotting it revealed either.** First, when fewer than
four residues superposed the fit set reverted to *all* residues and reported a perfect core. Fixing that
exposed a deeper fault: iterating from the *global* superposition finds nothing for a large hinge, and a
synthetic two-domain hinge scored 0.000. The measure now searches from seed windows, like TM-score. Guard 5
exists because of this. **Single-linkage conformer clustering chained**, discarding MAD2L1 for having one
conformer; complete linkage fixed it. **No multiple-testing correction** in the first version; BH q-values
are now used throughout.

# 8. What it recovers, and what it does not

Validating against the two sets this replaces was previously limited by scope, since both are mostly
non-human — 15 of 86 apo/holo and 18 of 68 CoDNaS entries were in scope at all. The all-species sweep
removes that limitation, and re-running the comparison against the full sets is the obvious next check; it
has not been done yet and is not claimed here.

From the human-only comparison, which still holds for those accessions:

- **CoDNaS: 9 of 19 in-scope accessions.** **MAD2L1 and COMT are missed**, with 12.4 and 16.7 Å of entirely
  real motion, because their second conformer exists in only one PDB entry and the replication rule requires
  two. The rule is doing its job and it costs two true positives.
- **apo/holo: 3 of 15.** Most have a maximum RMSD below 2.2 Å. That set is about *ligand*-induced change,
  which is mostly sub-2 Å and falls below the 2 Å threshold by construction. Ligands are annotated on every
  chain, so an apo/holo tier could be added — but as built, this catalogue does not ask that question and
  should not be cited as if it did.

# 9. Critical evaluation

- **Crystal packing cannot be excluded from coordinates.** The defence is requiring a conformer in two
  independent studies, imposed only on Tier B. RCSB assembly files carry no `_symmetry` record, so space
  group — the textbook check — is unavailable and provenance stands in for crystal form.
- **Intrinsically disordered proteins will dominate Tier C**, which is now 1,108 entries and has had no
  disorder filter applied. α-Synuclein appears at TM 0.177, which is correct and is not a fold switch. The
  rigid-core fraction separates the cases and is in the table; nothing automatic uses it.
- **The 40-chain cap is a sampling choice, and the results move with it.** The corrected seeding makes a
  given run reproducible, not sampling-free: tier membership shifted by 1–2 % between two valid draws. The
  catalogue is the product; no individual target count should be quoted as if it were exact.
- **Species coverage is extremely uneven.** 2,463 of 4,230 organisms contribute a single analysable protein.
  Per-species tier counts for anything outside the top ~20 organisms are too small to interpret.
- **Assembly 1 only**; entries with several deposited assemblies contribute their first.
- **152,208 pairs were dropped for sequence mismatch** and 790,047 for resolution. The mismatch filter
  removes engineered mutants that SIFTS maps onto the wild-type accession without comment; it cannot
  distinguish a designed mutant from a natural variant.
- **828 of 43,293 accessions (1.9 %) have no UniProt sequence**, being obsolete or demerged; they are
  analysed structurally but cannot enter the benchmark.
- **Nothing here has been checked against a model**, because there is no model: every `pf_459M` checkpoint
  was deleted on 2026-11-20. The set is built to be used, not yet used.

# 10. What it is for

`conformations/results/conf_allspecies_{context,isolation,foldswitch}.csv` are written in the schema
`gate22_build_ensembles.py` already reads (`name`, `other`, `seqres`), with context and species annotation
as extra columns it ignores.

| benchmark | targets | isolation | fold switch | context |
|:--|--:|--:|--:|--:|
| all species | **1,768** | 1,087 | 598 | 83 |
| human only (`conf_benchmark_*`) | 571 | 322 | 215 | 34 |

Species of the all-species targets: 534 human, 186 *E. coli*, 107 yeast, 46 *M. tuberculosis*, 31 mouse. The
human set is built separately with the species filter applied *before* clustering, because a human target
can otherwise lose its cluster to a homologue from another organism — the human rows of the all-species file
are not the same set.

**The 512-residue limit is the binding constraint, and it is not biology.** Of the 2,987 accessions in at
least one tier, only 2,160 survive the 32–512 residue window — that bound came from a decoder that has since
been deleted. The full catalogue (`accessions_allspecies.tsv.gz`, every protein tested, not only the hits)
is the primary product; the benchmark CSVs are a length-limited, de-duplicated sample of it.

---

*Code: `conformations/code/cf01_chains.py` (parse + context labels), `cf02_geom.py` (GPU kernels +
selftest), `cf03_sweep.py` (sweep), `cf04_select.py` (filters, PERMANOVA, tiers, species partition),
`cf05_benchmark.py` (packaging), `cf06_figures.py`, `cf07_sequences.py` (UniProt sequences + species
labels). Jobs: cf_fetch 181921 (no GPU, 86 GB), cf07 209545 (no GPU), cf03 224831 (1 RTX), cf04 233230 (no
GPU), cf05 241355/245330 (no GPU). Data: `conformations/results/`, intermediates in `conformations/work/`.*

![A protein that is merely flexible lies on the diagonal: its unbound structures differ from each other as much as they differ from its bound ones. The context tier is selected off the diagonal.](../../conformations/figures/f1_context_vs_floppy_allspecies.png)

![The cryo-EM confound, tested directly. Each point is one protein, scored twice on its own distance matrix: once with unbound/bound as the label, once with X-ray/cryo-EM. Above the line the partner explains more than the microscope; proteins imaged by only one method have no point.](../../conformations/figures/f2_method_confound_allspecies.png)

![Hinge or refold. A large RMSD with a large rigid core is two rigid pieces moving; a large RMSD with no core is a different structure. TM-score colours the same distinction.](../../conformations/figures/f3_hinge_vs_refold_allspecies.png)

![Where the 2 Å threshold cuts the distribution of all pairwise differences between two structures of the same protein. Every pair is two structures of one UniProt accession, so of one species.](../../conformations/figures/f4_rmsd_distribution_allspecies.png)
