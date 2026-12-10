---
title: "Additional text 15: proteins that change shape — a conformational catalogue across 4,227 species"
date: "10 December 2026, 14:49 EST (rendered); commit c25c05c-dirty"
geometry: margin=2.2cm
fontsize: 10pt
---

# 1. Question

Which proteins are seen in more than one conformation when alone, and which adopt a *different*
conformation when bound to a partner? The second question has no catalogue. CoDNaS records conformational
diversity and the Saldaño apo/holo set records ligand-induced change, but neither annotates what else was in
the assembly, so "does this protein's shape depend on who it is bound to" cannot be asked of either.

Two answers are reported separately throughout, and the distinction is the most important thing in this
document. **62 proteins** have a conformational difference that a permutation test attributes to their
partner — 45 of them in every one of three chain draws (§5e). A further **1,343** have a large unbound-vs-bound difference that *no* test could resolve,
because with one or two depositions on a side there are too few distinct label assignments for any effect
size to reach significance. Those are kept and marked rather than dropped, since a censored test is not a
null result — but they are never counted as evidence.

This also replaces `data/ensembles/` — the apo/holo and fold-switch splits behind every number in
`reports/generative_benchmarks.md` — deleted on 2026-11-20 with the rest of the ESM-ProteinAE data. A
benchmark set is a few hundred KB of CSV and outlives any model.

# 2. Method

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

Each chain is labelled by its company — `monomer`, `homo` (several copies of itself) or `hetero` (at least
one different protein or a nucleic acid) — and by the ligands within 5 Å. Three context labels rather than
two matters: a homodimer is unbound in the sense the question means but is not a monomer, and merging them
is the easiest way to manufacture a partner effect out of nothing.

## 2a. The decisive statistic

A **PERMANOVA** on each protein's own distance matrix: pseudo-F from the between/within decomposition, with
the null built by permuting the context labels. This is the right test for one specific reason — a protein
that is simply floppy has a large matrix *and* a large within-group term, so it does not score. Ranking on
RMSD would return a list of flexible proteins and nothing else (Figure 1).

**The permutation is over depositions, not chains.** The reason is *not* that an entry's chains are
copies of each other. Measured over all 286,261 same-deposition pairs, the median difference between two
chains of one entry is 0.29 Å, but **6.6 % exceed 2 Å and 1.4 % have TM < 0.70** — and the spread is
larger in complexes (9.4 % of `hetero` pairs above 2 Å, against 4.6 % of `homo`). GroEL shows both
extremes: two chains of `9wid` differ by **3.80 Å** (the two rings are in different states) while two
chains of `8bl2` are identical to 0.00 Å (symmetry-constrained copies).

The reason is that **the label is constant within the entry**. Both of those `9wid` chains are tagged
`hetero` whether they are the switched ring or the unswitched one, so permuting chains adds *n* without
adding a single independent realisation of the variable under test, and the null distribution comes out
far too narrow. Labels are permuted at the entry level, the unit that was actually sampled, and a protein
must have at least two depositions on each side to enter the context tier.

**The label can also vary inside one deposition, and then the permutation changes shape.** Under the
per-chain contact label (§2c), a GroES-capped GroEL entry carries seven `hetero` chains and seven `homo`
ones at once. Collapsing such an entry to a single label would put the observed labelling *outside* the
space of labellings being tested, which is not an approximation but a broken p-value. The space is
therefore a product: depositions whose chains all share one label are exchanged with each other, while a
**mixed deposition has its own chains permuted within it**, preserving its own label counts. The second
component is the more valuable one — one specimen, one refinement, one lab, so the contrast carries no
difference in construct, temperature or method. It does not exist under the assembly label, where no
entry is ever mixed, and there the space is exactly the entry-level one described above.

This costs resolution, and the catalogue says so per row. With *E* depositions split *e* / *E−e* there are
only `C(E, e)` distinct label assignments, so p cannot fall below `p_floor` — `1/C(E, e)`, or `2/C(E, e)`
for a balanced split, where an assignment and its complement give the same pseudo-F. Because the tier
requires q ≤ 0.05 across the whole family, the bar that matters is the **realised BH cutoff of p ≤ 0.0040,
not 0.05**. Against that, **only 599 of the 2,759 proteins that returned a p-value could ever have reached
the tier**: 2,160 have too few depositions and 2,246 too few chains. For all of those, "not significant"
means the test could not run.

**Where the space is small enough to write down, it is enumerated rather than sampled.** For 2,450 of the
2,759 tested proteins it holds fewer than 5,000 labellings — three depositions against four is 35, not
5,000 — and drawing 5,000 random assignments from a space of 35 does not make the test finer, it makes
the p-value a random variable with a resolution it does not have. Enumerated, the p-value is exact: no
seed, no clamp, no noise, and `p_mode` records which proteins got one. **1,300 of them sit exactly at
their own floor**, meaning the true labelling gives the highest pseudo-F of every labelling the design
admits. The remaining 309 keep the 5,000-draw null, clamped at the floor so a sampled p can never fall
below the exact one. Both kinds of p-value are valid for the same null, so they go into one
Benjamini–Hochberg family; exact p-values are quantised, so hits near the cutoff move in tie blocks.

Proteins the test cannot resolve are not discarded: they become tier B\* (§5c).

## 2b. Every species, and no comparison between any two of them

Each comparison is between two structures of one UniProt accession, and an accession belongs to one
organism, so every species' answer rests entirely on that species' own structures. There is no orthologue
grouping and no cross-species superposition: that would require a *constructed* residue correspondence, and
a difference between a human and a mouse structure is partly sequence divergence rather than conformation.
The `organism` column partitions results; it never joins two rows.

- **Mixed-species assemblies are kept.** Partners are read from SIFTS for every chain in the assembly,
  independent of the target list, so a human protein solved with a mouse partner or a camelid nanobody is
  labelled `hetero` and analysed normally. The partner's species is irrelevant to the question. (One edge
  case, uncorrected: a protein bound to its own orthologue from another species is `hetero`, because the
  accessions differ, though it is structurally a homodimer.)
- **The 30 % identity clustering in the benchmark spans species.** That is sequence de-duplication for
  benchmark hygiene and involves no structure. It does mean per-species counts after clustering do not sum
  to the per-species counts in the catalogue.

## 2c. Two definitions of "bound"

The context label started as a property of the **assembly**: any chain of a different accession anywhere
in the file made every chain in it `hetero`. That is a statement about the deposition rather than about
the molecule, and GroEL is the case that shows the cost — in a GroES-capped entry, seven subunits are in
the uncapped state and were still labelled "bound", which inflates the within-group term and makes the
test **conservative for exactly the allosteric machines it should be sharpest on**.

The catalogue now carries both labels. The second is computed per chain from its **own contacts**: a
chain is `hetero` when at least three of its residues come within 5 Å of a chain of a different
accession, an unidentified polymer or a nucleic acid; `homo` when it only touches copies of itself,
symmetry copies included; `monomer` when it touches no polymer of 20 residues or more. In `1aon`, chains
A–G contact GroES and come out `hetero` while chains H–N, the uncapped ring, come out `homo`.

Across 734,093 chains the two labels agree 94.3 % of the time. **10,618 chains the assembly calls bound
are in contact with no partner at all**, and 11,519 it calls alone are touching one. Results under both
labels are reported side by side in §5d; the assembly label remains the headline because it is the one
the catalogue's committed files and every earlier number use.

# 3. Scale and cost

| | |
|:--|--:|
| accessions with ≥ 2 PDB entries | 43,293 |
| PDB biological assemblies parsed | 221,842 |
| chains mapped to a target accession | 734,093 |
| accessions with ≥ 2 chains | 41,844 |
| pairwise comparisons | 4,151,282 |
| distinct organisms | 4,227 |

Context split over 734,093 chains: 405,115 `hetero`, 216,838 `homo`, 112,140 `monomer`.

The parse is 521 s on 16 cores. The GPU sweep is 1,130 s at 3,674 pairs/s, at a **median 96 % SM occupancy**
(62 % averaged over the whole job, the difference being the CPU parse at the start) and a peak of 2.7 GiB.
The memory figure is low and honestly so: this is compute-bound on 3×3 decompositions, not memory-bound.

The 145,112 assemblies downloaded (86 GB cache, 8 failures) ran as a **separate job on a partition with no
GPU**, as did the UniProt sequence fetch, selection, the permutation test, mmseqs and plotting. HTTPS
transfer and CPU statistics have no GPU work in them and should not hold a card.

# 4. Guards

Five checks must pass before the kernels will run, and they are in the log of every run:

1. **Invariance.** A structure against a rotated and translated copy of itself: RMSD 1.8 × 10⁻⁵ Å, TM 1.000000.
2. **Known noise.** Isotropic noise of σ = 1 Å must read 1.732 Å (σ times the square root of 3): measured 1.722.
3. **Float32 against float64.** The batched GPU kernel against a NumPy reference: max gap 1.0 × 10⁻⁶ Å.
4. **The TM-score shortcut.** The fixed seed schedule against the exhaustive search: the gap is in
   [+0.0000, +0.0006] and is non-negative by construction, so the approximation can only ever understate
   TM-score — an overestimate would hide exactly the fold changes the fold-switch tier exists to find.
5. **Rigid core.** A synthetic two-domain hinge must score ~0.5 and two unrelated structures ~0: measured
   0.500 and 0.005.

Two further properties are verified outside the kernels, because they are properties of the pipeline rather
than of the geometry:

- **Reproducibility.** Chain rows are sorted into a canonical (accession, pdb, chain, up_beg) order before
  sampling, so the 40-chain draw cannot depend on worker scheduling. Verified by sweeping the same 40,000
  entries at 16 and at 5 workers: 76,539 chains and 455,875 pairs, **every array bitwise identical**.
- **The deposition permutation.** On a synthetic case with one deposition per side and a planted 8 Å
  separation, chain-level permutation returns p = 0.0002 and the deposition permutation returns p = 1.000.
  False-positive rate on null data with adequate depositions: 0.037 against a nominal 0.05.

# 5. Results

| tier | what it is | accessions |
|:--|:--|--:|
| A — isolation | ≥ 2 Å between two *unbound* structures, each conformer in ≥ 2 entries | 1,978 |
| B — context | conformation tracks the partner (FDR q ≤ 0.05 on the deposition permutation, ≥ 2 Å, both conformers replicated, ≥ 2 depositions per side) | 62 |
| C — fold switch | TM ≤ 0.70 between two conformers | 795 |
| B\* — context, untested | ≥ 2 Å unbound-vs-bound in a protein the test cannot resolve (§5c) | *1,343* |

**2,545 accessions are in at least one scored tier**, with a further 1,343 carrying an untested tier-B\*
difference. The context test ran on the 2,759 accessions with at least two chains in both groups; 581
reach p ≤ 0.05 against 138 expected by chance, and 219 survive Benjamini–Hochberg. Tier B adds
effect-size, replication and deposition requirements, which reduces it to 62.

Benjamini–Hochberg is applied **globally**, across all species at once, because the catalogue is one
experiment. Re-running it within each species would shrink the family size and buy back significance.

**"62 of 2,759" is not a prevalence.** Only 599 of those 2,759 could have reached the bar at any effect
size (§2a). The interpretable denominator is that 599, not the number tested.

**And 62 is one draw's count.** Re-drawing the 40-chain sample under two further seeds gives 60 and 51.
Forty-five proteins are in all three draws and 71 in at least one, so the honest statement about the
context tier is "45 proteins reproducibly, 71 at the outside" — see §5e, which is the most important
caveat in this document.

## 5a. The same question, asked separately in each species

| species | analysed | tested | isolation | context | fold switch | ≥ 1 scored tier | *(B\*)* |
|:--|--:|--:|--:|--:|--:|--:|--:|
| *Homo sapiens* | 6,174 | 923 | 652 | 29 | 261 | **836** | *376* |
| *Escherichia coli* K12 | 1,600 | 240 | 165 | 8 | 74 | 213 | *107* |
| *Saccharomyces cerevisiae* | 1,599 | 114 | 43 | 5 | 99 | 136 | *91* |
| *Mus musculus* | 1,369 | 117 | 57 | 1 | 19 | 66 | *54* |
| *Mycobacterium tuberculosis* | 622 | 46 | 53 | 2 | 8 | 59 | *19* |
| *Pseudomonas aeruginosa* | 623 | 48 | 37 | 0 | 11 | 43 | *29* |

**525 of 4,227 organisms have at least one scored hit** and 333 have at least one tier-B\* row. The tail
is thin and should be read as such: 2,460
organisms have only a single analysable protein, so for most species this answers nothing. Counts outside
the top handful of organisms are a ranking of deposition depth, not of biology, and no comparative claim
between species is supported.

## 5b. The top of the context tier

Nothing in the pipeline is told what any of these proteins are.

| accession | protein | organism | alone (dep.) | bound (dep.) | max RMSD (Å) | min TM | F | q | robust |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|:-:|
| P74102 | orange carotenoid protein | *Synechocystis* | 24 (16) | 7 (3) | 20.29 | 0.461 | 2625 | 0.023 | ✓ |
| P00514 | PKA RIα regulatory subunit | bovine | 7 (6) | 7 (5) | 15.65 | 0.410 | 1010 | 0.034 | ✓ |
| P0A7G6 | RecA | *E. coli* | 14 (9) | 12 (7) | 7.03 | 0.832 | 877 | 0.016 | ✓ |
| P07700 | β1-adrenergic receptor | turkey | 9 (9) | 6 (6) | 3.01 | 0.892 | 498 | 0.019 | ✓ |
| P10809 | HSPD1 (HSP60) | human | 18 (11) | 18 (13) | 12.19 | 0.630 | 418 | 0.008 | ✓ |
| P9WJF1 | DprE1 | *M. tuberculosis* | 27 (27) | 8 (4) | 3.83 | 0.930 | 279 | 0.008 | ✓ |
| P05102 | M.HhaI methyltransferase | *H. parahaemolyticus* | 5 (4) | 27 (27) | 3.98 | 0.935 | 237 | 0.008 | ✓ |
| Q07889 | SOS1 | human | 12 (12) | 24 (24) | 4.70 | 0.800 | 136 | 0.008 | ✓ |
| Q12046 | CWC2 splicing factor | yeast | 3 (3) | 14 (14) | 6.22 | 0.807 | 121 | 0.027 | ✓ |
| P62826 | RAN | human | 4 (4) | 32 (32) | 14.48 | 0.751 | 104 | 0.008 | ✓ |
| Q99ZW2 | Cas9 | *S. pyogenes* | 4 (4) | 29 (29) | 32.22 | 0.427 | 90 | 0.008 | ✓ |
| P42574 | caspase-3 | human | 15 (15) | 6 (3) | 5.92 | 0.880 | 90 | 0.025 | — |
| P24941 | CDK2 | human | 20 (20) | 20 (20) | 7.95 | 0.805 | 88 | 0.008 | ✓ |

**`robust` means the protein is in tier B in all three chain draws *and* under the contact label** — four
independent chances to fall out. Twelve of the thirteen clear all four; caspase-3 does not, dropping out
of the third draw and out of the contact-labelled run. That is the §5e instability landing on a named
protein, and it is the reason this table carries the column.

These are textbook partner-induced changes recovered without prior knowledge: the orange carotenoid protein
photoswitch, RecA free against the filament, M.HhaI free against DNA-bound, Cas9 apo against the
RNA/DNA-bound conformation, PKA RIα against the catalytic subunit, RAN and SOS1 against their partners,
CDK2 against cyclin, β1AR inactive against the G-protein complex.

## 5c. Tier B\* — kept and marked, because a censored test is not a null result

One apo structure and one holo structure can differ enormously and still return p = 1.0, because with one
deposition on each side there are only two possible label assignments and both give the same statistic.
That is a statement about resolution, not about the protein. **1,343 accessions** have a ≥ 2 Å mean
unbound-vs-bound difference that no test could resolve at any effect size; **1,075 of them are in no
scored tier**, so they would otherwise be absent from the results entirely. They are kept, marked
`evidence = untested`, excluded from the headline count and from `conf_*_all.csv`, and shipped in their
own file. Most of them *do* carry a p-value — it simply cannot fall low enough — so a blank `p` is not
the mark.

**What this tier lacks, and what replaces it.** Tier B earns its name from the between/within
decomposition: a merely mobile protein has a large between-group term *and* a large within-group term.
An untested row has no test, so the comparison travels with it explicitly. This matters quantitatively —
on proteins the test actively calls null, drawing one unbound chain against one bound chain gives a ≥ 2 Å
difference about a quarter of the time, so effect size alone would make this tier substantially a list of
floppy proteins. The `ctx_ratio` column is the guard:

| | of 1,343 |
|:--|--:|
| `ctx_ratio` < 1 — within-label spread as large as the claimed effect | 304 |
| `no_within_control` — no two chains from different depositions on either side | 310 |
| `min_core_frac` < 0.2 — no rigid core, so the RMSD is a failed comparison | 33 |
| **`context_suggestive`** — ratio ≥ 1.5, real core, underpowered test at its own floor | **520** |

The 1.5 threshold is calibrated rather than chosen: on proteins the test calls null it is exceeded about
2 % of the time. The within-group means count **only pairs from different depositions**, and the
denominator is floored at 0.25 Å — without either, NCS-constrained copies 0.0007 Å apart and redeposited
identical coordinates produced ratios in the thousands, which would have ranked this tier by deposition
practice rather than by rigidity.

What the tier does **not** claim is causation. A single apo from one lab and a single holo from another
differ in construct, crystal form, temperature, resolution and method as well as in partner. 982 of the
1,343 rest on a single deposition on one side and 429 on a single study, so each row ships with
`same_study`, `len_gap`, `res_A`/`res_B`, `expt_A`/`expt_B`, `frac_em_*` and `p_method` beside it.

## 5d. The same structures under the other definition of "bound"

Re-labelling every chain from its own contacts (§2c) changes no coordinate, no superposition and no
distance — only which chains are called bound. It is therefore the cleanest available test of how much
the answer depends on that definition.

| | assembly label | contact label |
|:--|--:|--:|
| proteins the test could run on | 2,759 | 3,018 |
| could reach the bar at any effect size | 599 | 763 |
| realised BH cutoff | p ≤ 0.0040 | p ≤ 0.0048 |
| tier A — isolation | 1,978 | 1,941 |
| **tier B — context** | **62** | **67** |
| tier B\* — untested | 1,343 | 1,405 |
| tier C — fold switch | 795 | 795 |

Tier C is identical to the row, as it must be: it never reads the label. Tier B shares 53 proteins, gains
14 and loses 9 (Figure 6). The gain is not mainly a sharpening of existing tests — it is that 259 more
proteins become testable at all, because a chain-level label can put both groups inside a protein that
the assembly label called uniformly bound.

**462 proteins now have a deposition carrying both labels at once**, 209 of them two or more. That
contrast is the strongest the dataset can offer — one specimen, one refinement, one lab — and it is worth
saying plainly that **it does not yet carry a single hit on its own**: every one of the 67 also clears
the two-depositions-per-side bar, and `within_deposition` is false throughout. The machinery is in place
and the depth is not there yet.

## 5e. How much of a tier is a property of the random draw

At most 40 chains per accession enter the sweep, drawn stratified across context labels under a per-
accession seed. Running the whole pipeline again under two further seeds measures what that costs
(Figure 7):

| tier | counts across three draws | in every draw | in any draw | reproducible |
|:--|:--|--:|--:|--:|
| A — isolation | 1,978 / 1,979 / 1,973 | 1,900 | 2,057 | 92 % |
| **B — context** | **62 / 60 / 51** | **45** | **71** | **63 %** |
| B\* — untested | 1,343 / 1,350 / 1,350 | 1,318 | 1,379 | 96 % |
| C — fold switch | 795 / 786 / 796 | 724 | 866 | 84 % |

Across the whole catalogue 99.1 % of proteins land in exactly the same tiers every time, but that number
hides the one tier where the instability concentrates. **Tier B is 63 % reproducible**, and the single
run's count can be 51 or 62 depending on nothing but the seed. Of the 26 proteins that move, 19 flip on
`q ≤ 0.05`, 7 on the two-independent-studies rule and 6 on the 2 Å threshold; every one is named in
`results/stability_chain_draw.tsv`.

The mechanism is not that the test is noisy. **Re-seeding only the permutation null moves 2 proteins**,
both among the 11 % whose assignment space is too large to enumerate — which is exactly what exact
enumeration was supposed to buy, and it did. What moves tier B is the chain sample: a different 40 chains
give different distances, different replication counts, and — through Benjamini–Hochberg, which couples
every protein in the family to every other — a different cutoff. Raising the 40-chain cap is the obvious
lever and has not been tried.

# 6. The cryo-EM confound

**50.6 % of the chains are cryo-EM and 78.3 % of those are in a hetero-complex, against 32.1 % of X-ray
chains.** So "bound" is close to "imaged by cryo-EM at 3–4 Å", and cryo-EM models differ from 1.8 Å crystal
structures for reasons that have nothing to do with a partner. Two controls, both reported per protein
(Figure 2):

- The **same permutation test with method as the label**. 43 of the 62 context hits have F(context) >
  F(method). The median cryo-EM fraction among their bound chains is **0.70**, against 0.00 among their
  unbound chains, so the confound is substantial in this list.
- The analysis **re-run on X-ray chains only**, keeping 350,418 of 734,093 chains and 1.73 M of 4.15 M
  pairs. **25 of 62 survive**; of the 37 lost, **26 become untestable** because their only bound structures
  are cryo-EM, **7 are tested and fail**, and 4 leave the table altogether. The X-ray run is its own family
  of tests with its own BH cutoff (p ≤ 0.0036 against p ≤ 0.0040), so testability is not directly
  comparable between the run and its control.

An eighth of the context tier is refuted when cryo-EM is removed, and for another 43 % the question cannot
be answered without trusting EM models against crystal structures. GPCRs are the clearest case — active
states exist almost only as cryo-EM complexes with G proteins. The turkey β1-adrenergic receptor reaches
this list precisely because it is one of the few receptors with inactive-state *crystal* structures.

# 7. What it recovers, and what it does not

Both reference sets are mostly not human, so the earlier human-only comparison measured little beyond
species. Run against the whole catalogue, with the denominator being every target whose two states map
through SIFTS to one UniProt accession — which keeps this pipeline's own selection rules inside the
numerator's cost rather than quietly removing them from the denominator:

| | CoDNaS | apo/holo |
|:--|--:|--:|
| reference pairs | 77 | 90 |
| both states on one UniProt accession | 69 | 86 |
| **in a scored tier** | **28 (41 %)** | **20 (23 %)** |
| additionally marked tier B\* | 9 | 1 |
| missed: second conformer in only one deposition | 18 | 11 |
| missed: largest difference in the accession below 2 Å | 9 | 37 |
| missed: accession not analysed (< 2 chains through the filters) | 2 | 13 |

**The two sets fail for opposite reasons, and both are informative.** CoDNaS is a conformational-diversity
set, so its targets do move: the dominant miss is the **replication rule**, 18 proteins whose second
conformer exists in exactly one PDB entry. MAD2L1 and COMT are the textbook cases, with 12.4 and 16.7 Å of
entirely real motion each seen once. That rule is the crystal-packing defence and it is doing its job; the
cost is now measured rather than asserted. The apo/holo set fails on **effect size** — 37 of 86 have no
pair anywhere in the accession reaching 2 Å, because ligand-induced change is mostly sub-2 Å. That set
asks a different question, and a ligand tier could be built from the per-chain ligand annotation this
catalogue already carries.

Counting the tier-B\* marks as well, 37 of 69 CoDNaS targets and 21 of 86 apo/holo targets are present
in the catalogue in some marked form. Per-target outcomes, with the reason for each miss, are in
`results/recovery_codnas.tsv` and `results/recovery_apo.tsv`.

# 8. Limitations

- **The context tier is 63 % reproducible across a reseeded chain draw**, and this is the first thing to
  know about it. The counts are 62 / 60 / 51 over three seeds, 45 proteins in all three and 71 in at
  least one (§5e). Quote the core and the union; a single run's number is not a quantity. Tiers A, B\*
  and C are 92 %, 96 % and 84 % reproducible.
- **Deposition depth governs what is testable.** Only 599 of the 2,759 proteins that returned a p-value
  could have reached the bar at any effect size. A protein absent from tier B is usually under-deposited,
  not conformationally rigid — which is what tier B\* exists to make visible rather than silent.
- **The headline label is still the assembly's, not the chain's.** The per-chain contact label is computed
  and shipped (§2c, §5d), and a reader who prefers it has the whole catalogue under it — but the committed
  numbers, the benchmark files and the X-ray control all use the assembly label, so the two are not
  interchangeable within one analysis. Which label is right is a question about the biology being asked,
  not a defect to be fixed by choosing one.
- **309 of 2,759 p-values are still sampled, not exact.** Those are the proteins whose assignment space
  exceeds 5,000 labellings; they keep the 5,000-draw null and the clamp at their floor, so their p can
  still sit above the exact value by chance. Both proteins that moved between permutation seeds were in
  this group.
- **Crystal packing cannot be excluded from coordinates.** The defence is requiring a conformer in two
  independent studies, imposed on tier B. RCSB assembly files carry no `_symmetry` record, so space group —
  the textbook check — is unavailable and provenance stands in for crystal form.
- **Intrinsically disordered proteins and extended tails dominate parts of tier C**, which has no disorder
  filter. α-Synuclein appears at TM 0.177, which is correct and is not a fold switch; ribosomal proteins
  thread tails into the subunit and score similarly. The rigid-core fraction separates these cases and is in
  the table, but nothing automatic uses it. TM-score's d0 normalisation also makes short chains easier to
  call: the tier is not mostly a TM artefact, but its short-chain subset should be treated separately.
- **Tier A includes rigid proteins with a mobile loop.** 10 % have a rigid-core fraction above 0.9, so the
  ≥ 2 Å comes from a terminus or loop, not a conformational state.
- **The 40-chain cap is the mechanism behind that instability.** A run is reproducible, not sampling-free.
  Raising the cap is the obvious lever and has not been tried; the cost is quadratic in chains per
  accession, which is why the cap exists.
- **Oligomeric state structures the unbound group.** `monomer` and `homo` are kept as separate labels in the
  table but merged to "alone" for the test, and for some proteins the unbound group is internally
  heterogeneous as a result.
- **Ligand state is not controlled.** Bound complexes often arrive with the functional nucleotide; ligands
  are annotated per chain but no ligand-label control is currently run.
- **Assembly 1 only**; entries with several deposited assemblies contribute their first.
- **1,118,601 pairs were dropped** — 791,902 for resolution, 200,379 for coverage, 126,320 for sequence
  mismatch. The mismatch filter removes engineered mutants that SIFTS maps onto the wild-type accession; it
  cannot distinguish a designed mutant from a natural variant. The coverage filter requires the shared
  residues to cover 70 % of the **longer** chain, which excludes fragment-against-full-length comparisons
  and, with them, some genuine multi-domain biology.
- **828 of 43,293 accessions (1.9 %)** have no UniProt sequence, being obsolete or demerged; they are
  analysed structurally but cannot enter the benchmark.
- **Nothing here has been checked against a model**, because there is no model: every `pf_459M` checkpoint
  was deleted on 2026-11-20.

# 9. What it is for

`conformations/results/conf_allspecies_{context,isolation,foldswitch}.csv` are written in the schema
`gate22_build_ensembles.py` already reads (`name`, `other`, `seqres`), with context and species annotation
as extra columns it ignores.

| benchmark | scored targets | isolation | fold switch | context | *+ untested (B\*)* |
|:--|--:|--:|--:|--:|--:|
| all species | **1,493** | 1,008 | 452 | 33 | *669* |
| human only (`conf_benchmark_*`) | 452 | 291 | 148 | 13 | *170* |

`conf_*_all.csv` holds the scored tiers only. The untested rows ship as `conf_*_context_untested.csv` and
in `conf_*_all_with_untested.csv`, and every row of every file carries an `evidence` column
(`tested` / `threshold` / `untested`) so the distinction survives a lost filename. Clustering is applied
**per tier**: mmseqs is a set cover over whatever it is handed, so clustering tiers together made one
tier's membership depend on which others existed.

Species of the all-species targets: 583 human, 215 *E. coli*, 120 yeast, 50 *M. tuberculosis*, 49 mouse.
The human set is built with the species filter applied *before* clustering, because a human target can
otherwise lose its cluster to a homologue from another organism — the human rows of the all-species file
are not the same set.

**The 512-residue limit is the binding constraint, and it is not biology.** Of the 3,888 accessions in at
least one tier, 2,565 rows survive the 32–512 residue window; that bound came from a decoder that has since
been deleted. The full catalogue (`accessions_allspecies.tsv.gz`, every protein tested, not only the hits)
is the primary product; the benchmark CSVs are a length-limited, de-duplicated sample of it.

---

*Code: `conformations/code/cf01_chains.py` (parse + context labels), `cf02_geom.py` (GPU kernels +
selftest), `cf03_sweep.py` (sweep), `cf04_select.py` (filters, PERMANOVA, tiers, species partition),
`cf05_benchmark.py` (packaging), `cf06_figures.py`, `cf07_sequences.py` (UniProt sequences + species
labels). Review agents in `.claude/agents/` run against the code and the design before submission. Jobs:
cf_fetch 181921 (no GPU, 86 GB), cf07 209545 (no GPU), cf03 287694 (1 RTX), reproducibility check 303100
(1 RTX), cf04 305302 (no GPU), cf05 305305 (no GPU). Data: `conformations/results/`, intermediates in
`conformations/work/`.*

![A protein that is merely flexible lies on the diagonal: its unbound structures differ from each other as much as they differ from its bound ones. The context tier is selected off the diagonal.](../../conformations/figures/f1_context_vs_floppy_allspecies.png)

![The cryo-EM confound, tested directly. Each point is one protein, scored twice on its own distance matrix: once with unbound/bound as the label, once with X-ray/cryo-EM. Above the line the partner explains more than the microscope; proteins imaged by only one method have no point.](../../conformations/figures/f2_method_confound_allspecies.png)

![Hinge or refold. A large RMSD with a large rigid core is two rigid pieces moving; a large RMSD with no core is a different structure. TM-score colours the same distinction.](../../conformations/figures/f3_hinge_vs_refold_allspecies.png)

![Where the 2 Å threshold cuts the distribution of all pairwise differences between two structures of the same protein. Every pair is two structures of one UniProt accession, so of one species.](../../conformations/figures/f4_rmsd_distribution_allspecies.png)

![Effect size against what the test could ever resolve. The x axis is the smallest p-value each protein could return given how many depositions back each group; the dashed line is this family's realised Benjamini–Hochberg cutoff. Right of it, no conformational difference can reach significance however large it is — so the points high on that side are large measured changes with no test behind them. Keeping them, marked, is what tier B\* is.](../../conformations/figures/f5_power_vs_effect_allspecies.png)

![The same structures, the same distances, two definitions of "bound". Each point is one protein, scored once with the context label taken from its assembly and once from the chain's own inter-chain contacts. Dotted lines are each run's own Benjamini-Hochberg cutoff; the two runs are separate families of tests. Points on the axes' floor are clipped at 1e-4.](../../conformations/figures/f6_contact_vs_assembly_allspecies.png)

![How much of each tier is a property of the random chain draw rather than of the structures. Blue is the fraction of each tier present in all three draws, out of every protein present in any of them; the absolute numbers and the per-draw counts are labelled. Tier B is the outlier, and it is also the tier carrying the novel claim.](../../conformations/figures/f7_seed_stability_allspecies.png)
