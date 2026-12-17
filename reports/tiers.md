# tiers — what A, B and C are, how many proteins are in each, and how far each can be trusted

**Catalogue** `conformations/results/accessions_cap40fix.tsv.gz` — 37,897 UniProt accessions scored from the 3,030,644 pairwise comparisons that survive the filters, of 4,151,282 computed; chain cap 40, all species. Geometry: `cap40_fix` sweep 2283696 (1 RTX PRO 6000). Selection: `cf04` 2310565. Seed replicates: `cap40f_s1` 2315109, `cap40f_s2` 2315121. Label controls: `cf12`/`cf13` 2308970–2310259. Code `conformations/code/cf04_select.py` at `7f31003`. Supporting detail in `chain_cap.md` (geometry and the chain draw), `context_labels.md` (label definitions and controls) and `catalogue_rebuild.md` (external recovery).

Every count below is read from that single table, so the numbers in this report are mutually consistent by construction.

## The tiers are not a partition

A, B and C are three different questions asked of the same protein, not three bins. A protein can be in more than one, and **274 are**.

| overlap | n |
|---|--:|
| A ∩ B | 46 |
| A ∩ C | 243 |
| B ∩ C | 19 |
| A ∩ B ∩ C | 17 |
| in at least two tiers | **274** |

The one worth stating out loud: **46 of the 63 tier-B proteins are also tier A.** A protein whose spread is explained by what it binds usually also moves when nothing is bound to it. Tier A is not "the proteins context does not explain" — it is a statement about the unbound ensemble on its own terms.

## What each tier is

The predicate is the definition; the English is a reading of it.

| tier | the predicate in `cf04_select.py` | plain reading | n |
|---|---|---|--:|
| **A** isolation | `alone_max ≥ 2 Å` and `n_multi_conformers ≥ 2` | the largest difference between two chains carrying no hetero-partner is at least 2 Å, and the protein has at least two conformer clusters each deposited twice — *it takes more than one shape with nothing bound to it* | **1,974** |
| **B** context | `q ≤ 0.05` and `between_mean ≥ 2 Å` and ≥2 chains and ≥2 depositions on each side and ≥2 conformers from independent studies | a deposition-permuted PERMANOVA of the chain × chain RMSD matrix against the alone/bound label clears BH across the 2,752 proteins that have a p-value at all (realised cutoff p ≤ 0.004), the groups really are ≥2 Å apart, and neither side is one experiment — *which shape it takes tracks what it is bound to, and that was tested* | **63** |
| **B\*** untested | both labels present, `between_mean ≥ 2 Å`, no p-value attainable at the realised cutoff | 695 are too shallow to resolve — with *e* unbound and *b* bound depositions there are only C(e+b, e) distinct labellings — and 615 have fewer than two chains on one side, where no p-value is computed at all; *a large bound-vs-unbound difference the design could never have resolved* | **1,310** |
| **C** fold switch | `min_tm ≤ 0.70` and `n_multi_conformers ≥ 2` | some pair of its chains cannot be superposed as the same fold, and the protein has at least two conformer clusters each deposited twice — *the shape change is fold-level, and the context test does not account for it* | **792** (**463** clean) |

Tier B\* is excluded from the headline "in at least one tier" count: it is a marked lead, not a result.

**Two things the predicates do not say**, and the readings above are worded not to imply. `n_multi_conformers` is counted over *all* of a protein's chains, so tier A's replication requirement is not replication *among the unbound chains*; and `min_tm` is a minimum over all chain pairs, so nothing ties tier C's low-TM pair to its two replicated conformers. A and C are threshold statements with a replication requirement attached, not conjunctions demonstrated on the same pair of structures. Separately, tier B's deposition requirement has a second route — two depositions each carrying *both* labels, which is stronger evidence because one specimen and one refinement cannot differ by experiment. It is only available under the contact label, and no member of the 63 enters that way.

The PERMANOVA is what makes tier B a claim rather than a ranking. A merely floppy protein has a large between-group term *and* a large within-group term, so it does not score; ranking on raw RMSD would put every mobile protein at the top.

## How many proteins

| tier | selected | in that tier only | seed-stable (in all 3 chain draws) | + both conformers from independent studies |
|---|--:|--:|--:|--:|
| A isolation | 1,974 | 1,702 | 1,896 | **1,099** |
| B context | 63 | 15 | 46 | 63 (all) |
| B\* untested | 1,310 | — | 1,285 | 198 |
| C fold switch | 792 | 547 | 721 | 399 |
| C clean | 463 | — | 435 | **210** |

**In at least one scored tier: 2,538 of 37,897 analysed accessions (6.7 %).** A further 1,310 carry the B\* mark.

"Independent studies" is the strict replication bar — both conformers seen in depositions from different first authors or different primary citations. It is required for tier B and reported but not imposed for A and C, which is why all 63 tier-B members pass it and only 56–59 % of A and C do.

## The funnel into tier B

| step | n |
|---|--:|
| accessions analysed | 37,897 |
| both labels present, p computed | 2,752 |
| could have reached the BH cutoff at its own permutation floor (testable) | 599 |
| q ≤ 0.05 | 221 |
| and between-group mean ≥ 2 Å | 75 |
| and two conformers from independent studies — **tier B** | **63** |

The two large losses are deliberate. **146 proteins have a significant p and a between-group difference under 2 Å** — real but small, and the catalogue's whole premise is that a 1 Å difference between two crystal forms is not a conformational state. Twelve more fail replication. The step from 2,752 to 599 is not a loss at all: it is the recognition that 2,153 proteins have a p-value that could never have reached the cutoff, and those are the ones kept as B\* rather than reported as "tested and failed".

## Confidence

### Reproducibility under re-drawing the chain sample

Three draws of the same catalogue at the same cap and the same geometry. 3,007 of the 37,897 accessions have more than 40 chains and are therefore answered from a sample; for the other 34,890 every chain is used in every draw, so their membership is identical by construction and pools into the statistic as ~92 % dilution. **The column that measures anything is the one conditional on being sampled** — computed over the 3,002 sampled accessions present in all three draws.

| tier | per draw | pooled Jaccard | **conditional Jaccard** |
|---|--:|--:|--:|
| A isolation | 1,974 / 1,974 / 1,968 | 0.924 | **0.740** |
| B context | 63 / 60 / 51 | 0.648 | **0.432** |
| B\* untested | 1,310 / 1,317 / 1,318 | 0.955 | **0.655** |
| C fold switch | 792 / 783 / 794 | 0.835 | **0.587** |
| C clean | 463 / 462 / 465 | 0.884 | **0.655** |

88.87 % of sampled accessions have identical membership across all four flags in all three draws. Tier B is the least stable tier, and that is expected rather than alarming: it is the only tier whose boundary is a q-value, and a q-value at 0.05 is a property of the multiple-testing family as much as of the protein.

### Controls that have been run

| control | what it tests | result |
|---|---|---|
| sham label, permuted within each protein's own label space | does the context test manufacture hits? | **tier B = 0** of 3,148 tested; q ≤ 0.05 in 0; observed below uniform expectation at every threshold |
| X-ray structures only | is the context result a cryo-EM artefact? | tier B falls by about a third in rate (28 of 1,882 proteins with a p-value, 1.49 %, against 63 of 2,752, 2.29 %); **tier C collapses by 70 %** against a 34 % drop in accessions analysed |
| CoDNaS / apo-holo recovery | does the catalogue find proteins known to move? | 41 % and 27 % recovered; the misses are quantified and mostly sub-2 Å motion or single-deposition conformers |
| three label definitions | is "bound" one question or several? | 63 assembly, 68 contact, 33 ligand; **54 shared between the two protein-partner labels**, 3 in all three, union 106 |

### Tier by tier

**Tier A — 1,974. Good as stated, weaker as interpreted.** It is the most reproducible tier (conditional J 0.740) and by far the least contaminated: 75 of 1,974 members carry any of the three structural flags (3.8 %) against 329 of 792 in tier C. Three limits bound what it can be used for. There is **no negative control for a threshold tier** — the sham tests the context test, not the 2 Å cut — so nothing here separates a 2 Å difference between two crystal forms from a 2 Å conformational change. "Alone" means *no hetero-partner in the deposition*, which is not the same as unliganded. And the replication requirement is counted over all of the protein's chains, so it does not certify that the unbound chains themselves show two replicated conformers. Quote **1,974** for "shows ≥2 Å spread among its unbound chains"; quote **1,099** — seed-stable and independently replicated — for anything stronger.

**Tier B — 63. High confidence in the phenomenon, low confidence in the exact list.** For it: the sham returns zero, the real label returns 579 proteins at p ≤ 0.05 against 138 expected (4.2×), and all 63 clear the strict replication bar at a median of 9 studies. Restricting to X-ray structures costs it about a third of its rate (1.49 % against 2.29 % of proteins with a p-value, 7.2 % against 10.5 % of testable ones) — a real but modest dependence on cryo-EM, against the 70 % collapse the same restriction causes in tier C. Against it: this is the least reproducible tier under re-drawing (conditional J 0.432), its boundary is BH-family-dependent, and the count moves with the definition of "bound". **The defensible headline is the 41 proteins that are tier B under both protein-partner definitions and present in all three chain draws** — among them GroEL, HSPD1 (HSP60), CDK2, RAN, parkin and SETD2. The individual rows outside that core are worth reading, not citing.

**Tier C — 463 clean of 792. Moderate, and the name overstates the evidence.** `min_tm ≤ 0.70` is a threshold on a superposition, not a demonstration that a fold switched; the honest reading is "two of this protein's chains are too different to superpose as one fold, and it has two replicated conformers" — the two clauses are not tied to the same pair. 329 of the 792 carry a structural flag (large nucleic-acid assembly, short chain, or no rigid core), and the X-ray-only control corroborates that independently — removing cryo-EM removes 70 % of the tier against a 34 % drop in accessions analysed. Of the 463 clean members, 226 have both conformers from independent studies and **210 are also seed-stable**. Quote 463; treat 210 as the set that survives every filter available.

**Tier B\* — 1,310. These are leads, not results.** No p-value is attainable, so nothing here has been tested; 510 carry `context_suggestive` (between/within ratio ≥ 1.5, a real rigid core, and the observed labelling at its own floor), and only 209 have independent-study replication. The tier exists because dropping them silently would hide the largest bound-vs-unbound differences in the dataset — P74903 moves 18.1 Å between one unbound and twenty-seven bound depositions and is untestable — but every row carries `evidence=untested` so it cannot be mistaken for a result.

### What is not yet controlled

- **Tiers A and C have no negative control.** The sham constrains the context test only. A matched control for the threshold tiers — the same 2 Å and TM 0.70 cuts applied where the difference is known to be crystallographic — does not exist.
- **Crystal packing is addressed by provenance, not by crystal form.** RCSB assembly files do not carry `_symmetry`, so "two independent groups saw it" stands in for "two different crystal forms saw it". That is weaker, and it is the one confound geometry cannot exclude.
- **No tier member has been validated outside the PDB.** Recovery against CoDNaS and apo/holo tests agreement with other people's curation of the same archive, not independent measurement.

## The headline, stated so it can be quoted

> Of 37,897 UniProt accessions with at least two comparable PDB chains, **2,538 (6.7 %) show a replicated conformational difference of ≥2 Å or a fold-level change.** 1,974 move while nothing is bound to them; 63 have spread that a permutation test attributes to binding context, 41 of them robustly to both the chain draw and the definition of "bound"; and 463 change fold by TM ≤ 0.70 after short chains, coreless superpositions and large nucleic-acid assemblies are separated out. **These three counts overlap** — 274 proteins are in more than one, and 46 of the 63 context proteins also move unbound — so they sum to more than 2,538 and must not be added. A further 1,310 proteins show a large bound-versus-unbound difference that the design cannot test, and are marked as such.

## Where the numbers live

`accession`, `tierA_isolation`, `tierB_context`, `tierBstar_untested`, `tierC_foldswitch`, `tierC_clean`, `foldswitch_class`, `context_testable`, `why_untested`, `evidence`, `n_repl_conformers`, `p`, `q`, `bh_cutoff`, `between_mean`, `ctx_ratio` — all in `conformations/results/accessions_cap40fix.tsv.gz`, one row per accession. The per-label variants are `_contact`, `_ligand`, `_ligand_all`, `_sham`; the seed replicates are `_s1`, `_s2`; the X-ray control is `accessions_cap40fix_full_xray.tsv.gz`.
