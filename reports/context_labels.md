# context_labels — binding partner and bound ligand are different questions, and the tier survives a sham

**Runs** `cap40fix` 2300889 (assembly label), `_ligand` 2308970, `_sham` 2308974, `_ligand_all` 2308976, controls `cf13` 2310259; cap-200 sensitivity `cap200f0_ligand` 2308979, `_sham` 2308980. All on kempner_cpu, no GPU. Code `conformations/code/cf12_labels.py`, `cf13_controls.py`, `cf04_select.py` at `c9ec244`. Geometry: `cap40_fix` sweep 2283696, the corrected kernel and coverage denominator described in `chain_cap.md`.

Every label definition below is applied to **the same distances**. cf12 changes no coordinate and no superposition, so the comparison between labellings is between literally the same measurements.

## The question

The catalogue's tier B claims that a protein's conformational spread is explained by its binding context, where context meant the *assembly*: alone = monomer or homo-oligomer, bound = hetero-complex. Three things were never tested.

1. Does the test manufacture hits from its own design? There was no negative control.
2. Is "has a partner" standing in for "has a ligand"? Apo/holo is the question most readers will assume is being asked.
3. Tier C — large conformational change with no context explanation — was never separated from the things that merely look like one.

## 1. The negative control passes

The sham label is drawn from **inside the test's own permutation space**: per accession, the observed number of bound *depositions* is preserved exactly and which ones is reassigned. This is the right null because it leaves every nuisance structure intact — the deposition is the exchangeable unit, and the sham is a different point in the same space the p-value is computed over. It moves the labelling on 82 % of accessions carrying both labels, and coincides with truth where the space is tiny, which is correct rather than a defect.

| | observed | expected if uniform | ratio |
|---|--:|--:|--:|
| p ≤ 0.05 | 61 | 157 | 0.39 |
| p ≤ 0.01 | 5 | 31 | 0.16 |
| p ≤ 0.001 | 1 | 3 | 0.32 |

**q ≤ 0.05: 0 of 3,148 tested. Tier B: 0, against 63 under the real label.**

The sham is *conservative*, not merely null — observed sits below uniform expectation at every threshold. That is the expected signature of enumerated p-values on small discrete spaces, where the attainable p-values are coarse and clamped at their floor, and it is reported rather than treated as a surprise.

## 2. Partner and ligand are nearly disjoint axes

| label | tested | p≤0.05 (expected) | BH cutoff | testable | tier A | **tier B** | tier B\* | tier C |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| assembly (partner) | 2,752 | 579 (138) | p≤0.004 | 599 | 1,974 | **63** | 1,310 | 792 |
| contact (touches a partner) | 3,012 | 686 (151) | p≤0.0048 | 763 | 1,937 | **68** | 1,371 | 792 |
| ligand, strict | 6,983 | 1,068 (349) | p≤0.0015 | 1,464 | 3,080 | **33** | 1,590 | 792 |
| ligand + glycan/lipid | 7,298 | 1,118 (365) | p≤0.0014 | 1,434 | 2,891 | **29** | 1,735 | 792 |
| sham | 3,148 | 61 (157) | — | 0 | 2,155 | **0** | 1,345 | 792 |

The confound test, over each protein's own chains:

- **φ(partner, ligand) median −0.14**; |φ| ≥ 0.8 in **1** protein of 63; undefined (one label constant) in 4.
- Of the 63 assembly-label tier-B hits, **4 are also tier B under ligand labels**: 59 are partner-only, 29 are ligand-only.
- Of the 48 partner hits also analysable under ligand labels, F(partner) > F(ligand) in **45**.

So the partner label is not the ligand label in disguise. The slight *negative* median φ says that within a given protein, chains with a hetero-partner tend if anything to be the ones *without* a bound small molecule. These are two different questions and the catalogue should report them as two axes rather than one "context".

**A third label settles which way the split runs.** The per-chain *contact* label (cf08) asks whether a chain actually touches a partner chain, rather than whether its deposition contains one — physically the most direct form of "bound", and independent of how the assembly was annotated. It covers 100 % of chains, tests 3,012 proteins at 4.5× enrichment (686 at p ≤ 0.05 against 151) and gives 68 tier-B hits.

| | tier B | shared with assembly | shared with ligand |
|---|--:|--:|--:|
| assembly (deposition has a hetero-partner) | 63 | — | 4 |
| contact (chain touches a partner) | 68 | **54** | 3 |
| ligand (chain has a bound small molecule) | 33 | 4 | — |

The two protein-partner labels agree strongly with each other — 54 shared of 63 and 68, with 9 assembly-only and 14 contact-only — and **both are nearly orthogonal to the small-molecule label**, sharing 4 and 3 respectively, with only 3 proteins in all three. The union across all three definitions is 106.

That is the clean statement of the result: the disagreement is not label noise, it is an axis boundary. "Is this protein's spread explained by a protein partner?" and "by a bound ligand?" are different questions with largely different answers, and the two ways of asking the first one agree.

**Tier C is identical at 792 under all four labellings**, which is the consistency check that it never reads the label.

Combining the two robustness axes — label definition and chain draw — **41 proteins are tier B under both protein-partner definitions and present in all three chain draws.** That is the subset to cite; see `tiers.md` for the per-tier confidence assessment.

## 3. Better-powered does not mean more hits

The ligand label tests **2.5× more proteins** (6,983 vs 2,752) and finds far more nominal signal in absolute terms — 1,068 proteins at p ≤ 0.05 against 579 — yet yields **fewer** tier-B members, 33 against 63. Its enrichment over chance is also lower, 3.1× (1,068 / 349) against 4.2× (579 / 138): the extra proteins it reaches are on average weaker, which is what "better powered" buys — breadth, not concentration.

The reason is the multiple-testing family, not the biology. The family of p-values more than doubles, 2,752 → 6,983 (599 → 1,464 of them testable), and the realised cutoff tightens from p ≤ 0.004 to p ≤ 0.0015. This is the same mechanism that moved 8 proteins into tier B in `chain_cap.md` when the cutoff loosened there, seen here at scale and in the opposite direction. It is a real cost of asking a better-powered question with a fixed family-wise criterion, and it means **tier-B counts are not comparable across label definitions** any more than they are across caps.

The permissive variant (glycans and lipids counted as ligands) gives 29 hits against 33, so the exclusions are not driving the result. Those exclusions matter on their own terms: treating any non-standard residue as a ligand would mark 4,009 chains "holo" for carrying pseudouridine next to rRNA, and 29,852 for carrying NAG — the expression system, not a functional state.

One artefact to state rather than bury: **tier A rises to 3,080 under ligand labels purely because "apo" is a larger group than "monomer + homo"**, and tier A thresholds a maximum over that group. That is a label-definition effect with no biology in it, exactly like the cap effect on tiers A and C.

## 4. Tier C is substantially contaminated

Tier C is "large conformational change that context does not explain". Stratifying its 792 members:

| class | n | what it is |
|---|--:|---|
| **clean** | **463** | passes every flag |
| large_nucleic_assembly | 155 | ≥20 polymer chains, >50 % nucleic — the ribosome/spliceosome regime |
| short_chain | 94 | median observed length < 80 aa, where TM is length-normalised and unforgiving |
| no_rigid_core | 80 | min_core_frac < 0.2; the RMSD there is a failed comparison, not a motion |

The ribosomal enrichment is the sharpest of these: **25.0 % of tier C sits in ≥20-chain nucleic assemblies against 0.3 % of tier A — an 82-fold difference.** For such a chain, "conformational change" is frequently the chain being modelled in a different part of a large machine, not the protein changing shape.

`tierC_clean` is now a column, and the clean count — **463, not 792** — is the number worth quoting.

## Cap-200 sensitivity

Repeating the two headline labellings on the cap-200 geometry moves the counts but not the conclusions: sham q ≤ 0.05 = 0 and tier B = 0 (3,311 tested, 69 observed against 166 expected); ligand tier B 85, tested 7,172, q ≤ 0.05 517. Tier C 908 of which 504 clean, with nucleic-assembly contamination at 28.1 % against 0.4 % in tier A. Per `chain_cap.md`, cap 200 is carried as a sensitivity analysis and cap 40 remains the committed catalogue.

## What it changed

- `cf12_labels.py` builds per-chain ligand and sham labels keyed on (pdb, chain, accession), with glycans and lipids/detergents separable; `gemmi`'s tabulated residue table is used only to *exclude* polymer residues, since 45,986 of 46,232 distinct codes are unknown to it.
- `cf13_controls.py` is the standing comparison across label definitions: tier counts, the negative control, tier-B membership overlap, and the φ confound table.
- `cf04_select.py` gains `--labels` / `--ctx-col ctx_ext`, refuses to run without an explicit `--suffix`, and emits `foldswitch_class` and `tierC_clean`.
- The headline tier-C number should be **463 clean**, and tier B should be reported as two axes — 63 partner, 33 ligand, overlapping in 4 — rather than one.
