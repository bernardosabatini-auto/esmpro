# chain_cap — the chain cap does not make sampled proteins more stable; it makes fewer proteins sampled

**Runs** `cap40_fix` 2283696, `cap200_f0/f1/f2` 2283697/2283699/2283700, `cap40_b6` 2306171 (cf03, 1 RTX PRO 6000 each); selection `cap40fix` 2300889, `cap200f0/f1/f2` 2300891/2300901/2300902 (cf04, kempner_cpu). Code `conformations/code/cf02_geom.py`, `cf03_sweep.py`, `cf04_select.py`, `cf10_stability.py`, `cf14_regress.py` at commit `622f965`. Pre-registration `conformations/results/PREREGISTERED.md`, fixed at `be06f67` before any cap-200 result existed.

Input for every run: 221,842 PDB entries, 43,293 UniProt accessions, all species.

## What was asked

Tier B — proteins whose conformational spread is explained by binding context — was only 63 % reproducible across chain draws. The chain cap was named as the cause: `stratified_cap` returns every chain for an accession at or below NMAX, so only deep proteins are answered from a sample. Raising NMAX from 40 to 200 was the proposed remedy.

## Two measurement bugs found first

**The seed window was built on the wrong index.** `cf02_geom` schedules seed windows of `Ls` consecutive shared residues starting at residue `beg`, but built the mask from the padded *column* index. The two agree only when every column carries a shared residue. In the sweep they do not: cf03's padded width is the union of UniProt positions seen in ≥2 chains of the accession, which is a property of *whichever other chains were sampled*. TM and core_frac therefore depended on the chain draw and the cap — the two things the experiment was trying to vary independently.

Scoring the same synthetic pairs in three layouts isolates it (`cf02_seedtest.py`, 200 pairs):

| layout | TM max \|Δ\| | core_frac max \|Δ\| | pairs with \|Δ\| > 0.01 |
|---|--:|--:|--:|
| padded, contiguous | 0.000000 | 0.000000 | 0/200 |
| **scattered, column index (old)** | **0.218** | **0.311** | **35/200** (core_frac) |
| scattered, residue rank (new) | 0.000000 | 0.000000 | 0/200 |

Padding alone is inert; scattering is what bites. Both conventions leave the same gap to the exhaustive reference on dense layouts (+0.00013 mean, never negative), which is why five selftests passed with the bug live — every one used a dense mask, where column index and residue rank are the same number. Selftest 6 now scatters residues and fails on the old convention.

**Coverage used the wrong denominator.** A chain's observed length was counted *within* `keep`, which holds only positions seen in ≥2 chains. A chain's unique residues were excluded from its own length, overstating coverage for exactly the pairs least alike, and making the filter itself a function of the cap. It now uses the chain's own length.

Against the committed cap-40 catalogue, at the same cap and the same seed, these two fixes move real geometry but not the tier structure:

| column | accessions moved > 0.01 | max \|Δ\| |
|---|--:|--:|
| min_core_frac | 690 | 0.80 |
| max_rmsd | 229 | 24.1 Å |
| min_tm | 225 | 0.72 |
| alone_max | 112 | 22.5 Å |
| between_mean | 58 | 6.43 Å |

Tier Jaccard 0.984–0.998, 28 movers in total; 210 accessions leave the analysable set under the stricter coverage denominator.

## The free regression test, and what it caught

For an accession at or below the smaller cap, `stratified_cap` returns every chain at either cap, so its per-pair numbers must be identical between the two runs. `cf14_regress.py` tests that over 1,993,781 sub-cap pairs. It needs no new computation and no ground truth: the two sweeps are each other's reference.

Result: the pair **sets** are identical, and every integer column is bit-identical — `n_shared`, `n_obs_i`, `n_obs_j`, `n_mismatch` all zero differences. The float columns are not.

| column | max \|A−B\| | rows differing / 1,993,781 |
|---|--:|--:|
| rmsd | 4.2e-05 | 941 |
| tm | 1.2e-06 | 450 |
| core_rmsd | 3.9e-03 | 992 |
| core_frac | 1.4e-03 | 6 |
| max_dev | 2.5e-02 | 984 |

The same pattern appears between two cap-200 runs differing only in chain seed (9,328 differing values over 11,757,654 pairs), which rules out the cap itself. To identify the cause rather than assume it, `cap40_b6` repeats `cap40_fix` at the **same cap and the same seed** and changes only `BUDGET`, 24 M → 6 M. Identical chains, identical pair set, different batch packing:

| column | cap change (40 → 200) | **budget change alone (24 M → 6 M)** |
|---|--:|--:|
| rmsd, max \|Δ\| | 4.2e-05 (941 rows) | **5.5e-05 (5,345 rows)** |
| tm, max \|Δ\| | 1.2e-06 (450) | **5.5e-06 (2,667)** |
| core_rmsd | 3.9e-03 (992) | 9.9e-03 (5,586) |
| max_dev | 2.5e-02 (984) | 1.0e-01 (5,547) |
| core_frac | 1.4e-03 (6) | 4.1e-03 (24) |

Changing the batching knob alone produces *more* differing rows than changing the cap. The mechanism is floating-point reduction order: batch composition determines the order of the summations and batched SVDs inside a launch, and the result differs in the last bits. The `core_frac` and `max_dev` columns amplify it, because a residue sitting within 1e-5 of the core-inclusion threshold crosses it and changes an integer count — a 1.4e-03 move in `core_frac` on a ~700-residue chain is one residue.

**This corrects a claim in commit `622f965`,** which states that BUDGET "changes no number the sweep writes." It changes several, at 1e-5 on the primary metrics. The correct statement is that BUDGET changes no number *beyond floating-point reduction order*, and that the sweep is therefore reproducible only to ~1e-5, not bit-exactly, unless the batching is held fixed.

## Does the pre-registration's own split show it moving a tier?

§5 of the pre-registration requires the cap comparison be split by whether inputs actually differed. For the 34,890 common accessions with ≤ 40 chains, inputs are identical at both caps:

| tier | cap 40 | cap 200 | core | gained | lost | core/union |
|---|--:|--:|--:|--:|--:|--:|
| A isolation | 1455 | 1455 | 1455 | 0 | 0 | **1.000** |
| C foldswitch | 519 | 519 | 519 | 0 | 0 | **1.000** |
| B context | 27 | 35 | 27 | 8 | 0 | 0.771 |
| B\* untested | 1169 | 1157 | 1157 | 0 | 12 | 0.990 |

Tiers A and C do not move at all, so the float differences change no membership there. Tier B gains 8 and loses 0. Those 8 have **bit-identical `p` and `between_mean`** at both caps; only `q` moved, 0.054152 → 0.049092, crossing 0.05. The realised BH cutoff loosened from p ≤ 0.004 to p ≤ 0.0048. The family barely changed size — 2,752 → 2,762 p-values — so what moved the cutoff is its composition: 270 proteins reach q ≤ 0.05 at cap 200 against 221 at cap 40, a denser left tail pushes the cutoff up, and that admits proteins whose own p never moved. The count of testable proteins, 599 → 686, follows from the cutoff rather than causing it. This is Benjamini–Hochberg coupling, exactly as pre-registered — and a caution worth stating plainly: **tier-B membership at the q ≤ 0.05 boundary is a property of the family, not of the protein.**

For the 3,007 accessions with > 40 chains, where inputs genuinely differ, core/union is A 0.798, B 0.558, B\* 0.723, C 0.668.

## The answer to the question that was asked

The pre-registered prediction holds: **55 of 55 tier movers at cap 200 have more than 200 chains.** No sub-cap accession moved through its own data. The chain draw is the whole story for movement.

But the remedy does not work the way it was expected to:

The pre-registration's baseline was measured on the three committed cap-40 draws, which predate the two measurement fixes. Comparing those against cap-200 runs built with the fixes would confound a cap change with a geometry change, so cap 40 was re-drawn at seeds 1 and 2 on the corrected geometry (`cap40f_s1` 2315109, `cap40f_s2` 2315121). The right comparison is the middle and right columns.

| | cap 40, pre-fix geometry | **cap 40, fixed** | **cap 200, fixed** |
|---|--:|--:|--:|
| accessions sampled (above the cap) | 3,002 | 3,002 | 468 |
| **identical tier membership, sampled only** | 88.84 % | **88.87 %** | **88.25 %** |
| tier B, Jaccard conditional on sampled | 0.409 | **0.432** | **0.429** |
| tier B, Jaccard pooled over all accessions | 0.634 | 0.648 | 0.907 |
| tier B union, capped accessions | 44 | 44 | 14 |

The geometry fixes barely move the baseline (88.84 → 88.87 %), so the confound was immaterial in magnitude — but it changes the sign of the quantity the decision rule turns on. On like-for-like geometry the conditional tier-B figure goes **0.432 → 0.429, a marginal decline, not the improvement the 0.409 → 0.429 comparison suggested.**

The pooled tier-B figure leaps from 0.65 to 0.91 and that number is an artefact: it rises because 2,534 fewer proteins are sampled at all, not because sampling improved. **Conditional on being sampled, a protein is not more stable at cap 200 than at cap 40** — 88.25 % against 88.87 %, and tier B 0.429 against 0.432. Both measures are flat to marginally worse.

Tier B is quoted above because it is the tier the question was about. Every tier of the committed catalogue, over the same three draws:

| tier | per draw | pooled Jaccard | **Jaccard conditional on being sampled** |
|---|--:|--:|--:|
| A isolation | 1,974 / 1,974 / 1,968 | 0.924 | **0.740** |
| B context | 63 / 60 / 51 | 0.648 | **0.432** |
| B\* untested | 1,310 / 1,317 / 1,318 | 0.955 | **0.655** |
| C foldswitch | 792 / 783 / 794 | 0.835 | **0.587** |
| C clean | 463 / 462 / 465 | 0.884 | **0.655** |

Tier B is the least stable, which follows from its construction rather than from the data: it is the only tier whose boundary is a q-value, and the q-value depends on the whole BH family. The threshold tiers A and C sit at 0.74 and 0.59 conditional, so sampling moves them too — just less.

The pre-registered prediction also holds on the corrected cap-40 geometry: 383 of 383 mover rows are accessions with more than 40 chains.

So the honest claim is *far fewer proteins are now answered from a sample*, not *tier B is now reproducible*. That contradicts the premise the work started from.

## The decision, read against the rule that was fixed in advance

§3 made the regression failure a stopping condition — "the comparison stops until that is explained." **It is now explained:** the discrepancy is floating-point reduction order from batch packing, it is reproduced and exceeded by changing the batching knob alone with the cap held fixed, and it is not a code change. The stopping condition is discharged and the comparison may be read.

§1 is a separate and stricter bar: adopt NMAX=200 only if **both** the regression test passes **and** the conditional tier-B figure improves. **Neither leg holds.** The test as written requires bit-identity and does not pass. And measured on matched geometry, the conditional tier-B figure does not improve at all — it declines, 0.432 → 0.429 — while identical tier membership among sampled accessions also declines, 88.87 % → 88.25 %.

This is firmer than it looked before the cap-40 geometry was matched. Against the pre-fix baseline the conditional figure appeared to rise 0.409 → 0.429, which would at least have satisfied the second leg; the rise was the measurement fixes, not the cap.

Loosening the tolerance after seeing the result is the exact move pre-registration exists to prevent. So: **the cap-40 catalogue, rebuilt with the two measurement fixes, remains the committed catalogue, and cap 200 is reported as a sensitivity analysis beside it.** The cap-200 tables are kept (`results/accessions_cap200f*.tsv.gz`); they are not promoted to the headline.

The case for revisiting that, stated so it can be weighed rather than assumed: the discrepancy is at 1e-5 on the primary metrics, provably moves no tier A or C membership and moves tier B only through BH; cap 200 cuts the proteins answered from a sample from 3,002 to 468; and it reduces label-composition bias ~8-fold (mean |bound fraction − population| 0.034 → 0.004). Those are real arguments for adopting it, and they are about *coverage* — how much of each deep protein is read at all — not about reproducibility, which is what §1 asked about and which does not improve. They are not arguments to settle by rewriting the test that failed, and the decision is worth making deliberately rather than by default.

The amended form of the test, for the record and *not* used as the criterion: at tolerance 1e-4 the cap comparison passes on `rmsd` (4.2e-05) and `tm` (1.2e-06), and fails on `core_frac` (1.4e-03), `core_rmsd` (3.9e-03) and `max_dev` (2.5e-02) — the three columns where a threshold crossing turns last-bit noise into an integer change. No single tolerance makes this test pass, which is itself the finding: the continuous metrics are reproducible to 1e-5 and the core-membership-derived ones are not reproducible at all below the level of one residue.

## What a tier-count comparison still cannot say

Unchanged from §5 and worth repeating against the raw counts (tier A 1974 → 2077, tier C 792 → 908): `alone_max`, `max_rmsd`, `min_tm` and `min_core_frac` are extreme order statistics over ~5× more pairs at cap 200, so tiers A and C **must** rise mechanically with no biology in the rise. `F` and `ctx_ratio` are not comparable between caps even for a single protein, because the stratified draw sets the monomer:homo composition of the "alone" group, which is their denominator.

The exact/MC split moved as predicted: 64 proteins left the enumerated branch for sampling, 0 moved the other way (exact 2443 → 2383, MC 309 → 379).

## GPU

Every pair's geometry is computed independently inside a launch, so BUDGET changes only how many are packed per launch — and, as measured above, the last bits of the result. Raising it 6 M → 24 M took SM occupancy from 67 % mean / 96 % median to 88–91 % mean / 99 % median, at 9.1 GiB peak against 2.8 GiB — well inside one 96 GB RTX PRO 6000. The cap-200 sweeps ran 20.4 M pairs in 90 min each at ~3,800 pair/s.

A run that must be bit-reproducible has to pin BUDGET alongside the seed and the cap. All three are now written into `pairs_<tag>.npz` and printed by `cf14_regress.py`, so a comparison cannot silently be made across different batching.

## What it changed

- `cf02_geom.seed_mask` ranks shared residues, with selftest 6 as the regression that would have caught the original.
- Coverage uses the chain's own length.
- `cf14_regress.py` is a standing bit-identity test between any two sweeps, which refuses to run on identical provenance, on tables predating provenance, on a column cf03 writes that it does not compare, or on too few pairs to mean anything.
- `cf10_stability.py` reports stability conditional on being sampled, and checks the pre-registered prediction itself rather than leaving it to be asserted.
- `cf03.sbatch` requires ENTRIES and ACC and echoes their line counts.
