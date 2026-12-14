# catalogue_rebuild — the rebuilt cap-40 catalogue, its X-ray control, and what it recovers

**Runs** `cf04` 2310565 (selection + X-ray control + benchmark + figures), `cf09` 2314141 (CoDNaS) and 2314247 (apo/holo), all kempner_cpu, no GPU. Catalogue `results/accessions_cap40fix_full.tsv.gz`, benchmark `results/conf_cap40fix_*.csv`, figures `conformations/figures/*_cap40fix.png`. Code at `9d76bb0`. Geometry: the corrected kernel and coverage denominator of `chain_cap.md`; label controls in `context_labels.md`.

This is the catalogue the other two reports recommend as the committed one: cap 40, both measurement fixes, all species.

## The catalogue

37,897 accessions analysed from 4,151,282 pairs (1,120,638 dropped: 791,902 on resolution, 202,678 on coverage, 126,058 on mismatch). Context test run on 2,752; 579 at p ≤ 0.05 against 138 expected; q ≤ 0.05 in 221; realised BH cutoff p ≤ 0.004.

| tier | n | what it is |
|---|--:|---|
| A isolation | 1,974 | spread not attributable to context |
| B context | 63 | spread explained by binding context, test attained |
| B\* untested | 1,310 | large context difference, no test attainable |
| C foldswitch | 792 (**463 clean**) | large change, context does not explain it |

Per `context_labels.md`, tier C should be quoted as the 463 clean members, and tier B as two axes — 63 under the partner label, 33 under the ligand label, overlapping in 4.

## The X-ray-only control corroborates the tier-C contamination

Restricting to X-ray structures (350,418 of 734,093 chains, 1,734,912 pairs) removes the cryo-EM/bound confound:

| | all methods | X-ray only |
|---|--:|--:|
| accessions analysed | 37,897 | 25,103 |
| tested | 2,752 | 1,882 |
| p ≤ 0.05 (expected) | 579 (138) | 386 (94) |
| q ≤ 0.05 | 221 | 138 |
| tier A | 1,974 | 1,544 |
| tier B | 63 | 28 |
| **tier C** | **792** | **237** |

Tier B survives at a similar rate relative to what is testable (28/1,882 against 63/2,752), so the context result is not an artefact of cryo-EM structures being preferentially bound. **Tier C collapses by 70 %, far more than the 33 % drop in accessions analysed** — which is the independent confirmation of the contamination finding: the members that disappear are disproportionately the large nucleic-acid assemblies that only cryo-EM solves.

## What the catalogue recovers from external benchmarks

Two reference sets of proteins known to adopt more than one conformation. Neither was used to build anything.

| | CoDNaS | apo/holo (Saldaño) |
|---|--:|--:|
| reference pairs | 77 | 90 |
| both entries parsed | 71 | 88 |
| both states on one accession | 69 | 86 |
| accession analysed here | 67 | 73 |
| **recovered in a scored tier** | **28 (41 %)** | **20 (27 %)** |
| additionally marked tier B\* | 8 | 1 |
| median max_rmsd of in-scope targets | 6.68 Å | **1.96 Å** |

The dominant miss reason differs between the two sets, and that is the result rather than a caveat:

- **apo/holo misses are mostly real smallness.** 37 of the misses are "largest difference anywhere in the accession is below 2 Å", and the median in-scope target moves 1.96 Å — half the set does not clear the catalogue's threshold because the motion genuinely is not large. Only 36 of 73 reach 2 Å anywhere.
- **CoDNaS misses are mostly the replication requirement.** 18 are "second conformer appears in only one PDB deposition" and 10 are below 2 Å. The median in-scope target moves 6.68 Å and 57 of 67 reach 2 Å, so the motion is there; what is missing is a second, independent deposition showing it.

That second category is a deliberate design choice, not a failure: a conformer seen in one deposition is one specimen, one refinement and one lab, and the catalogue declines to call that a conformational state. The cost of that choice is now quantified — it is the single largest source of CoDNaS misses.

Recovery of 41 % and 27 % should be read against what these benchmarks are: curated lists of proteins with *any* detectable conformational difference, including sub-ångström ones. The catalogue asks a stricter question.

## Figures

`conformations/figures/*_cap40fix.png`: context vs intrinsic flexibility, the method confound, hinge vs refold, the RMSD distribution, and power vs effect size.

## What it changed

- `cf09_recovery.py` now exits if `--partner` names a column the reference CSV does not have. It previously fell back to no partner at all, which produced "both entries parsed: 0", every pair a miss, and exit 0 — a mistyped column name presenting as a total recovery failure. `apo.csv` calls the second state `holo`; `codnas.csv` calls it `other`.
- The rebuilt catalogue, X-ray control, benchmark CSVs and figures are all written under the `cap40fix` label, leaving the pre-fix `allspecies` artefacts untouched for comparison.
