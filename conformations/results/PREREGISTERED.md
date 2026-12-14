# Written before the cap-200 catalogue existed

Raising the chain cap is expected to make tier B more reproducible. That expectation is cheap to satisfy
by accident: at NMAX=200, 41,371 of 41,844 analysable accessions (98.9 %) are below the cap and therefore
**deterministic by construction**, so any statistic computed over all accessions is ~99 % dilution and
will look excellent whatever happens. These are the statements fixed in advance so that the result can
fail.

Fixed at commit `be06f67`, before the first cap-200 run returned.

## 1. The decision rule

Adopt NMAX=200 as the catalogue only if **both** hold:

- the free regression test passes (§3), and
- tier-B reproducibility **conditional on being capped** improves on the cap-40 conditional figure.

The *global* core/union figure is reported but is not the criterion, because it is almost entirely
determined by accessions that cannot move.

## 2. The baseline it has to beat

Measured from the three committed cap-40 seed runs. "Capped-only" counts just the 3,084 accessions with
more than 40 chains — the only ones whose inputs differ between seeds.

| tier | counts across seeds | global core/union | **capped-only core/union** |
|---|---|--:|--:|
| A isolation | 1978 / 1979 / 1973 | 1900/2057 = 92.4 % | 441/598 = **73.7 %** |
| B context | 62 / 60 / 51 | 45/71 = 63.4 % | 18/44 = **40.9 %** |
| B\* untested | 1343 / 1350 / 1350 | 1318/1379 = 95.6 % | 117/178 = **65.7 %** |
| C foldswitch | 795 / 786 / 796 | 724/866 = 83.6 % | 203/345 = **58.8 %** |

At cap 200 the conditional figure is computed over the **473** accessions still above the cap.

## 3. The free regression test, and it is a stopping condition

For an accession with **≤ 40 chains**, `stratified_cap` returns every chain at either cap, so its inputs
are bit-identical in the two catalogues. Therefore every per-pair number — rmsd, tm, core_frac — must be
identical between the cap-40 and cap-200 runs for those accessions.

If it is not, the cap is not the only thing that moved, and the comparison stops until that is explained.

(This test holds only between two runs of the *same* geometry code. A deliberate change to cf02 or to the
pair filters breaks it by design, and such a change is measured separately, against its own baseline.)

## 4. The prediction

At cap 40, **every one of the 386 tier movers had more than 40 chains**, and no accession at or below the
cap moved in any tier. 21 of the 26 tier-B movers have ≤ 200 chains, so at NMAX=200 they become
deterministic; 5 remain capped (269, 277, 317, 508 and 1,487 chains).

> **Prediction: every tier mover at NMAX=200 has more than 200 chains.**

A mover at or below 200 chains falsifies the "the chain draw is the whole story" account. The two
candidate explanations in that case are Benjamini–Hochberg coupling — which moved nothing at cap 40, since
core and union were exactly equal there for sub-cap accessions — and a bug. Either would have to be found
before any cap-200 number is reported.

## 5. What a tier-count comparison cannot say

Tier counts are **not** comparable between caps, and the direction of the incomparability is known in
advance:

- `alone_max`, `max_rmsd`, `min_tm` and `min_core_frac` are extreme order statistics over ~5× more pairs
  at cap 200, so **tiers A and C must rise mechanically**, with no biology in the rise.
- `n_conformers`, `n_multi_conformers` and `n_repl_conformers` can only get easier to satisfy with more
  depositions, and complete-linkage clustering is not monotone under adding points.
- `between_mean`, `F` and `p` change only in precision, which is why tier B is the one tier whose count is
  worth looking at — but even there the BH family changes size and membership, so every `q`, the realised
  cutoff and `context_testable` move for proteins whose own data did not change.
- `F` and `ctx_ratio` are **not comparable between caps even for one protein**: the stratified draw sets
  the monomer:homo composition inside the "alone" group, which is the denominator both quantities are
  measured against.

So the comparison is reported as a per-accession set comparison — core, union, gained, lost — **split into
the ≤ 40-chain accessions (identical inputs; any movement there is pure BH coupling) and the > 40-chain
ones (genuinely different inputs)**. Two interpretable numbers instead of one confounded one.

## 6. Known in advance to shift, and reported rather than discovered

- **The exact/MC split moves against us.** More depositions per side means a larger assignment space, so
  some proteins leave the enumerated branch for sampling: replaying the draw gives exact 467 → 417 and MC
  517 → 567 among the deep accessions. `EXACT_MAX` stays at 5,000 for this comparison so the branch rule
  is held fixed; the crosstab is reported beside the counts.
- **The cap biases label composition, and 200 is ~8× less biased than 40.** Mean |bound fraction −
  population| is 0.034 at cap 40 and 0.004 at cap 200; shifts above 0.2 occur in 160 accessions at 40 and
  19 at 200. Within the "alone" group, the monomer fraction departs from the population by more than 0.25
  in 71 deep accessions at cap 40 and 6 at cap 200.
