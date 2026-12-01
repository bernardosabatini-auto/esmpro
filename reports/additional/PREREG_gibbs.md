---
title: "Pre-registration: does conformational-ensemble information add anything to the pull-down models?"
date: 2026-12-01
---

# Pre-registration: conformational ensembles and the pull-down campaign

Written **before** any number from `cm30`/`cm30b` existed, and before Gibbs weights exist at all. The point
of the document is that the threshold cannot be chosen after seeing the result.

## 1. What prompted it

Gibbs (Verma et al. 2026, OpenProtein.AI) predicts all-atom conformational ensembles from a sequence, a
reference structure and a temperature, and reports MD-replicate parity on ATLAS. The claim that matters here
is not the ensembles but the **representations**: a supervised head on frozen Gibbs features reaches
Spearman 0.83 on MGnify $\Delta G$ against **0.80 for PoET-2 and 0.79 for ESM2**, and it wins on CAFA5 GO
terms. That is a direct claim that ensemble-derived features carry information sequence embeddings lack.

The campaign's standing result points the other way. From the campaign report:

> The largest residual correlation of **any** structural feature with **any** target is 0.092.

and on the 11 IP fold changes, sequence alone 0.2053, + structural features 0.2068, + mask pooling 0.2078.

But the report also states the exact limit of that claim:

> nothing these **summary statistics** extract from a predicted single-chain, unbound, unmodified structure
> is missing from the embedding.

`cm13` computed about 30 hand-designed numbers. Gibbs offers a *learned* representation. Those are different
claims, and the campaign has only refuted the first.

## 2. The cheap half of the question, which can be answered now

Gibbs weights are not released ("Code and data are in preparation and will be released on publication").
Before committing GPU-hours to a model that may never ship, split the hypothesis:

| | claim | testable today? |
|---|---|---|
| (a) | hand-crafted static structure adds nothing | **answered, no** (cm13/cm14) |
| (b) | a *learned* static structural representation adds nothing | **yes** — `cm30` |
| (c) | a learned *ensemble* representation adds nothing | only with Gibbs weights |

(b) is the gate. ProteinMPNN's encoder is a learned, purely geometric representation: its `forward`
initialises `h_V` to zeros and feeds only edge features, so residue identity enters at the decoder and never
at the encoder. The block therefore **cannot launder sequence information** the ESMC-6B embedding already
holds — the usual confound in this comparison. `augment_eps` is forced to 0 so the representation is
deterministic, despite the shipped weights having been trained with 0.2 A coordinate noise.

## 3. The decision rule, fixed in advance

**The learned-structure block counts as adding something iff the mean gain in $R^2$/ceiling over the 11 IP
fold changes is $\ge +0.02$ AND the paired cluster-bootstrap CI on that gain excludes 0.**

Calibration for the bar:

| reference quantity | gain in $R^2$/ceiling |
|---|---:|
| hand-crafted structure (`cm13`) | +0.0015 |
| mask pooling (`cm15`) | +0.0025 |
| complex-mate term (`cm12`) | +0.10 (0.31 $\rightarrow$ 0.41) |
| **this threshold** | **+0.02** |

So the bar is about 13x hand-crafted structure and about a fifth of the complex effect. It is deliberately
above the noise floor of the bootstrap and deliberately below anything that would be exciting, because the
question is "is this worth 100 more GPU-hours", not "is this a discovery".

Folds, ceilings, the out-of-fold sequence predictions and the bootstrap are **unchanged from `cm14`** — same
MMseqs2 30 % clusters, same held-out blocks, same paired cluster bootstrap over 400 draws. Nothing about the
evaluation was retuned for the new block.

## 4. What each outcome licenses

**PASS.** A learned structural representation carries signal the embedding lacks. Claim (c) becomes worth
testing, and the Gibbs run is justified when weights appear: ~7,184 proteins at a median 524 residues,
estimated ~100-150 GPU-hours on RTX. The harness is already written.

**FAIL.** Static learned structure adds nothing either. The surviving Gibbs hypothesis narrows to
"conformational *ensembles* specifically, beyond any static geometry". That is a much weaker prior, and on it
the Gibbs run is **not** justified — the expected gain does not cover the cost, on a model whose own margin
over ESM2 on its best task is +0.04 Spearman.

Either way the result is written up. A pre-registered negative is the point of running it.

## 5. If Gibbs weights do appear

- **Trigger:** weights released under a licence permitting local use. Not the hosted API — an API-only
  evaluation cannot be held out properly and cannot be re-run.
- **Test:** Gibbs ensemble representations vs ESMC-6B on the 33 campaign targets, cluster-grouped folds,
  $R^2$ over the split-half ceiling, cluster-bootstrap CIs. Same harness as `cm30b`.
- **Same threshold: +0.02.** It does not get renegotiated because the model is more fashionable.
- **Cost cap:** 150 GPU-hours on `kempner_rtx`; abort if AlphaFold reference coverage falls below 90 % of
  the 11,570.

## 6. What this does not license, and why

**Do not use Gibbs's temperature conditioning to predict the GA_33 heat response.** It is the obvious move
and it is already closed. Measured melting temperature — a direct experimental observation of the quantity
Gibbs would predict — explains about **1 %** of the 43 vs 35 °C response (additional texts 7 and 9). The
reason is in additional text 10:

> Between 35 and 43 °C every protein melting above about 45 °C is native-dominant, and in that regime the
> response reports $\Delta H$ and is *independent of* $T_m$. This is a property of the experimental design,
> not of measurement quality, and no amount of replication or MS time will recover it.

A predicted $T_m$ is a noisier proxy for a measured $T_m$ that is already unidentifiable in this temperature
window. A better model of an unobservable quantity is still unobservable.

**Do not plan an ESM-side Gibbs benchmark.** `data/phase1_dataset` and `data/ensembles` were deleted on
2026-11-20, and the `structures.tar.gz` rebuild path went with them
(`docs/DELETED_ESM_PROAE_DATA.md`).

## 7. Reproducing

```
sbatch slurm/cm30.sbatch                              # ProteinMPNN encoder states -> data/campaign/mpnn_emb.npz
python code/cm30b_mpnn_test.py                        # the test; prints PASS/FAIL against the threshold above
```

`code/cm30b_mpnn_test.py` carries the threshold as a module constant `THRESH = 0.02` with a "do not edit"
comment, so the pre-registration travels with the code rather than only with this document.

---

# 8. Outcome, recorded 2026-12-01

Run and resolved the same day the threshold was fixed. Jobs 65264150 (embedding) and 65264792 (test).

| | value |
|---|---:|
| coverage | 11,508 / 11,570 = 99.5 % (floor was 90 %) |
| sequence alone, 11 IP fold changes | 0.2061 |
| + ProteinMPNN block | 0.2027 |
| mean gain | **−0.0033**, cluster-bootstrap CI [−0.0038, −0.0024] |
| threshold | +0.020 |
| largest abs Spearman, any of 256 dims vs any residual | 0.055 (`cm13` hand-crafted: 0.092) |

**Verdict: FAIL.** The gain is negative, and the block is slightly worse than the hand-crafted one despite
recovering `frac_buried` at ρ 0.96. Full write-up and the self-criticism — in particular that ProteinMPNN's
inverse-folding objective selects for exactly the redundancy with sequence that this test is about — are in
`additional_text_13`.

**Consequence, per §4: the Gibbs run is not justified.** No GPU-hours are reserved. §5 stands unchanged if
weights are ever released: same harness, same folds, same +0.02.
