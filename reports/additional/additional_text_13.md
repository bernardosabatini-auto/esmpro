---
title: "Does a learned structural representation explain anything the sequence model misses?"
subtitle: "A pre-registered gate on the conformational-ensemble question"
date: 2026-12-01
---

# 1. The question, and why it came up now

The campaign established that AlphaFold structure adds nothing to the sequence model: the largest residual
correlation of any structural feature with any target is 0.092, and the whole block moves R²/ceiling on the
11 IP fold changes from 0.2053 to 0.2068. The campaign report also states the limit of that claim precisely:

> nothing these **summary statistics** extract from a predicted single-chain, unbound, unmodified structure
> is missing from the embedding.

`cm13` computed about thirty hand-designed numbers — burial, ion pairs, charge patches, Debye-Hückel
screening, hydrophobic patches, pLDDT-based order. That is not the same as asking whether a *learned*
structural representation adds anything.

The distinction became worth money because of Gibbs (Verma et al. 2026, OpenProtein.AI), which predicts
all-atom conformational ensembles and claims that representations derived from them beat protein-language-model
embeddings: Spearman 0.83 on MGnify ΔG against 0.80 for PoET-2 and 0.79 for ESM2, plus the best CAFA5 GO-term
AUPRs at under 30 % identity. Gibbs weights are not released — "Code and data are in preparation and will be
released on publication" — so the real question was whether to reserve roughly 100 GPU-hours against the
possibility that they are.

Rather than guess, the hypothesis was split:

| | claim | testable today? |
|---|---|---|
| (a) | hand-crafted static structure adds nothing | **answered, no** (`cm13`/`cm14`) |
| (b) | a *learned* static structural representation adds nothing | **yes** — this document |
| (c) | a learned *ensemble* representation adds nothing | only with Gibbs weights |

(b) is the gate, and it costs a few GPU-minutes. The threshold was fixed before any number existed
(`reports/additional/PREREG_gibbs.md`).

# 2. The probe

ProteinMPNN's encoder: three message-passing layers over the backbone k-nearest-neighbour graph (k = 48),
1.66 M parameters, trained on the PDB for inverse folding. Two properties make it a clean probe here.

**It never sees the sequence.** `ProteinMPNN.forward` initialises the node states `h_V` to zeros and feeds
only edge features `W_e(E)`; residue identity enters later, at the decoder, through `W_s`. So the block
cannot launder sequence information the ESMC-6B embedding already holds — which is the standing confound in
every structure-versus-sequence comparison in this project, since an AlphaFold model is itself predicted from
sequence.

**It is forced to be deterministic.** The shipped weights were trained with 0.2 Å coordinate noise
(`augment_eps`). Inference sets it to 0, or the representation would be stochastic and the comparison
irreproducible.

Per-residue states are pooled to 128 means + 128 standard deviations = 256 dimensions per protein. Coverage:
**11,508 of 11,570 campaign proteins (99.5 %)**, 0 unparseable, 209 s on one RTX card.

# 3. Guards

The project's base rate is that a surprising result is a broken measurement, so the block was checked before
it was used.

| guard | result |
|---|---|
| **Batch-composition invariance.** The same 200 proteins encoded in a 200-protein run and in the full 11,508-protein run, so they fall in different batches with different padding | max abs difference **0.000e+00** — bit-identical |
| **Not degenerate.** Per-dimension spread across proteins | sd 0.013 to 0.268 |
| **Encodes real geometry** (the known-good-input test). Best abs Spearman of any of the 256 dims against the `cm13` features | `frac_buried` **0.960**, `plddt_mean` 0.916, `helix_frac` 0.886, `sheet_frac` 0.829, `rg_ratio` 0.821, `contact_order` 0.624 |

The third guard is the one that matters. The block demonstrably contains the structural information `cm13`
hand-coded, and recovers it better than most hand-coded features recover each other. Whatever the downstream
result is, it is not that the block is empty.

# 4. Result

Cross-fitted ridge of the out-of-fold sequence-model residual on the 256-dimensional block, alpha chosen
inside the training folds only. Folds, ceilings, out-of-fold predictions and the 400-draw paired cluster
bootstrap are **unchanged from `cm14`**; nothing in the evaluation was retuned for the new block.

| | R²/ceiling, mean over the 11 IP fold changes |
|---|---:|
| sequence alone | 0.2061 |
| + ProteinMPNN block | **0.2027** |
| mean gain | **−0.0033**, cluster-bootstrap CI [−0.0038, −0.0024] |
| pre-registered threshold | +0.020 |

**Verdict: FAIL**, and not marginally — the gain is on the wrong side of zero, by about six times the
bootstrap's own width.

Across all 33 targets the gain is negative for every one, ranging from −0.0002 (`GA33_input`,
`FS76_ip_base`) to −0.0066 (`GA22_part_salt120`). The largest absolute Spearman of **any** of the 256
dimensions with **any** target's residual is **0.055** — below `cm13`'s hand-crafted 0.092.

# 5. Reading

**The residual has no static-structure component, learned or hand-made.** The block contains the geometry
(guard 3); the residual simply does not want it. Adding 256 uninformative standardised dimensions to a
cross-fitted ridge costs a little accuracy even with alpha tuned on the training folds, which is exactly what
a small, uniformly negative gain looks like. The honest reading is "zero, with a variance penalty", not
"actively harmful".

**It is slightly worse than the hand-crafted block, which is informative.** `cm13`'s thirty numbers reach a
residual correlation of 0.092; 256 learned dimensions reach 0.055. A learned representation that recovers
`frac_buried` at ρ 0.96 extracts *less* residual signal than a feature list that includes `frac_buried`
directly. That is what it looks like when the target has nothing to give: the hand-crafted features' slightly
higher number is noise over thirty tries rather than signal, and the learned block's lower number over 256
tries is the same noise, better averaged.

# 6. What is wrong with this test

**The objective is the problem.** ProteinMPNN's encoder is trained so that a decoder can predict residue
identity from it. Information present in the structure that does *not* help predict sequence is, to a first
approximation, exactly what that training discards. The comparison is against ESMC-6B, which encodes
sequence. So this probe is close to the **worst case** for the hypothesis it tests: a learned structural
representation selected for redundancy with sequence, asked whether it adds to a sequence model.

This is a real weakening and it should be read as one. The result licenses "a learned structural
representation *trained for inverse folding* adds nothing here", which is narrower than the claim the
pre-registration named.

What keeps it useful is the bracket. Two structural representations of quite different character — thirty
hand-designed descriptors with no learned objective at all, and 256 dimensions learned for inverse folding —
both land at approximately zero against the same residual, with the same folds and the same bootstrap. A
third representation could still differ, but it would have to differ from both.

**Mean-and-sd pooling is crude.** A per-residue representation collapsed to two moments loses local detail,
and the proteins are similar under it: mean pairwise correlation 0.963 across 400 proteins, with 18 % of
pairs above 0.99. Pooling over `cm15`'s structural masks instead would be fairer. It is also unlikely to
rescue anything, since `cm15` applied exactly that treatment to the ESMC states and gained +0.0025.

**It says nothing about complexes.** The standing result is that the residual is largely a property of the
complex and of the lysate, not of the isolated chain. Every representation tested here, including this one,
is of a single unbound chain. That is the known gap and this does not address it.

# 7. What it licenses about Gibbs

Claim (c) — that a learned *ensemble* representation adds something beyond any static geometry — survives,
because this test cannot reach it. But the prior on it is now lower, and the decision follows:

**Do not reserve GPU-hours against Gibbs speculatively.** The model's own best margin over a PLM is +0.04
Spearman on the stability task it was built for, static structure adds ≈0 here in two independent
representations, and the weights do not exist to download. If they are released under a licence permitting
local use, the harness in `cm30b_mpnn_test.py` runs the same test on the same folds at the same +0.02
threshold, which does not get renegotiated.

The pre-registration also records what *not* to do, and that is unchanged: Gibbs's temperature conditioning
must not be pointed at the GA_33 heat response. Measured melting temperature explains about 1 % of the
43 vs 35 °C response, and additional text 10 gives the reason — between 35 and 43 °C every protein melting
above about 45 °C is native-dominant, so the response reports ΔH and is independent of *T*m. A predicted
*T*m is a noisier proxy for a measured one that is already unidentifiable in this window.

# 8. Reproducing

```
sbatch slurm/cm30.sbatch         # ProteinMPNN encoder states -> data/campaign/mpnn_emb.npz   (209 s, 1 RTX)
sbatch slurm/cm30b.sbatch        # the test; prints PASS/FAIL against the pre-registered threshold
```

`code/cm30b_mpnn_test.py` carries the threshold as `THRESH = 0.02` with a "do not edit" comment, so the
pre-registration travels with the code. Jobs 65264150 (embedding) and 65264792 (test); results in
`data/campaign/cm30_mpnn.json`.
