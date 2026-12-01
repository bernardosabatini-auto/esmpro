---
title: "Is the BAG6 complex specific to HSPB1? The reciprocal check across three baits"
date: 2026-12-01
---

# 1. The question

FS_76 produced the one reproducible lithium effect in the whole screen: BAG6, GET4 and UBL4A fall together
at 0.25 mM Mg²⁺ and not at 2.5 mM. Additional text 11 already narrowed that claim once — the complex sits at
the bottom of the HSPB1 bound:free partition, so it is not an enriched HSPB1 partner and no interaction was
claimed. What was left open, and offered at the time, is the reciprocal: **does this complex behave the same
way with a different bait?**

GA_33 is the right experiment, because it has two baits of different character and, unlike GA_22/GA_24, a
pre-IP input to divide by:

- **DNAJA1** ("21A"), a cytosolic Hsp40
- **DNAJB11** ("24"), an ER-lumenal Hsp40

Both added as tagged recombinant protein to lysate, 6 biological replicates per condition, 35/37/43 °C ×
staurosporine 0 or 10 µM.

# 2. Is it an enriched partner of either DNAJ?

Enrichment over the reference input at 35 °C — the campaign targets `GA33_A1_enrich` and `GA33_B11_enrich`,
split-half ceilings 0.990 and 0.993. Percentile is within each bait's own distribution; 100 = most enriched.

| gene | DNAJA1 enrich | pct | DNAJB11 enrich | pct | input level pct |
|---|---:|---:|---:|---:|---:|
| **BAG6** | −1.921 | **8** | −1.728 | **10** | 65 |
| **GET4** | −1.717 | **10** | −1.632 | **11** | 52 |
| **UBL4A** | −1.760 | **10** | −1.065 | **17** | 47 |
| **GET3** | −3.099 | **2** | −2.431 | **5** | 70 |
| DNAJA1 (bait) | +3.164 | 70 | +0.565 | 47 | 71 |
| DNAJB11 (bait) | −1.354 | 14 | +0.550 | 47 | 71 |
| HSPB1 | +1.066 | 57 | +1.652 | 66 | 60 |
| HSPA8 | −1.848 | 9 | −0.638 | 24 | 76 |
| GAPDH | −3.662 | 1 | −3.642 | 1 | 76 |

**No.** Every member is *depleted* relative to input on both baits, between the 2nd and 17th percentile,
despite sitting at the 47th–70th percentile of input abundance. This is the same answer the HSPB1 partition
gave (BAG6 7th–10th, GET4 12th–22nd, UBL4A 11th–12th, GET3 6th–7th). **Three baits, three times the same
result:** the BAG6 complex is carried along below background, not captured.

**The control that did not behave, and why.** DNAJA1 is cleanly enriched in its own pull-down (+3.164)
against DNAJB11 in the same tubes (−1.354), a 4.5 log2 separation in the right direction. But in the
*DNAJB11* pull-down the two baits are indistinguishable (+0.565 vs +0.550, both at the 47th percentile).
That is an artefact of the denominator: the reference input is a single average over ten clean reactions
(`ad08`), and those reactions contained different recombinant baits, so each bait's "input level" is an
average over reactions where it was present and reactions where it was not. Bait rows in this table are
therefore unreliable by construction. Non-bait proteins, which are present in every input equally, are not
affected — so the BAG6-complex rows stand, and the DNAJB11 self-enrichment column should not be used for
anything.

# 3. Is it compartment-selective?

The complex is cytosolic. If it were genuine cytosolic carry-over it should favour the cytosolic bait; if it
is nonspecific background it should not care.

| | DNAJA1 − DNAJB11 enrichment |
|---|---:|
| complex mean (BAG6, GET4, UBL4A, GET3) | **−0.410** |
| proteome mean | −0.036 |
| abundance-matched null, 20,000 draws | −0.074, 95 % [−0.585, +0.478] |
| two-sided *p* | **0.165** |

**No selectivity.** The complex is as present on an ER-lumenal bait as on a cytosolic one, which is the
signature of background rather than compartment-specific association. Per member: BAG6 −0.193, GET4 −0.085,
UBL4A −0.695, GET3 −0.668.

The caveat is that this is an *in vitro* reaction in lysate. Membranes are disrupted and compartment
boundaries no longer confine anything, so "ER-lumenal" is a statement about DNAJB11's provenance, not about
where it can reach. The test is weaker than the same comparison would be in cells, and a null here is less
informative than a positive would have been.

# 4. Does it respond to anything in GA_33?

Joint model, all 12 conditions plus a BR block.

| contrast | BAG6 | GET4 | UBL4A | GET3 |
|---|---:|---:|---:|---:|
| DNAJA1 43 vs 35 °C | +0.430 | +1.441 | +0.811 | +2.631 |
| | *pct 62, z +0.5* | *pct 81, z +1.4* | *pct 71, z +0.8* | *pct 89, z +2.5* |
| DNAJB11 43 vs 35 °C | +0.968 | +1.716 | +1.430 | +2.588 |
| | *pct 73, z +0.9* | *pct 83, z +1.6* | *pct 80, z +1.3* | *pct 89, z +2.4* |
| DNAJA1 37 vs 35 °C | −0.122 | +0.110 | +0.186 | +0.520 |
| DNAJB11 37 vs 35 °C | −0.010 | +0.129 | +0.114 | +0.582 |
| DNAJA1 staurosporine | −0.192 | −0.152 | +0.097 | −0.069 |
| DNAJB11 staurosporine | −0.137 | −0.275 | −0.144 | +0.041 |

Every 43 °C cell above has q < 0.001, **and that is worth nothing**: heat moves 7,026 of 9,032 proteins at
q < 0.05 in the DNAJA1 arm and 7,229 of 9,155 in DNAJB11. On the scale that matters — percentile and z
against the proteome's own spread — only **GET3 is distinctive** (89th percentile, z +2.5 in both baits).
BAG6 itself reaches only the 62nd percentile in DNAJA1, which is unremarkable.

So the honest statement is: the complex drifts up with heat along with most of the proteome, GET3 more than
the rest, and nothing responds to staurosporine. It is **not** a distinctive heat responder.

# 5. What this does to the lithium result

The two findings pull in opposite directions, and that asymmetry is the point.

| | lithium, FS_76 | heat, GA_33 |
|---|---|---|
| BAG6 | among 3 of only **7 of 8,516** proteins that were both monotone in dose and ≥ 0.7 log2 | 62nd–73rd percentile |
| direction | down | up |
| Mg²⁺ dependence | abolished at 10× Mg²⁺ | n/a |
| how many others move | almost none | 7,026 of 9,032 |

In FS_76 this complex was genuinely exceptional. In GA_33 heat it is ordinary. **The lithium response is
specific in a way the heat response is not**, and that survives the reciprocal check.

What the check removes is any remaining reading in which HSPB1 matters. The complex is not captured by
HSPB1, not by DNAJA1 and not by DNAJB11 — it is below background on all three — so the bait is almost
certainly incidental to the lithium effect. The most defensible statement is now:

> Lithium reduces the recovery of the BAG6/GET4/UBL4A complex from lysate, Mg²⁺-competitively, in a
> chaperone pull-down. Nothing in these data makes that an HSPB1 phenomenon.

# 6. What this cannot settle, and the experiment that would

GA_33 has no lithium arm, so this is not a replication of the lithium effect in another bait. It tests
partnership and generic responsiveness only, and answers both negatively.

**The decisive experiment is one lithium series with a DNAJ bait** — DNAJA1 is the natural choice, cytosolic
and already in hand — at 0.25 and 2.5 mM Mg²⁺, reading out BAG6, GET4, UBL4A and GET3. The prediction, if
the reading above is right, is that lithium moves the complex there too and by a similar amount. If it does
not, the effect really is bait-dependent and the HSPB1 reading comes back.

Worth adding to that design, cheaply: keep the supernatant. Every statement in this document is about what
came off the beads, and a complex that is *depleted* relative to input is exactly the case where the
unbound pool tells you whether lithium changed binding or changed the lysate.

# 7. Reproducing

```
sbatch slurm/cm31.sbatch        # code/cm31_bag6_reciprocal.py -> data/campaign/cm31_bag6.json
```

Job 65267565. Enrichment from the campaign targets `GA33_A1_enrich` / `GA33_B11_enrich`; GA_33 contrasts
from the joint model with a BR block; the compartment null is 20,000 draws matched on input-abundance decile.
