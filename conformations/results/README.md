# Conformational catalogue and benchmark (cf, December 2026)

**In git on purpose.** `data/` is gitignored, and that is how `data/ensembles/` — the apo/holo and
fold-switch splits behind every number in `reports/generative_benchmarks.md` — was lost on 2026-11-20 with
no copy in history. A benchmark set is a few hundred KB and outlives any model, so it lives here instead.

Built by `code/cf01`–`cf07` from SIFTS + **221,842 RCSB biological assemblies**, covering **4,227 organisms**.
Method, validation, confound controls and caveats: `reports/additional/additional_text_15.md`.

**Every comparison is between two structures of the same UniProt accession**, so within one species, with
the residue correspondence given by SIFTS. There is no alignment and no cross-species superposition
anywhere. The `organism` column partitions results; it never joins two rows.

## Files

| file | rows | what it is |
|---|--:|---|
| `accessions_allspecies.tsv.gz` | 38,107 | **the primary product** — per-protein catalogue, every protein tested, not just the hits |
| `accessions_allspecies_xray.tsv.gz` | 25,236 | the same, X-ray chains only (the cryo-EM control) |
| `accessions_allspecies_contact.tsv.gz` | 38,107 | the same, with "bound" defined by the chain's **own contacts** instead of the assembly's composition |
| `accessions_allspecies_s1/_s2.tsv.gz` | 38,104 / 38,107 | the same, with the 40-chain sample re-drawn under two other seeds (the stability measurement) |
| `recovery_codnas.tsv`, `recovery_apo.tsv` | 77 / 90 | per-target: what this catalogue does and does not recover from the two reference sets it replaces |
| `stability_chain_draw.tsv`, `stability_null_draw.tsv` | 386 / 3 | every protein whose tier membership depends on a seed, and which seed |
| `species_allspecies.tsv` | 4,227 | per-organism tier counts |
| `conf_allspecies_isolation.csv` | 1,008 | ≥ 2 Å between two *unbound* structures |
| `conf_allspecies_foldswitch.csv` | 452 | TM ≤ 0.70 between two conformers |
| `conf_allspecies_context.csv` | 33 | the protein's conformation tracks what it is bound to |
| `conf_allspecies_context_untested.csv` | 669 | **a large unbound-vs-bound difference that no test can resolve** — read the section below before using it |
| `conf_allspecies_all.csv` | 1,493 | the three *scored* tiers concatenated |
| `conf_allspecies_all_with_untested.csv` | 2,162 | the above plus the untested tier; filter on `evidence` |
| `accessions_human.tsv.gz` | 6,174 | the human rows of the catalogue (`taxid == 9606`) |
| `accessions_human_xray.tsv.gz` | 4,303 | human rows of the X-ray control |
| `conf_benchmark_{isolation,foldswitch,context}.csv` | 291 / 148 / 13 | human-only benchmark, 452 scored targets |
| `conf_benchmark_context_untested.csv` | 170 | the untested tier, human only |

Catalogue totals: **1,978** tier A, **62** tier B, **795** tier C — **2,545** proteins in at least one
scored tier — plus **1,343** carrying an untested tier-B\* difference. Human: 652 / 29 / 376 / 261 for A / B / B\* / C. **525 of 4,227 organisms** have at
least one scored hit; 333 have at least one tier-B\* row.

**Quote the stable core, not the count.** Re-drawing the 40-chain sample under two further seeds gives
62 / 60 / 51 tier-B hits: **45 proteins are in all three draws and 71 in at least one**, so tier B is 63 %
reproducible across a reseeded draw (tier A 92 %, tier B\* 96 %, tier C 84 %). The p-value itself is no
longer the unstable part — re-seeding only the permutation null moves 2 proteins, both of them among the
11 % whose assignment space is too large to enumerate.

The human benchmark is rebuilt with the species filter applied **before** 30 % clustering, so it is not the
same set as the human rows of `conf_allspecies_*`: clustering spans species, and a human target can lose its
cluster to a homologue from another organism.

## Schema

`name`, `other` and `seqres` are the three columns `code/gate22_build_ensembles.py` reads (use
`partner_col="other"`, as for the CoDNaS set). `name` and `other` are `pdbid.chain` for state A and state B.
Everything else is annotation gate22 ignores:

`accession`, `organism`, `taxid`, `tier`, **`evidence`** (`tested` / `threshold` / `untested`),
`ctx_A`/`ctx_B` (monomer / homo / hetero), `partners_A`/`partners_B` (UniProt accessions of the other
chains in the assembly), `lig_A`/`lig_B`, `res_A`/`res_B`, `expt_A`/`expt_B`, `rmsd`, `tm`, `core_frac`,
`core_rmsd`, `n_shared`, `F`, `p`, **`p_mode`** (`exact` / `mc`), `p_floor`, `p_over_floor`,
`why_untested`, `n_entries_alone`/`n_entries_bound`, `n_block_assign`,
`within_alone_mean`/`within_bound_mean`, `ctx_ratio`, `suggestive`, `same_study`, `len_gap`, `p_method`,
`frac_em_alone`/`frac_em_bound`, `n_chains`, `n_studies`, `cluster`.

The catalogue carries three more: **`ctx_label`** (which definition of "bound" the run used),
**`n_mixed_entries`** (depositions carrying both labels at once — always 0 under the assembly label) and
**`within_deposition`** (the protein reaches the bar only through a within-deposition contrast).

The partner annotation is what neither CoDNaS nor the apo/holo set carries, and it is the reason this set
exists.

## Read the caveats before using the context tier

Cryo-EM is 50.6 % of all chains and 78.3 % of cryo-EM chains are in complexes, against 32.1 % of X-ray
chains — so "bound" is partly confounded with "imaged by cryo-EM". On X-ray structures alone, **25 of the
62 context hits survive**, 26 become untestable, **7 are tested and fail** and 4 leave the table entirely.
The catalogue carries `F_method`, `p_method`, `frac_em_bound` and `frac_em_alone` per protein so this can
be checked per row; 43 of the 62 have F(context) > F(method). Note the X-ray run is its **own family of
tests** with its own BH cutoff (p ≤ 0.0036 against p ≤ 0.0040), so `context_testable` is not directly
comparable between a run and its control.

The context p-value permutes **depositions**, not chains, because chains from one PDB entry are not
independent observations, and tier B requires at least two depositions on each side. The cost is
resolution: with E depositions split e / E−e there are only C(E, e) distinct label assignments, so p
cannot fall below `p_floor` — 1/C(E, e), or 2/C(E, e) for a balanced split, where an assignment and its
complement give the same pseudo-F. Tier B needs q ≤ 0.05 across the family, and the realised BH cutoff is
**p ≤ 0.0040, not 0.05**; `context_testable` compares `p_floor` against that. **Only 599 of the 2,759
proteins that returned a p-value could ever have reached the bar** (2,160 have too few depositions, 2,246
too few chains). For the rest, a non-significant result means the test could not run, not that there is
no effect.

Where that space is small enough to write down — **2,450 of the 2,759, under 5,000 assignments** — it is
**enumerated rather than sampled**, so the p-value is exact and carries no seed: `p_mode = exact`. 1,300
of those sit exactly at their own floor, meaning the true labelling gives the highest pseudo-F of every
labelling the design admits. The remaining 309 draw 5,000 random assignments and are clamped at their
floor, and their `p_floor` is the *attainable* floor, `max(sym/C, 1/(nperm+1))`, not the combinatorial one.

## Two definitions of "bound", and the GroEL problem

`accessions_allspecies_contact.tsv.gz` relabels every chain from **its own contacts** — ≥ 3 residue pairs
within 5 Å — instead of from what else is in the file. 94.3 % of chains keep their label; **10,618 chains
the assembly calls bound touch no partner at all**, and 11,519 called alone do touch one. GroEL in `1aon`
is the clean case: chains A–G contact GroES and come out `hetero`, chains H–N are the uncapped trans ring
and come out `homo`.

This buys a contrast the assembly label cannot express. 462 proteins now have a deposition carrying both
labels at once (209 have two or more), where the comparison is within one specimen, one refinement and one
lab — no construct, temperature or method difference in it. The permutation respects that: pure
depositions are exchanged with each other, and a mixed deposition has its chains permuted **within** it.
Tier B goes 62 → 67 (53 shared, 14 gained, 9 lost) and tier A 1,978 → 1,941; tier C is identical by
construction, since it never reads the label. **No tier-B hit rests on a within-deposition contrast
alone** — `within_deposition` is false for all 67 — so the new contrast adds evidence without yet
carrying a result on its own.

## Tier B\* — the untested tier, and what it is not

**`tierBstar_untested` / `evidence = untested` / tier name `context_untested`.** 1,343 proteins with a
≥ 2 Å mean unbound-vs-bound difference that no permutation test could resolve at any effect size. 1,075
of them are in no scored tier, so they would otherwise be absent from the catalogue's results entirely.
They are kept because a censored test is not a null result: one apo deposition and one holo deposition
20 Å apart return p = 1.0 by construction, and dropping them hides the most striking rows in the table.

They are **excluded from the headline count and from `conf_*_all.csv`**, and every row carries
`evidence = untested` as a machine-readable column, because there are an order of magnitude more of them
than there are tested context hits. Most of them *do* carry a p-value — it simply cannot fall low enough —
so a blank `p` is not the mark and must not be used as one.

**The control tier B has and this tier does not.** Tier B separates "the shape tracks the partner" from
"this protein is floppy" via the PERMANOVA's between/within decomposition. An untested row has no such
test, so the comparison travels with it explicitly as `within_alone_mean`, `within_bound_mean` and
`ctx_ratio`. Those within-group means count **only pairs from different depositions** (two chains of one
entry share a specimen and a refinement, and NCS-constrained copies sit 0.0007 Å apart), and the
denominator is floored at 0.25 Å (two depositions can repeat identical coordinates exactly). Read them:

- **304 rows have `ctx_ratio` < 1** — the spread within one label is as large as the context effect they
  would be claiming. These are mobile proteins, not switches.
- **310 have `no_within_control` set** — no two chains from different depositions on either side, so
  there is no yardstick at all.
- **520 are flagged `context_suggestive`** (`ctx_ratio` ≥ 1.5, a real rigid core, and the underpowered
  test at its own floor). On proteins the test actively calls null, a ratio of 1.5 is exceeded about 2 %
  of the time; that is the calibration, not a guess.
- **33 have `min_core_frac` < 0.2** — the superposition found no rigid core, so the RMSD is a failed
  comparison rather than a motion.

Confounds a one-against-one comparison cannot exclude travel with each shipped row too: `same_study`,
`len_gap`, `res_A`/`res_B`, `expt_A`/`expt_B`, `frac_em_*` and `p_method`. 982 of the 1,343 rest on a
single deposition on one side and 429 on a single study.

Two more things to know before quoting a number:

- **Tier membership depends on the chain draw, and tier B depends on it a lot.** At most 40 chains per
  accession are used, drawn stratified across context labels and seeded per accession, so a run is
  reproducible — but it is not sampling-free. Measured over three seeds: tier A 92 % of the union is in
  every draw, tier B\* 96 %, tier C 84 %, **tier B only 63 %** (45 of 71; counts 62 / 60 / 51). Of the 26
  tier-B movers, 19 flip on `q ≤ 0.05`, 7 on the two-independent-studies rule and 6 on the 2 Å threshold.
  `stability_chain_draw.tsv` names every one. Quote the core and the union, not a single run's count.
- **Species coverage is very uneven.** 2,460 of 4,227 organisms have a single analysable protein. Per-species
  counts outside the top ~20 organisms are too small to interpret.

Targets are 32–512 residues, standard residues only, clustered at 30 % identity *within each tier*. Per
tier matters: mmseqs is a set cover over whatever it is handed, so clustering all tiers together made one
tier's membership depend on which others existed — adding tier B\* moved the isolation count on its own.
Clustering per tier means a tier's target list changes only when that tier's own rule changes. The 512
bound came from a decoder that has since been deleted, and it removes roughly a quarter of the hits — the
catalogue, not the benchmark, is the complete result. Targets are **not** separated from any training set:
there is no training set at present.
