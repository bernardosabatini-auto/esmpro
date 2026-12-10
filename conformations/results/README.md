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
| `species_allspecies.tsv` | 4,227 | per-organism tier counts |
| `conf_allspecies_isolation.csv` | 1,008 | ≥ 2 Å between two *unbound* structures |
| `conf_allspecies_foldswitch.csv` | 452 | TM ≤ 0.70 between two conformers |
| `conf_allspecies_context.csv` | 32 | the protein's conformation tracks what it is bound to |
| `conf_allspecies_context_untested.csv` | 669 | **a large unbound-vs-bound difference that no test can resolve** — read the section below before using it |
| `conf_allspecies_all.csv` | 1,492 | the three *scored* tiers concatenated |
| `conf_allspecies_all_with_untested.csv` | 2,161 | the above plus the untested tier; filter on `evidence` |
| `accessions_human.tsv.gz` | 6,174 | the human rows of the catalogue (`taxid == 9606`) |
| `accessions_human_xray.tsv.gz` | 4,303 | human rows of the X-ray control |
| `conf_benchmark_{isolation,foldswitch,context}.csv` | 291 / 148 / 13 | human-only benchmark, 452 scored targets |
| `conf_benchmark_context_untested.csv` | 170 | the untested tier, human only |

Catalogue totals: **1,978** tier A, **60** tier B, **795** tier C — **2,544** proteins in at least one
scored tier — plus **1,344** carrying an untested tier-B\* difference. Human: 652 / 28 / 261 scored and
377 untested. **525 of 4,227 organisms** have at least one scored hit; 333 have at least one tier-B\* row.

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
`core_rmsd`, `n_shared`, `F`, `p`, `p_floor`, `p_over_floor`, `why_untested`,
`n_entries_alone`/`n_entries_bound`, `n_block_assign`, `within_alone_mean`/`within_bound_mean`,
`ctx_ratio`, `suggestive`, `same_study`, `len_gap`, `p_method`, `frac_em_alone`/`frac_em_bound`,
`n_chains`, `n_studies`, `cluster`.

The partner annotation is what neither CoDNaS nor the apo/holo set carries, and it is the reason this set
exists.

## Read the caveats before using the context tier

Cryo-EM is 50.6 % of all chains and 78.3 % of cryo-EM chains are in complexes, against 32.1 % of X-ray
chains — so "bound" is partly confounded with "imaged by cryo-EM". On X-ray structures alone, **22 of the
60 context hits survive**, 26 become untestable, **8 are tested and fail** and 4 leave the table entirely.
The catalogue carries `F_method`, `p_method`, `frac_em_bound` and `frac_em_alone` per protein so this can
be checked per row; 42 of the 60 have F(context) > F(method). Note the X-ray run is its **own family of
tests** with its own BH cutoff (p ≤ 0.0032 against p ≤ 0.0038), so `context_testable` is not directly
comparable between a run and its control.

The context p-value permutes **depositions**, not chains, because chains from one PDB entry are not
independent observations, and tier B requires at least two depositions on each side. The cost is
resolution: with E depositions split e / E−e there are only C(E, e) distinct label assignments, so p
cannot fall below `p_floor` — 1/C(E, e), or 2/C(E, e) for a balanced split, where an assignment and its
complement give the same pseudo-F. Tier B needs q ≤ 0.05 across the family, and the realised BH cutoff is
**p ≤ 0.0038, not 0.05**; `context_testable` compares `p_floor` against that. **Only 593 of the 2,759
proteins that returned a p-value could ever have reached the bar** (2,166 have too few depositions, 2,246
too few chains). For the rest, a non-significant result means the test could not run, not that there is
no effect.

## Tier B\* — the untested tier, and what it is not

**`tierBstar_untested` / `evidence = untested` / tier name `context_untested`.** 1,344 proteins with a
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

- **305 rows have `ctx_ratio` < 1** — the spread within one label is as large as the context effect they
  would be claiming. These are mobile proteins, not switches.
- **310 have `no_within_control` set** — no two chains from different depositions on either side, so
  there is no yardstick at all.
- **376 are flagged `context_suggestive`** (`ctx_ratio` ≥ 1.5, a real rigid core, and the underpowered
  test at its own floor). On proteins the test actively calls null, a ratio of 1.5 is exceeded about 2 %
  of the time; that is the calibration, not a guess.
- **33 have `min_core_frac` < 0.2** — the superposition found no rigid core, so the RMSD is a failed
  comparison rather than a motion.

Confounds a one-against-one comparison cannot exclude travel with each shipped row too: `same_study`,
`len_gap`, `res_A`/`res_B`, `expt_A`/`expt_B`, `frac_em_*` and `p_method`. 982 of the 1,344 rest on a
single deposition on one side and 429 on a single study.

Two more things to know before quoting a number:

- **Tier membership is sampling-dependent at the 1–2 % level.** At most 40 chains per accession are used,
  drawn stratified across context labels. The draw is now seeded per accession, so a run is reproducible,
  but it is not sampling-free. Quote the catalogue, not a target count.
- **Species coverage is very uneven.** 2,460 of 4,227 organisms have a single analysable protein. Per-species
  counts outside the top ~20 organisms are too small to interpret.

Targets are 32–512 residues, standard residues only, clustered at 30 % identity *within each tier*. Per
tier matters: mmseqs is a set cover over whatever it is handed, so clustering all tiers together made one
tier's membership depend on which others existed — adding tier B\* moved the isolation count on its own.
Clustering per tier means a tier's target list changes only when that tier's own rule changes. The 512
bound came from a decoder that has since been deleted, and it removes roughly a quarter of the hits — the
catalogue, not the benchmark, is the complete result. Targets are **not** separated from any training set:
there is no training set at present.
