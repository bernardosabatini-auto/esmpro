# Conformational catalogue and benchmark (cf, December 2026)

**In git on purpose.** `data/` is gitignored, and that is how `data/ensembles/` — the apo/holo and
fold-switch splits behind every number in `reports/generative_benchmarks.md` — was lost on 2026-11-20 with
no copy in history. A benchmark set is a few hundred KB and outlives any model, so it lives here instead.

Built by `code/cf01`–`cf07` from SIFTS + **221,842 RCSB biological assemblies**, covering **4,230 organisms**.
Method, validation, confound controls and caveats: `reports/additional/additional_text_15.md`.

**Every comparison is between two structures of the same UniProt accession**, so within one species, with
the residue correspondence given by SIFTS. There is no alignment and no cross-species superposition
anywhere. The `organism` column partitions results; it never joins two rows.

## Files

| file | rows | what it is |
|---|--:|---|
| `accessions_allspecies.tsv.gz` | 38,199 | **the primary product** — per-protein catalogue, every protein tested, not just the hits |
| `accessions_allspecies_xray.tsv.gz` | 25,323 | the same, X-ray chains only (the cryo-EM control) |
| `species_allspecies.tsv` | 4,230 | per-organism tier counts |
| `conf_allspecies_isolation.csv` | 1,087 | ≥ 2 Å between two *unbound* structures |
| `conf_allspecies_foldswitch.csv` | 598 | TM ≤ 0.70 between two conformers |
| `conf_allspecies_context.csv` | 83 | the protein's conformation tracks what it is bound to |
| `conf_allspecies_all.csv` | 1,768 | the three above concatenated |
| `accessions_human.tsv.gz` | 6,201 | the human rows of the catalogue (`taxid == 9606`) |
| `accessions_human_xray.tsv.gz` | 4,329 | human rows of the X-ray control |
| `conf_benchmark_{isolation,foldswitch,context}.csv` | 322 / 215 / 34 | human-only benchmark, 571 targets |

The human benchmark is rebuilt with the species filter applied **before** 30 % clustering, so it is not the
same set as the human rows of `conf_allspecies_*`: clustering spans species, and a human target can lose its
cluster to a homologue from another organism.

## Schema

`name`, `other` and `seqres` are the three columns `code/gate22_build_ensembles.py` reads (use
`partner_col="other"`, as for the CoDNaS set). `name` and `other` are `pdbid.chain` for state A and state B.
Everything else is annotation gate22 ignores:

`accession`, `organism`, `taxid`, `tier`, `ctx_A`/`ctx_B` (monomer / homo / hetero), `partners_A`/`partners_B`
(UniProt accessions of the other chains in the assembly), `lig_A`/`lig_B`, `res_A`/`res_B`, `expt_A`/`expt_B`,
`rmsd`, `tm`, `core_frac`, `core_rmsd`, `n_shared`, `F`, `p`, `n_chains`, `n_studies`, `cluster`.

The partner annotation is what neither CoDNaS nor the apo/holo set carries, and it is the reason this set
exists.

## Read the caveats before using the context tier

Cryo-EM is 50.7 % of all chains and 78.3 % of cryo-EM chains are in complexes, against 32.1 % of X-ray
chains — so "bound" is partly confounded with "imaged by cryo-EM". On X-ray structures alone, **60 of the
151 context hits survive**, 62 become untestable and **29 are tested and fail**. The catalogue carries
`F_method`, `p_method`, `frac_em_bound` and `frac_em_alone` per protein so this can be checked per row.

Two more things to know before quoting a number:

- **Tier membership is sampling-dependent at the 1–2 % level.** At most 40 chains per accession are used,
  drawn stratified across context labels. The draw is now seeded per accession, so a run is reproducible,
  but it is not sampling-free. Quote the catalogue, not a target count.
- **Species coverage is very uneven.** 2,463 of 4,230 organisms have a single analysable protein. Per-species
  counts outside the top ~20 organisms are too small to interpret.

Targets are 32–512 residues, standard residues only, clustered at 30 % identity *within* the set. The 512
bound came from a decoder that has since been deleted, and it removes roughly a quarter of the hits — the
catalogue, not the benchmark, is the complete result. Targets are **not** separated from any training set:
there is no training set at present.
