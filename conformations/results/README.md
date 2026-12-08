# Human conformational benchmark (cf, December 2026)

**In git on purpose.** `data/` is gitignored, and that is how `data/ensembles/` — the apo/holo and
fold-switch splits behind every number in `reports/generative_benchmarks.md` — was lost on 2026-11-20 with
no copy in history. A benchmark set is a few hundred KB and outlives any model, so it lives here instead.

Built by `code/cf01`–`cf06` from SIFTS + 76,663 RCSB biological assemblies. Method, validation, confound
controls and caveats: `reports/additional/additional_text_15.md`.

## Files

| file | rows | what it is |
|---|--:|---|
| `conf_benchmark_context.csv` | 35 | the protein's conformation tracks what it is bound to |
| `conf_benchmark_isolation.csv` | 323 | ≥ 2 Å between two *unbound* structures |
| `conf_benchmark_foldswitch.csv` | 203 | TM ≤ 0.70 between two conformers |
| `accessions_human.tsv.gz` | 6,057 | the full per-protein catalogue, every protein tested, not just the hits |

## Schema

`name`, `other` and `seqres` are the three columns `code/gate22_build_ensembles.py` reads (use
`partner_col="other"`, as for the CoDNaS set). `name` and `other` are `pdbid.chain` for state A and state B.
Everything else is annotation gate22 ignores:

`accession`, `tier`, `ctx_A`/`ctx_B` (monomer / homo / hetero), `partners_A`/`partners_B` (UniProt
accessions of the other chains in the assembly), `lig_A`/`lig_B`, `res_A`/`res_B`, `expt_A`/`expt_B`,
`rmsd`, `tm`, `core_frac`, `core_rmsd`, `n_shared`, `F`, `p`, `n_chains`, `n_studies`, `cluster`.

The partner annotation is what neither CoDNaS nor the apo/holo set carries, and it is the reason this set
exists.

## Read the caveats before using the context tier

Cryo-EM is 51 % of all chains and 76 % of cryo-EM chains are in complexes, so "bound" is partly confounded
with "imaged by cryo-EM". On X-ray structures alone, 26 of the 77 context hits survive, 37 become
untestable and **13 are tested and fail**. `accessions_human.tsv.gz` carries `F_method`, `p_method`,
`frac_em_bound` and `frac_em_alone` per protein so this can be checked per row.

Targets are ≤ 512 residues, standard residues only, clustered at 30 % identity *within* the set. They are
**not** separated from any training set — there is no training set at present.
