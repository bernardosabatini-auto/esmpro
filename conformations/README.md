# conformations — which proteins change shape, and whether it depends on the partner

## There is no alignment in this pipeline, and there is no cross-species comparison

Every comparison is between two structures of the **same UniProt accession**. SIFTS states which PDB
residue is which UniProt residue, so the correspondence is given rather than inferred, and the whole
sweep is a masked superposition. An accession belongs to one organism, so each species' answer rests
entirely on that species' own structures.

Two things follow, and both are deliberate:

- **No orthologue grouping, no cross-species alignment.** Human CDK2 is never superposed on the mouse
  protein. That comparison would need a constructed residue correspondence and would confound
  conformational change with sequence divergence. The `organism` column *partitions* the answers; it
  never joins two rows together.
- **Mixed-species assemblies are kept, not excluded.** A target chain's partners are read from SIFTS
  for every chain in the assembly regardless of the target list, so a human protein solved with a mouse
  partner, or with a camelid nanobody, is still labelled `hetero` and still analysed. The partner's
  species is irrelevant to the question, which is about the target chain's conformation.

Self-contained project. Everything it produces lives under this folder; the only things it reaches
outside for are shared reference data (`../data/external/`) and the shared report renderer
(`../code/render_report.py`).

```
conformations/
  code/      cf01-cf06, the whole pipeline
  slurm/     the four job scripts
  results/   small, tracked outputs -- the benchmark and the full catalogue
  figures/   f1-f4, written by cf06
  work/      large intermediates (190 MB). GITIGNORED -- rebuildable, see below.
```

Write-up, with validation, confound controls and caveats:
**`../reports/additional/additional_text_15.md`** (kept in `reports/` to match the project
convention and because `code/export_tables.py` collects from there).

## Running it

Everything resolves from two environment variables; `CONF_ROOT` defaults to
`$ESM_PROAE_ROOT/conformations`, so normally only `ESM_PROAE_ROOT` needs setting.

```bash
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT

sbatch conformations/slurm/cf_fetch.sbatch                 # no GPU: RCSB assemblies (LIST=... to scope)
sbatch conformations/slurm/cf07.sbatch                     # no GPU: UniProt sequences + species labels
sbatch -c 16 --mem=180G --export=ALL,\
ENTRIES=$PWD/conformations/work/entries_cached_all.txt,\
ACC=$PWD/conformations/work/accessions_all_species.txt,TAG=allspecies \
       conformations/slurm/cf03.sbatch                     # 1 RTX: parse + the pairwise sweep
sbatch --export=ALL,TAG=allspecies,LABEL=allspecies \
       conformations/slurm/cf04.sbatch                     # no GPU: select, control, package, plot
```

`ACC` names the **target** accessions only. Partners are never restricted by it (see above).
`kempner_rtx` caps a job at **16 cores and 180 GB per GPU**; asking for more is rejected at submit.

`cf03` runs `cf02`'s five self-tests first and **refuses to sweep if any fails**. Two of the three
real bugs in this pipeline were caught that way or by looking at f3; do not remove them.

## Which partition

| job | partition | GPU |
|---|---|---|
| `cf_fetch` | `kempner_cpu` | **none** — 18 GB of HTTPS has no GPU work in it |
| `cf03` | `kempner_rtx` | 1 — ~10⁹ batched 3×3 SVDs, 96 % median SM |
| `cf04` | `kempner_cpu` | **none** — permutation test, mmseqs, matplotlib |

`kempner_cpu` accepts a job with no `--gres` at all. The `bsabatini_lab` account has MaxSubmit 0 and
cannot submit anywhere, which is why these all use `kempner_bsabatini_lab`.

## Which conda environment

Neither env has everything, so the pipeline deliberately uses both:

| | `proteinae` | `dendritic_env` |
|---|---|---|
| torch | 2.11+cu130 — **required**, the RTX PRO 6000 is sm_120 | 2.5.1+cu121, no sm_120 kernels |
| gemmi, scipy, pandas | yes | yes |
| matplotlib | no | yes |

So `cf01`–`cf05` run under `proteinae` and `cf06` under `dendritic_env`.

## work/ is gitignored, results/ is not

`data/` in this repo is gitignored, and that is how `data/ensembles/` — the benchmark behind every
number in `reports/generative_benchmarks.md` — was lost on 2026-11-20 with no copy in history. So the
small outputs that are worth keeping live in `results/` and are tracked. `work/` holds the 190 MB of
rebuildable intermediates and is not.

Rebuilding `work/` from scratch needs: `../data/external/sifts/pdb_chain_uniprot.tsv.gz`,
`../data/external/pdb_assemblies/cif/` (18 GB, `cf_fetch`), the wwPDB resolution index
(`https://files.wwpdb.org/pub/pdb/derived_data/index/resolu.idx`), the UniProt human proteome FASTA
(`UP000005640`), and the human accession list, which is derived from
`../data/external/afdb_human/UP000005640_9606_HUMAN_v6.tar`.

## results/

See `results/README.md` for the file-by-file schema. Short version: three benchmark CSVs in the
schema `code/gate22_build_ensembles.py` already reads, plus the full per-protein catalogue —
every protein tested, not only the hits.
