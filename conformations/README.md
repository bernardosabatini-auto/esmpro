# conformations — which human proteins change shape, and whether it depends on the partner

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

sbatch conformations/slurm/cf_fetch.sbatch                 # no GPU: 43k RCSB assemblies
sbatch --export=ALL,ENTRIES=$PWD/conformations/work/entries_needed.txt,TAG=pass2 \
       conformations/slurm/cf03.sbatch                     # 1 RTX: parse + the pairwise sweep
sbatch --export=ALL,TAG=pass2 conformations/slurm/cf04.sbatch   # no GPU: select, control, package, plot
```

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
