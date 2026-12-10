#!/bin/bash
#SBATCH -J cf05h
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 0-01:00
#SBATCH -o logs/cf05h_%j.log
#SBATCH -e logs/cf05h_%j.log
# The human slices of the catalogue and the human-only benchmark. Run AFTER slurm/cf04.sbatch.
# NO --gres: a pandas filter and one mmseqs clustering. Nothing here has GPU work in it.
#
# TWO DIFFERENT OPERATIONS, and the difference is the reason this is a separate stage:
#   - the CATALOGUE slice is a post-filter on the all-species table. The q-values stay GLOBAL on purpose:
#     the catalogue is one family of tests, and re-running BH inside one species would quietly buy back
#     significance by shrinking the family. So these rows carry the same q they had in the full table.
#   - the BENCHMARK is rebuilt from scratch with --taxid applied BEFORE 30 % clustering, because
#     clustering spans species: a human target can lose its cluster to a homologue from another organism,
#     so the human rows of the all-species benchmark are NOT the same set as a human-only benchmark.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
TAG="${TAG:?set TAG, e.g. allspecies_v2}"
SRC="${SRC:?set SRC, the results/ label of the all-species run, e.g. allspecies}"
TAXID="${TAXID:-9606}"
trap 'rc=$?; echo "CF05H_EXIT=$rc"; exit $rc' EXIT

$PY - <<PYEOF
import pandas as pd
R = "$CONF_ROOT/results"
for sfx in ("", "_xray"):
    src = f"{R}/accessions_$SRC{sfx}.tsv.gz"
    A = pd.read_csv(src, sep="\t")
    # taxid parses as float64 (the column has blanks), so comparing against the STRING "9606" silently
    # matches nothing and writes an empty catalogue with no error. Compare numerically.
    n = pd.to_numeric(A["taxid"], errors="coerce")
    H = A[n == $TAXID]
    if not len(H):
        raise SystemExit(f"taxid $TAXID matched 0 of {len(A)} rows in {src}; refusing to write an empty slice")
    out = f"{R}/accessions_human{sfx}.tsv.gz"
    H.to_csv(out, sep="\t", index=False, compression="gzip")
    print(f"{src} -> {out}: {len(H)} of {len(A)} rows; "
          f"tiers A/B/B*/C = {int(H.tierA_isolation.sum())}/{int(H.tierB_context.sum())}/"
          f"{int(H.tierBstar_untested.sum())}/{int(H.tierC_foldswitch.sum())}", flush=True)
PYEOF

$PY -u $CONF_ROOT/code/cf05_benchmark.py --tag "$TAG" --taxid "$TAXID" \
    --fasta "${SEQS:-$CONF_ROOT/work/all_species.fasta}" \
    --out "${BENCH:-$CONF_ROOT/results/conf_benchmark}"
