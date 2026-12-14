#!/bin/bash
#SBATCH -J cf13
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-02:00
#SBATCH -o logs/cf13_%j.log
#SBATCH -e logs/cf13_%j.log
# Compare label DEFINITIONS over the same distances: the sham negative control, the apo/holo axis,
# and the confound between "has a partner" and "has a ligand". NO --gres -- it reads catalogues and
# crosstabs them.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
echo "git $(git rev-parse --short HEAD 2>/dev/null)"
LABEL="${LABEL:?set LABEL, names results/controls_<LABEL>.tsv}"
RUNS="${RUNS:?set RUNS, space-separated name=path with the ASSEMBLY label run first}"
CHAINS="${CHAINS:?set CHAINS, work/chains_<tag>.tsv}"
LIGLAB="${LIGLAB:?set LIGLAB, work/labels_<tag>_ligand.tsv}"
trap 'rc=$?; echo "CF13_EXIT=$rc"; exit $rc' EXIT
$PY -u $CONF_ROOT/code/cf13_controls.py --runs $RUNS --chains "$CHAINS" \
    --ligand-labels "$LIGLAB" --label "$LABEL"
