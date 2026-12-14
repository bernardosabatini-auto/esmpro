#!/bin/bash
#SBATCH -J cf12
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 0-01:00
#SBATCH -o logs/cf12_%j.log
#SBATCH -e logs/cf12_%j.log
# Alternative per-chain labels (ligand occupancy, sham) for the same distances.
#
# NO --gres: this reads one TSV and writes another. Like cf08 it changes no coordinate and no
# superposition, so the comparison between labellings is between literally the same measurements.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
TAG="${TAG:?set TAG, e.g. allspecies_v2 (names work/chains_<TAG>.tsv)}"
KIND="${KIND:?set KIND: ligand or sham}"
trap 'rc=$?; echo "CF12_EXIT=$rc"; exit $rc' EXIT

$PY -u $CONF_ROOT/code/cf12_labels.py --tag "$TAG" --kind "$KIND" \
    --ligand-set "${LIGSET:-strict}" --seed "${SEED:-0}"
