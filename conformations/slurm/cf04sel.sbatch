#!/bin/bash
#SBATCH -J cf04sel
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-04:00
#SBATCH -o logs/cf04sel_%j.log
#SBATCH -e logs/cf04sel_%j.log
# Selection ALONE, for the arms of a comparison. cf04.sbatch additionally runs the X-ray control, the
# benchmark build and the figures, which is what the adopted catalogue needs and what a stability arm
# does not -- an arm exists only to be differenced against its siblings.
# NO --gres: the permutation test is a (B x n) einsum per protein, with no GPU work in it.
# 32G/4h, sized from seff on the cap-40 runs: 2.4 GB peak RSS and 7-18 min wall. The cap-200 tables are 5x
# the pairs, so ~12 GB and ~90 min; 32G/4h is headroom over that, not a guess. Asking for 120G/12h made
# the job unschedulable against a maintenance reservation and bought nothing.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
# This comparison exists to catch a code change leaking into a run. Say which code ran.
echo "git $(git rev-parse --short HEAD 2>/dev/null) $(git status --porcelain conformations/code | wc -l) modified file(s) under conformations/code"
TAG="${TAG:?set TAG, names work/ inputs}"
LABEL="${LABEL:?set LABEL, names results/accessions_<LABEL>.tsv.gz; reusing a label overwrites it}"
# SEED is the PERMUTATION seed, not the chain draw. Hold it fixed across the arms of a chain-draw
# comparison, or the test measures both sources of variation at once and attributes them to one.
echo "TAG=$TAG LABEL=$LABEL SEED=${SEED:-0} EXTRA=${EXTRA:-}"
trap 'rc=$?; echo "CF04SEL_EXIT=$rc"; exit $rc' EXIT
$PY -u $CONF_ROOT/code/cf04_select.py --tag "$TAG" --label "$LABEL" --seed "${SEED:-0}" ${EXTRA:-}
