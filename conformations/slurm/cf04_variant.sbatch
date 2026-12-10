#!/bin/bash
#SBATCH -J cf04v
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-03:00
#SBATCH -o logs/cf04v_%j.log
#SBATCH -e logs/cf04v_%j.log
# ONE cf04 run with arbitrary extra arguments -- the variant runs (contact labels, a second chain-draw
# seed, a second permutation seed) that exist to be compared against the main catalogue.
#
# NO --gres: cf04 is numpy over small per-accession matrices. slurm/cf04.sbatch is the pipeline entry
# point (main run + X-ray control + benchmark + figures); this one deliberately does a single run so a
# variant can never overwrite the committed catalogue by inheriting the pipeline's output names. SUFFIX
# is required for that reason.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
TAG="${TAG:?set TAG, e.g. allspecies_v2 (names work/ inputs)}"
LABEL="${LABEL:?set LABEL, e.g. allspecies (names results/ outputs)}"
# SUFFIX must be SET, and may be empty only when LABEL already names a different output file. One of the
# two has to differ or the variant lands on top of the committed catalogue.
# SUFFIX MUST BE NON-EMPTY, and a different LABEL is not a substitute for it. LABEL names the file in
# results/; the intermediate in work/ is named from TAG and SUFFIX ALONE. So a variant sharing a TAG with
# the main run and carrying only a new LABEL writes its own results file and then silently overwrites the
# main run's work/accessions_<TAG>.tsv -- which is the table cf05 and cf06 read. That is how the human
# benchmark came to be built from a permutation-seed variant instead of the catalogue.
#
# No apostrophe in this message: bash parses quotes INSIDE ${VAR?word}, so a lone ' opens a quote that
# swallows the rest of the script and the job dies at the next line with "unexpected EOF".
SUFFIX="${SUFFIX:?set SUFFIX, non-empty: work/ intermediates are keyed by TAG and SUFFIX, not by LABEL}"
EXTRA="${EXTRA:-}"
echo "TAG=$TAG LABEL=$LABEL SUFFIX=$SUFFIX EXTRA=$EXTRA"
trap 'rc=$?; echo "CF04V_EXIT=$rc"; exit $rc' EXIT

$PY -u $CONF_ROOT/code/cf04_select.py --tag "$TAG" --label "$LABEL" --suffix "$SUFFIX" $EXTRA
