#!/bin/bash
#SBATCH -J cf08
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 0-04:00
#SBATCH -o logs/cf08_%j.log
#SBATCH -e logs/cf08_%j.log
# Per-chain contact labels for every entry behind the chain table.
#
# NO --gres, and that is correct rather than lazy: this stage is gemmi parsing and a C++ neighbour search.
# There is no array arithmetic in it for a card to do, so a GPU would sit at 0 % for the whole job. The
# geometry that DOES belong on a card (cf03) is a separate stage on kempner_rtx.
#
# Re-running cf03 is deliberately NOT part of this. The contact label changes which chains are `alone` and
# which are `bound`; it changes no coordinate and no superposition, so pairs_<tag>.npz stays bit-identical
# and cf04 simply reads a different label column. That is also what keeps the comparison between the two
# labellings honest -- the measurements under test are literally the same numbers.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
TAG="${TAG:?set TAG, e.g. allspecies_v2 (names work/chains_<TAG>.tsv and work/contacts_<TAG>.tsv)}"
ACC="${ACC:-$CONF_ROOT/work/accessions_all_species.txt}"
ENTRIES="${ENTRIES:-}"                       # optional probe list; empty means every entry in the table
trap 'rc=$?; echo "CF08_EXIT=$rc"; exit $rc' EXIT

$PY -u $CONF_ROOT/code/cf08_contacts.py \
    --chains "$CONF_ROOT/work/chains_${TAG}.tsv" \
    --accessions "$ACC" \
    --out "${OUT:-$CONF_ROOT/work/contacts_${TAG}.tsv}" \
    ${ENTRIES:+--entries "$ENTRIES"}
