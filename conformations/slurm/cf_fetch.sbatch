#!/bin/bash
#SBATCH -J cf_fetch
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 12
#SBATCH --mem=8G
#SBATCH -t 0-12:00
#SBATCH -o logs/cf_fetch_%j.log
#SBATCH -e logs/cf_fetch_%j.log
# Fetch the RCSB biological assemblies this project does not already have.
# NO --gres HERE ON PURPOSE. This is 43k HTTPS downloads -- pure network I/O with no compute and nothing a
# GPU could do. kempner_cpu gives cores on a GPU node without allocating a card, so the sweep job can have
# the card while this runs beside it.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
cd $ESM_PROAE_ROOT
df -h /n/netscratch | tail -1
bash code/fetch_pdb_assemblies.sh "${LIST:-$CONF_ROOT/work/entries_to_fetch.txt}"
echo "CF_FETCH_EXIT=$?"
