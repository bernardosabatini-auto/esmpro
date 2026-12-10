#!/bin/bash
#SBATCH -J cf09
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 0-00:40
#SBATCH -o logs/cf09_%j.log
#SBATCH -e logs/cf09_%j.log
# What the catalogue recovers from the two reference sets it replaces, against the ALL-SPECIES catalogue.
# NO --gres: this streams a SIFTS table and joins two small CSVs. There is nothing here for a card to do.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
REF="${REF:-$ESM_PROAE_ROOT/data/external/ensembles}"
CAT="${CAT:-$CONF_ROOT/results/accessions_allspecies.tsv.gz}"
CHAINS="${CHAINS:-$CONF_ROOT/work/chains_allspecies_v2.tsv}"
OUT="${OUT:-$CONF_ROOT/results/recovery}"
trap 'rc=$?; echo "CF09_EXIT=$rc"; exit $rc' EXIT

$PY -u $CONF_ROOT/code/cf09_recovery.py --ref "$REF/codnas.csv" --partner other --set codnas \
    --catalogue "$CAT" --chains "$CHAINS" --out "$OUT"
$PY -u $CONF_ROOT/code/cf09_recovery.py --ref "$REF/apo.csv" --partner holo --set apo \
    --catalogue "$CAT" --chains "$CHAINS" --out "$OUT"
