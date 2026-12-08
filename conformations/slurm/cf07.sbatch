#!/bin/bash
#SBATCH -J cf07
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0-02:00
#SBATCH -o logs/cf07_%j.log
#SBATCH -e logs/cf07_%j.log
# Canonical UniProt sequences for every accession with 2+ PDB entries, any species. Needed because
# across species SIFTS no longer gives the residue correspondence for free -- orthologues must be aligned.
# NO --gres: this is HTTPS and string handling. One core would do; two so the writes never block the reads.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
ACC="${ACC:-$CONF_ROOT/work/accessions_all_species.txt}"
OUT="${OUT:-$CONF_ROOT/work/all_species.fasta}"
$PY -u $CONF_ROOT/code/cf07_sequences.py --accessions "$ACC" --out "$OUT"
rc=$?
echo "sequences in $OUT: $(grep -c '^>' $OUT)"
echo "CF07_EXIT=$rc"
