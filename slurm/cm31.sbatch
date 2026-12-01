#!/bin/bash
#SBATCH -J cm31_bag6
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_rtx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-01:00
#SBATCH -o logs/cm31_%j.log
#SBATCH -e logs/cm31_%j.log
# cm31: is the BAG6 complex specific to HSPB1, or generic chaperone background? CPU work; the card is held
# only because the CPU account has MaxSubmit 0.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export PYTHONPATH=$ESM_PROAE_ROOT/code
/n/home08/bsabatini/.conda/envs/proteinae/bin/python -u code/cm31_bag6_reciprocal.py
echo "CM31_EXIT=$?"
