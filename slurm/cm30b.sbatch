#!/bin/bash
#SBATCH -J cm30b
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_rtx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-01:30
#SBATCH -o logs/cm30b_%j.log
#SBATCH -e logs/cm30b_%j.log
# cm30b: cross-fitted ridge of the sequence-model residual on the ProteinMPNN block. Pure CPU; the card is
# held only because the CPU account has MaxSubmit 0.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export PYTHONPATH=$ESM_PROAE_ROOT/code
/n/home08/bsabatini/.conda/envs/proteinae/bin/python -u code/cm30b_mpnn_test.py
echo "CM30B_EXIT=$?"
