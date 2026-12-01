#!/bin/bash
#SBATCH -J cm30_mpnn
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_rtx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-03:00
#SBATCH -o logs/cm30_%j.log
#SBATCH -e logs/cm30_%j.log
# cm30  ProteinMPNN encoder states for the campaign proteins (learned, sequence-blind structure)
# cm30b does that block explain the residual of the sequence model? Pre-registered threshold inside.
# The model is 1.7M params and the AlphaFold tar stream dominates; one RTX card is the cheapest that fits.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export PYTHONPATH=$ESM_PROAE_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
$PY -u code/cm30_mpnn_embed.py "$@"
echo "CM30_EXIT=$?"
