#!/bin/bash
#SBATCH -J cf02_bench
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_rtx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-00:20
#SBATCH -o logs/cf02_bench_%j.log
#SBATCH -e logs/cf02_bench_%j.log
# Validate and size the batched-Kabsch kernels before committing to the full sweep.
# The card is the point here, not an accounting dodge: the whole pipeline is 10^9 batched 3x3 SVDs.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -u $CONF_ROOT/code/cf02_geom.py --selftest --bench
echo "CF02_BENCH_EXIT=$?"
