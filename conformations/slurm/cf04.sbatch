#!/bin/bash
#SBATCH -J cf04
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-01:00
#SBATCH -o logs/cf04_%j.log
#SBATCH -e logs/cf04_%j.log
# Selection, the permutation test and benchmark packaging.
# NO --gres: the permutation test is a (B x n) einsum per protein and mmseqs is a CPU clusterer. Neither
# has any GPU work in it, so neither should hold a card.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
TAG="${TAG:-pass1}"
LABEL="${LABEL:-human}"
$PY -u $CONF_ROOT/code/cf04_select.py --tag "$TAG" --label "$LABEL" \
  && echo "=== X-RAY ONLY CONTROL (the cryo-EM/bound confound) ===" \
  && $PY -u $CONF_ROOT/code/cf04_select.py --tag "$TAG" --label "$LABEL" --xray-only \
  && $PY -u $CONF_ROOT/code/cf05_benchmark.py --tag "$TAG" \
       --fasta "${SEQS:-$CONF_ROOT/work/human_canonical.fasta.gz}" \
       --out "${BENCH:-$CONF_ROOT/results/conf_benchmark}" \
  && /n/home08/bsabatini/.conda/envs/dendritic_env/bin/python -u $CONF_ROOT/code/cf06_figures.py \
       "$TAG" "${FIGLAB:-}"
echo "CF04_EXIT=$?"
