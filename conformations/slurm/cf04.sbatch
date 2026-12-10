#!/bin/bash
#SBATCH -J cf04
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-02:00
#SBATCH -o logs/cf04_%j.log
#SBATCH -e logs/cf04_%j.log
# Selection, the permutation test and benchmark packaging.
# NO --gres: the permutation test is a (B x n) einsum per protein and mmseqs is a CPU clusterer. Neither
# has any GPU work in it, so neither should hold a card.
# NO DEFAULTS FOR THE FOUR OUTPUT-NAMING VARIABLES, ON PURPOSE. They used to default to the human run
# (LABEL=human, the human FASTA, results/conf_benchmark). Submitting with only TAG set then wrote
# all-species content over the committed human catalogue and built the benchmark from a FASTA that has no
# entry for most of the accessions -- every non-human target silently dropped at the length filter, a
# plausible-looking count printed, and exit 0. `:?` turns that into a refusal to start.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
TAG="${TAG:?set TAG, e.g. allspecies_v2 (names work/ inputs)}"
LABEL="${LABEL:?set LABEL, e.g. allspecies (names results/accessions_<LABEL>.tsv.gz; reusing another run's label overwrites it)}"
SEQS="${SEQS:?set SEQS, e.g. \$CONF_ROOT/work/all_species.fasta (must cover this run's species scope)}"
BENCH="${BENCH:?set BENCH, e.g. \$CONF_ROOT/results/conf_allspecies (benchmark CSV prefix)}"
FIGLAB="${FIGLAB:-$LABEL}"
echo "TAG=$TAG LABEL=$LABEL SEQS=$SEQS BENCH=$BENCH FIGLAB=$FIGLAB"
# A trap, NOT `{ ...; } || rc=$?`. A compound command on the left of `||` is exempt from errexit and the
# exemption propagates inside the group, so that form runs EVERY stage after a failure and then reports
# the status of the last one -- verified in this cluster's bash 4.4.20. It is worse than the `&&` chain it
# would have replaced, which at least stopped at the first failure. The trap keeps the CF04_EXIT line and
# the true status while leaving errexit's short-circuit intact.
trap 'rc=$?; echo "CF04_EXIT=$rc"; exit $rc' EXIT
$PY -u $CONF_ROOT/code/cf04_select.py --tag "$TAG" --label "$LABEL"
echo "=== X-RAY ONLY CONTROL (the cryo-EM/bound confound) ==="
$PY -u $CONF_ROOT/code/cf04_select.py --tag "$TAG" --label "$LABEL" --xray-only
$PY -u $CONF_ROOT/code/cf05_benchmark.py --tag "$TAG" --fasta "$SEQS" --out "$BENCH"
/n/home08/bsabatini/.conda/envs/dendritic_env/bin/python -u $CONF_ROOT/code/cf06_figures.py \
    "$TAG" "$FIGLAB"
