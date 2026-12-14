#!/bin/bash
#SBATCH -J cf14
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_cpu
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -t 0-02:00
#SBATCH -o logs/cf14_%j.log
#SBATCH -e logs/cf14_%j.log
# The regression test between the cap-40 and cap-200 sweeps. No --gres: it is an argsort and a
# subtraction over the pair columns.
set -euo pipefail
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python
# This comparison exists to catch a code change leaking into a run. Say which code ran.
echo "git $(git rev-parse --short HEAD 2>/dev/null) $(git status --porcelain conformations/code | wc -l) modified file(s) under conformations/code"
A="${A:?set A, the reference tag}"
rc=0
for B in ${BS:?set BS, a space-separated list of tags to test against A}; do
  echo "================ $A  vs  $B"
  $PY -u $CONF_ROOT/code/cf14_regress.py --a "$A" --b "$B" || rc=$?
done
echo "CF14_EXIT=$rc"
exit $rc
