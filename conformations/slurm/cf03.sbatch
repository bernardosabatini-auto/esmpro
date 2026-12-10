#!/bin/bash
#SBATCH -J cf03
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_rtx
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 0-04:00
#SBATCH -o logs/cf03_%j.log
#SBATCH -e logs/cf03_%j.log
# Every pair of conformers of every human protein with more than one structure.
# The card does the geometry: ~10^9 batched 3x3 superpositions. The 16 cores parse mmCIF for the first
# ~80 s and are idle after that, which is the right way round -- the download that would have left the GPU
# idle runs as a separate job on kempner_cpu with no card at all.
set -u
export ESM_PROAE_ROOT=/n/netscratch/bsabatini_lab/Users/bsabatini/esm_proae
cd $ESM_PROAE_ROOT
export CONF_ROOT=$ESM_PROAE_ROOT/conformations
export PYTHONPATH=$CONF_ROOT/code
# proteinae, not dendritic_env: the RTX PRO 6000 is sm_120 (Blackwell) and dendritic_env's torch 2.5.1+cu121
# has no kernel image for it. cf02's selftest caught that on the first launch rather than later, quietly.
PY=/n/home08/bsabatini/.conda/envs/proteinae/bin/python

# Sample what the card actually does, so the efficiency claim in the report is measured and not asserted.
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used \
           --format=csv,noheader -l 10 > logs/cf03_${SLURM_JOB_ID}_gpu.csv &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

# ACC is the set of TARGET accessions. Partners are NOT restricted by it -- cf01 reads chain->accession for
# every SIFTS row regardless, so a human protein solved with a mouse partner is still labelled hetero and is
# still analysed. Species enters only through which chains are targets, never through which are excluded.
# SEED picks WHICH 40 chains a deep accession contributes; it is the one knob that can move a protein in
# or out of a tier without any code change. Give a second seed its own TAG -- work/ artefacts are keyed by
# tag alone, so re-using one would overwrite the inputs the committed results were derived from.
$PY -u $CONF_ROOT/code/cf03_sweep.py --entries "${ENTRIES:-$CONF_ROOT/work/entries_cached.txt}" \
    --accessions "${ACC:-$CONF_ROOT/work/human_accessions.txt}" --tag "${TAG:-pass1}" \
    --seed "${SEED:-0}"
RC=$?
kill $SMI 2>/dev/null
$PY - <<'EOF'
import csv, os, numpy as np
p = f"logs/cf03_{os.environ['SLURM_JOB_ID']}_gpu.csv"
u = [r for r in csv.reader(open(p)) if len(r) >= 3]
g = np.array([float(r[0].strip().rstrip('%')) for r in u])
m = np.array([float(r[2].strip().split()[0]) for r in u])
print(f"GPU over {len(g)} samples ({len(g)*10}s): SM mean {g.mean():.0f}% median {np.median(g):.0f}% "
      f"frac>50% {np.mean(g>50):.2f} | mem peak {m.max()/1024:.1f} GiB")
EOF
echo "CF03_EXIT=$RC"
