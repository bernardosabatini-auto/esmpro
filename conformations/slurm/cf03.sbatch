#!/bin/bash
#SBATCH -J cf03
#SBATCH -A kempner_bsabatini_lab
#SBATCH -p kempner_rtx
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 0-08:00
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
# This comparison exists to catch a code change leaking into a run. Say which code ran.
echo "git $(git rev-parse --short HEAD 2>/dev/null) $(git status --porcelain conformations/code | wc -l) modified file(s) under conformations/code"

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
# NMAX is chains per accession, and it decides how much of a deep protein is read at all: at 40, 3,084
# accessions were answered from a sample and tier B was only 63 % reproducible across draws. BUDGET is
# batching alone and changes no number the sweep writes.
# ENTRIES and ACC are REQUIRED, with no default. They used to default to work/entries_cached.txt and
# work/human_accessions.txt -- the human-era lists, 33,439 entries against the 221,842 in
# work/entries_cached_all.txt that every all-species result was built from. A sweep that silently reads
# the short list finishes cleanly, reports plausible numbers, and is a different experiment: 6,797
# analysable accessions instead of 41,844, and 80 accessions over the chain cap instead of 3,084. The
# counts are echoed below so the log says which list ran rather than which was intended.
ENTRIES="${ENTRIES:?set ENTRIES, e.g. work/entries_cached_all.txt (221,842 entries, all species)}"
ACC="${ACC:?set ACC, e.g. work/accessions_all_species.txt}"
echo "ENTRIES=$ENTRIES ($(wc -l < "$ENTRIES") entries)  ACC=$ACC ($(wc -l < "$ACC") accessions)"
echo "TAG=${TAG:-pass1} SEED=${SEED:-0} NMAX=${NMAX:-200} BUDGET=${BUDGET:-24000000}"

$PY -u $CONF_ROOT/code/cf03_sweep.py --entries "$ENTRIES" \
    --accessions "$ACC" --tag "${TAG:-pass1}" \
    --seed "${SEED:-0}" --nmax "${NMAX:-200}" --budget "${BUDGET:-24000000}"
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
