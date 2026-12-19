#!/usr/bin/env bash
# Run all LD jobs on this machine. Start it inside tmux so it keeps going after you log out:
#   tmux new -s cpmg                       (detach: Ctrl-b then d;  come back: tmux attach -t cpmg)
#   ./scripts/run.sh config.py [N_PARALLEL_JOBS]
# Output is shown here and also written to runs.log in the folder you start this from.   Stop: Ctrl-C.
# If it is interrupted (crash, reboot), just run it again: finished files are skipped.
set -euo pipefail

CONFIG=${1:?usage: ./scripts/run.sh config.py [N_PARALLEL_JOBS]}
CORES=$(nproc)
NJOBS=${2:-3}                                     # jobs in parallel (each = one LD trajectory)

# Keep (parallel jobs x threads per job) <= cores, otherwise everything slows down.
THREADS=$(( CORES / NJOBS )); [ "$THREADS" -ge 1 ] || THREADS=1
export NUMBA_NUM_THREADS=$THREADS                 # threads inside calc_numba_fast
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS

echo "$(date)  config=$CONFIG  cores=$CORES  parallel jobs=$NJOBS  threads/job=$THREADS"
python -m cpmgld jobs "$CONFIG"                   # show what will run
python -m cpmgld run "$CONFIG" --n-jobs "$NJOBS" 2>&1 | tee runs.log
