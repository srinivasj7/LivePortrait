#!/usr/bin/env bash
# Process many video folders in parallel with process_data_HEAD.py.
#
# Each immediate subdirectory of PARENT is treated as one independent dataset
# (e.g. a MEAD subject) and processed by its own python worker. A concurrency
# cap keeps only N workers running at once so the single GPU isn't oversubscribed.
# process_data_HEAD.py is resumable, so re-running skips already-finished clips.
#
# Usage:
#   ./parallel_process.sh <parent_dir> <output_root> [concurrency]
#
# Example:
#   ./parallel_process.sh ../subjects ../processed_all 3
#
# Tuning: start at N=3. In another terminal run `watch -n2 nvidia-smi`. If VRAM
# stays well under ~13 GB and GPU util isn't pegged, bump N. If a worker log
# shows "CUDA out of memory", lower N.
set -euo pipefail

PARENT="${1:?usage: parallel_process.sh <parent_dir> <output_root> [concurrency]}"
OUT="${2:?usage: parallel_process.sh <parent_dir> <output_root> [concurrency]}"
N="${3:-3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# activate the conda env (so `python` and CUDA libs resolve)
if [ -z "${CONDA_DEFAULT_ENV:-}" ] || [ "${CONDA_DEFAULT_ENV:-}" != "LivePortrait" ]; then
    source /home/sj/anaconda3/etc/profile.d/conda.sh
    conda activate LivePortrait
fi

mkdir -p logs

mapfile -t folders < <(find "$PARENT" -mindepth 1 -maxdepth 1 -type d | sort)
echo "Found ${#folders[@]} folder(s) under $PARENT; running $N at a time -> $OUT"
[ "${#folders[@]}" -eq 0 ] && { echo "No folders to process."; exit 0; }

printf '%s\n' "${folders[@]}" | xargs -P "$N" -I {} bash -c '
  f="{}"; name="$(basename "$f")"
  log="logs/proc_${name}.log"
  echo "[start] $name $(date +%T)"
  if python -u process_data_HEAD.py --dataset_path "$f" --output_path "'"$OUT"'/$name" > "$log" 2>&1; then
      tail -n1 "$log"
      echo "[done]  $name $(date +%T)"
  else
      echo "[FAIL]  $name $(date +%T) -- see $log"
  fi
'

echo "All workers finished. Per-folder logs in logs/proc_*.log"
echo "To build one global mean/std across every folder:  python aggregate_statistics.py $OUT"
