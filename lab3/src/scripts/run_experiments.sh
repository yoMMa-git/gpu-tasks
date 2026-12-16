#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-core}"
BIN="${2:-$ROOT/NVIDIA/build/bench/bench_matmul}"
OUT="${3:-$ROOT/results/$(date +%Y%m%d_%H%M%S)_$MODE}"
case "$MODE" in references|naive|tiled|registers|core) ;; *)
  echo 'Usage: run_experiments.sh [references|naive|tiled|registers|core] [bench_binary] [new_output_dir]' >&2;exit 2;; esac
[[ -x "$BIN" ]] || { echo "Build bench_matmul first: $BIN" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "Output directory already exists; choose a new one: $OUT" >&2;exit 2; }
mkdir -p "$OUT"
# Fixed thread budget for the CPU BLAS baseline; this is not a GPU setting.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
{
  date -Is
  uname -a
  command -v lscpu >/dev/null && lscpu || true
  command -v nvidia-smi >/dev/null && nvidia-smi || true
  command -v nvcc >/dev/null && nvcc --version || true
} > "$OUT/system.txt" 2>&1
for n in 256 512 1024 2048; do
  "$BIN" --impl references --m "$n" --n "$n" --k "$n" --csv "$OUT/raw.csv"
  [[ "$MODE" == references ]] && continue
  for tile in 8 16 32; do
    for impl in naive tiled registers; do
      [[ "$MODE" == core || "$MODE" == "$impl" ]] || continue
      "$BIN" --impl "$impl" --m "$n" --n "$n" --k "$n" --tile "$tile" --csv "$OUT/raw.csv"
    done
  done
  if [[ "$MODE" == registers || "$MODE" == core ]]; then
    "$BIN" --impl registers --m "$n" --n "$n" --k "$n" --tile 16 --reg-m 4 --reg-n 4 --csv "$OUT/raw.csv"
    "$BIN" --impl registers --m "$n" --n "$n" --k "$n" --tile 32 --reg-m 4 --reg-n 4 --csv "$OUT/raw.csv"
  fi
done
python3 "$ROOT/scripts/summarize.py" "$OUT/raw.csv" --output "$OUT/summary.csv"
echo "Results saved to: $OUT"
