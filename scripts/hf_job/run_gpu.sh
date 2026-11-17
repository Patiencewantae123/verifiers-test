#!/usr/bin/env bash
# Stage 1 scoring inside a Hugging Face GPU Job; started by scripts/06_hf_gpu.py.
#
# The job's bucket is mounted at /b: /b/inputs holds this repo's code and data (staged by
# 06_hf_gpu.py), and /b/out/<label> receives the score cache, the log and the run folders.
#
#   run_gpu.sh <label> <per-class sizes> <verifiers> [<per-class sizes> <verifiers> ...]
#
# Each (sizes, verifiers) pair is one scripts/01_diagnose.py run. The score cache is copied
# to the bucket every 15 minutes and at the end, so a job that hits its timeout keeps every
# evaluation set it finished.
set -uo pipefail

LABEL="$1"
shift
OUT="/b/out/$LABEL"
mkdir -p "$OUT" /work
cp -r /b/inputs/. /work/
cd /work
LOG=/work/job.log
exec > >(tee -a "$LOG") 2>&1

export PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
echo "== $LABEL started $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
python --version

has_cuda() { python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; }
pip install --no-cache-dir -q -r scripts/hf_job/requirements-gpu.txt || exit 2
if ! has_cuda; then
  # The default wheel's CUDA may be newer than the driver; try PyTorch's CUDA 12.8 and 12.6 builds.
  for cuda in cu128 cu126; do
    echo "CUDA not usable with the default torch wheel; trying $cuda"
    pip install --no-cache-dir -q --force-reinstall torch==2.15.0 \
      --index-url "https://download.pytorch.org/whl/$cuda" && has_cuda && break
  done
fi
has_cuda || { echo "No usable CUDA device; stopping before any scoring."; exit 3; }
pip install --no-cache-dir -q --no-deps -e . || exit 2
python -c "import torch, transformers; print('GPU', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| transformers', transformers.__version__)"

snapshot() {
  python - "$OUT" <<'PY'
import os, shutil, sqlite3, sys

out = sys.argv[1]
if os.path.exists("results/score_cache.sqlite3"):
    source = sqlite3.connect("results/score_cache.sqlite3", timeout=60)
    target = sqlite3.connect("/tmp/score_cache_snapshot.sqlite3")
    source.backup(target)  # consistent copy while the run keeps writing
    target.close()
    source.close()
    shutil.copyfile("/tmp/score_cache_snapshot.sqlite3", os.path.join(out, "score_cache.sqlite3"))
PY
  cp "$LOG" "$OUT/job.log"
}
( while sleep 900; do snapshot; done ) &
SNAPSHOTS=$!

status=0
while [ "$#" -ge 2 ]; do
  sizes="$1"
  only="$2"
  shift 2
  echo "== 01_diagnose --per-class $sizes --only $only"
  python -X utf8 scripts/01_diagnose.py --per-class "$sizes" --only "$only" || status=$?
done

kill "$SNAPSHOTS" 2>/dev/null
snapshot
mkdir -p "$OUT/runs"
cp -r results/01_diagnose_* "$OUT/runs/" 2>/dev/null
echo "== $LABEL finished $(date -u +%FT%TZ), exit status $status"
cp "$LOG" "$OUT/job.log"
exit "$status"
