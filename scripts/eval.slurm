#!/bin/bash
#SBATCH -J vios-eval
#SBATCH -p gh
#SBATCH -N 8
#SBATCH -n 8
#SBATCH -t 3:00:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

# ===========================================================================
# Benchmark eval: per-rank vLLM inference over the preprocessed cache, then
# aggregation into one JSON per benchmark. Requires
# scripts/preprocess.slurm to have been run for the same MODEL_FAMILY.
#
# Usage:  cd <VIOS repo root> && sbatch scripts/eval.slurm
# View results afterwards with: python eval/print_results.py <FILE_NAME>
# ===========================================================================

# ===== CONFIGURE =====
MODEL_PATH="${SLURM_SUBMIT_DIR}/models/Qwen2.5-VL-7B-COT-SFT"   # model or checkpoint dir
FILE_NAME="my-run"                     # run label (names the results folder)
MODEL_FAMILY="qwen2.5-vl"              # qwen2.5-vl | internvl2.5
CONDA_ROOT="$WORK/miniconda3"          # conda installation root
CONDA_ENV="vios"                       # conda environment name
# Comma-separated bench list; empty = all from ALL_BENCHMARKS in eval/config.py
# (12 video benchmarks).
BENCHMARKS=""
# =====================

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
LOG_DIR="${PROJECT_DIR}/logs/eval/${FILE_NAME}"

mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/launch_${SLURM_JOB_ID}.out" 2> "${LOG_DIR}/launch_${SLURM_JOB_ID}.err"

cd "$PROJECT_DIR"

# ---------- environment ----------
module load gcc/13.2.0 cuda/12.4
eval "$("${CONDA_ROOT}/bin/conda" shell.bash hook)"
conda activate "$CONDA_ENV"

export CUDA_HOME=$TACC_CUDA_DIR
export DECORD_EOF_RETRY_MAX=20480
# qwen2.5-vl vision budget (must match the preprocess run). Inert for internvl2.5.
export VIDEO_MAX_PIXELS_PER_FRAME=$((256 * 28 * 28))
export FPS_MAX_FRAMES=32
export VLLM_WORKER_MULTIPROC_METHOD=spawn

export WORLD_SIZE=$SLURM_NNODES
export MODEL_PATH FILE_NAME MODEL_FAMILY BENCHMARKS

# Optional --benchmarks arg; empty = all from ALL_BENCHMARKS in config.py
BENCH_ARG=""
[ -n "$BENCHMARKS" ] && BENCH_ARG="--benchmarks $BENCHMARKS"

echo "=============================================="
echo "Job ID    : $SLURM_JOB_ID"
echo "Nodes     : $SLURM_NNODES"
echo "MODEL_PATH: $MODEL_PATH"
echo "FAMILY    : $MODEL_FAMILY"
echo "FILE_NAME : $FILE_NAME"
echo "BENCHMARKS: ${BENCHMARKS:-<all>}"
echo "=============================================="

# ---------- phase 1: per-rank vLLM shards ----------
# Per-rank VLLM_CACHE_ROOT avoids a torch_compile cache race across MPI ranks.
ibrun -np ${WORLD_SIZE} bash -c '
export RANK=$OMPI_COMM_WORLD_RANK
export VLLM_CACHE_ROOT=/tmp/vllm_cache_${RANK}
mkdir -p $VLLM_CACHE_ROOT
LOG="'"$LOG_DIR"'/rank_${RANK}.log"
python -u eval/run_eval.py \
    --mode shard \
    --model_path "$MODEL_PATH" \
    --model_family "$MODEL_FAMILY" \
    --file_name "$FILE_NAME" \
    '"$BENCH_ARG"' \
    > "$LOG" 2>&1
'

# ---------- phase 2: aggregate shards into one JSON per bench ----------
echo "Aggregating..."
python -u eval/run_eval.py \
    --mode aggregate \
    --file_name "$FILE_NAME" \
    --world_size "$WORLD_SIZE" \
    $BENCH_ARG

echo "Eval finished: $(date)"
echo "Results: see eval/config.py RESULTS_DIR (${VIOS_EVAL_RUNS_DIR:-<repo>/eval-runs}/results/${FILE_NAME}/)"
