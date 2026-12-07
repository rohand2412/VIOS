#!/bin/bash
#SBATCH -J vios-eval-preprocess
#SBATCH -p gh
#SBATCH -N 8
#SBATCH -n 8
#SBATCH -t 0:55:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

# ===========================================================================
# Eval preprocessing: decode benchmark videos into the per-rank pickle cache.
# Run once per model family (the cache is keyed on the family's vision
# scheme); every eval of that family then reuses it.
#
# Usage:  cd <VIOS repo root> && sbatch scripts/preprocess.slurm
# ===========================================================================

# ===== CONFIGURE =====
MODEL_FAMILY="qwen2.5-vl"              # qwen2.5-vl | internvl2.5
CONDA_ROOT="$WORK/miniconda3"          # conda installation root
CONDA_ENV="vios"                       # conda environment name
# Comma-separated bench list; empty = all from ALL_BENCHMARKS in eval/config.py
BENCHMARKS=""
# qwen2.5-vl only: model whose image_processor config keys the videos cache.
# Empty = default from eval/config.py. The whole Qwen2.5-VL family shares one
# hash, so one preprocess run covers all models of the family.
PROCESSOR_PATH=""
# =====================

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
LOG_DIR="${PROJECT_DIR}/logs/eval/preprocess"

mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/launch_${SLURM_JOB_ID}.out" 2> "${LOG_DIR}/launch_${SLURM_JOB_ID}.err"

cd "$PROJECT_DIR"

# ---------- environment ----------
module load gcc/13.2.0 cuda/12.4
eval "$("${CONDA_ROOT}/bin/conda" shell.bash hook)"
conda activate "$CONDA_ENV"

export CUDA_HOME=$TACC_CUDA_DIR
export DECORD_EOF_RETRY_MAX=20480
# qwen2.5-vl vision budget (read by eval/qwen_vl_utils at import; part of the
# cache hash). Inert for internvl2.5.
export VIDEO_MAX_PIXELS_PER_FRAME=$((256 * 28 * 28))
export FPS_MAX_FRAMES=32

export WORLD_SIZE=$SLURM_NNODES
export MODEL_FAMILY PROCESSOR_PATH BENCHMARKS

echo "=============================================="
echo "Job ID    : $SLURM_JOB_ID"
echo "Nodes     : $SLURM_NNODES"
echo "Family    : $MODEL_FAMILY"
echo "Processor : ${PROCESSOR_PATH:-<default>}"
echo "BENCHMARKS: ${BENCHMARKS:-<all>}"
echo "=============================================="

# ---------- launch ----------
ibrun -np ${WORLD_SIZE} bash -c '
export RANK=$OMPI_COMM_WORLD_RANK
LOG="'"$LOG_DIR"'/rank_${RANK}.log"
PROC_ARG=""
[ -n "$PROCESSOR_PATH" ] && PROC_ARG="--processor_path $PROCESSOR_PATH"
BENCH_ARG=""
[ -n "$BENCHMARKS" ] && BENCH_ARG="--benchmarks $BENCHMARKS"
python -u eval/preprocess.py --model_family "$MODEL_FAMILY" $PROC_ARG $BENCH_ARG > "$LOG" 2>&1
'

echo "Preprocess finished: $(date)"
