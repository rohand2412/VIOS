#!/bin/bash
#SBATCH -J vios-efficiency
#SBATCH -p gh
#SBATCH -N 4
#SBATCH -n 4
#SBATCH -t 4:00:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

# ===========================================================================
# VIOS efficiency-comparison run — Qwen2.5-VL-7B on TACC Vista GH200
# (1 GPU per node). Same VIOS config as the main run (T=1.1, beta=0.5, EMA
# teacher, gating contrastive) but with bs=1, lr=1e-6 to match the baseline's
# launch config for a fair side-by-side comparison (see baselines/).
#
# --log_efficiency_metrics logs per-microbatch token counters;
# convert them to FLOPs offline with tools/compute_flops.py (requires
# --logging_steps 1, which this script sets).
#
# Usage:  cd <VIOS repo root> && sbatch scripts/train_qwen25_vl_efficiency.slurm
# ===========================================================================

# ===== CONFIGURE =====
RUN_TAG="efficiency"
CONDA_ROOT="$WORK/miniconda3"          # conda installation root
CONDA_ENV="vios"                       # conda environment name
MODEL_PATH="${SLURM_SUBMIT_DIR}/models/Qwen2.5-VL-7B-COT-SFT"          # see README: COT-SFT checkpoint + config patches
DATASET_JSON="$SCRATCH/Video-R1-data/Video-R1-260k.json"    # training set
DATASET_PATH="$SCRATCH/Video-R1-data"                       # media root for the dataset
# =====================

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
export RUN_NAME="vios-${RUN_TAG}-${SLURM_JOB_ID}"
LOG_DIR="${PROJECT_DIR}/logs/train"
CHECKPOINT_DIR="${PROJECT_DIR}/checkpoints/${RUN_NAME}"

mkdir -p "$LOG_DIR" "$CHECKPOINT_DIR"
exec > "${LOG_DIR}/${RUN_NAME}.out" 2> "${LOG_DIR}/${RUN_NAME}.err"

cd "$PROJECT_DIR"

# ---------- environment ----------
module load gcc/13.2.0 cuda/12.4
eval "$("${CONDA_ROOT}/bin/conda" shell.bash hook)"
conda activate "$CONDA_ENV"

export PYTHONPATH=src
export TRITON_CACHE_DIR=/tmp/triton_cache
export CUDA_HOME=$TACC_CUDA_DIR
export HF_DATASETS_CACHE=/tmp/hf_datasets_cache
export WANDB_PROJECT=vios
export DECORD_EOF_RETRY_MAX=20480

mkdir -p $TRITON_CACHE_DIR $HF_DATASETS_CACHE

# ---------- paths (exported so ibrun children inherit them) ----------
export MODEL_PATH DATASET_JSON DATASET_PATH CHECKPOINT_DIR
export DS_CONFIG="${PROJECT_DIR}/configs/zero3.json"

# ---------- distributed setup ----------
export MASTER_ADDR=$(scontrol show hostname "$SLURM_NODELIST" | head -n1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NNODES

echo "=============================================="
echo "Job ID       : $SLURM_JOB_ID"
echo "Nodes        : $SLURM_NNODES"
echo "Total GPUs   : $WORLD_SIZE"
echo "Master       : $MASTER_ADDR:$MASTER_PORT"
echo "Checkpoints  : $CHECKPOINT_DIR"
echo "=============================================="

# ---------- training ----------
# Per-rank VLLM_CACHE_ROOT avoids a torch_compile cache race across MPI ranks.
ibrun -np ${WORLD_SIZE} bash -c '
export RANK=$OMPI_COMM_WORLD_RANK
export LOCAL_RANK=0
export VLLM_CACHE_ROOT=/tmp/vllm_cache_${OMPI_COMM_WORLD_RANK}
mkdir -p $VLLM_CACHE_ROOT
python -u src/train.py \
    --model_family qwen2.5-vl \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name "$DATASET_JSON" \
    --dataset_path "$DATASET_PATH" \
    --output_dir "$CHECKPOINT_DIR" \
    --bf16 true \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing true \
    --learning_rate 1e-6 \
    --lr_scheduler_type cosine \
    --weight_decay 0.01 \
    --warmup_ratio 0.0 \
    --num_train_epochs 1 \
    --exit_after_steps 110 \
    --max_completion_length 768 \
    --min_pixels 3136 \
    --max_pixels 501760 \
    --beta 0.5 \
    --temperature 1.1 \
    --top_k 20 \
    --ema_teacher \
    --max_grad_norm 5.0 \
    --vllm_gpu_memory_utilization 0.5 \
    --logging_steps 1 \
    --save_steps 10 \
    --save_only_model false \
    --report_to wandb \
    --run_name "$RUN_NAME" \
    --deepspeed "$DS_CONFIG" \
    --contrastive_weight 0.5 \
    --gate \
    --log_efficiency_metrics
'

echo "Training finished: $(date)"
