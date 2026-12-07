#!/bin/bash
#SBATCH -J video-r1-baseline
#SBATCH -p gh
#SBATCH -N 4
#SBATCH -n 4
#SBATCH -t 4:30:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

# ===========================================================================
# Video-R1 baseline training on TACC Vista GH200 (1 GPU per node), used for
# the efficiency comparison against VIOS (scripts/train_qwen25_vl_efficiency.slurm
# in the repo root).
#
# TEMPORAL=true  -> full Video-R1 (T-GRPO + length reward)
# TEMPORAL=false -> GRPO-only ablation (same hyperparams, temporal-shuffled
#                   rollout/reward disabled)
#
# Uses the colocate-mode-ported vLLM trainer so every rank shares its training
# GPU with a vLLM engine via sleep/wake_up (see README.md).
#
# Usage:  cd <VIOS repo root>/baselines/Video-R1 && sbatch train_video_r1.slurm
# ===========================================================================

# ===== CONFIGURE =====
TEMPORAL=true                          # true = full Video-R1; false = GRPO-only
CONDA_ROOT="$WORK/miniconda3"          # conda installation root
CONDA_ENV="vios"                       # conda environment name
MODEL_PATH="${SLURM_SUBMIT_DIR}/../../models/Qwen2.5-VL-7B-COT-SFT"          # same base as the VIOS run
DATASET_JSON="$SCRATCH/Video-R1-data/Video-R1-260k.json"    # Video-R1 training set
DATASET_PATH="$SCRATCH/Video-R1-data"                       # media root for the dataset
# =====================

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
MODE=$( [ "$TEMPORAL" = true ] && echo "full" || echo "grpo" )
export RUN_NAME="video-r1-${MODE}-${SLURM_JOB_ID}"
LOG_DIR="${PROJECT_DIR}/logs"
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
export DEBUG_MODE=false

mkdir -p $TRITON_CACHE_DIR $HF_DATASETS_CACHE

# ---------- paths ----------
export MODEL_PATH DATASET_JSON CHECKPOINT_DIR TEMPORAL
export DS_CONFIG="${PROJECT_DIR}/configs/zero3.json"

# The trainer reads media from <working directory>/Video-R1-data/<path>.
ln -sfn "$DATASET_PATH" "${PROJECT_DIR}/Video-R1-data"

# ---------- distributed setup ----------
export MASTER_ADDR=$(scontrol show hostname "$SLURM_NODELIST" | head -n1)
export MASTER_PORT=29501
export WORLD_SIZE=$SLURM_NNODES

echo "=============================================="
echo "Job ID       : $SLURM_JOB_ID"
echo "Nodes        : $SLURM_NNODES"
echo "Total GPUs   : $WORLD_SIZE"
echo "Master       : $MASTER_ADDR:$MASTER_PORT"
echo "Checkpoints  : $CHECKPOINT_DIR"
echo "Temporal     : $TEMPORAL"
echo "=============================================="

# Per-rank vLLM cache prevents a torch_compile race across MPI ranks
# (shared cache → SyntaxError on import).
ibrun -np ${WORLD_SIZE} bash -c '
export RANK=$OMPI_COMM_WORLD_RANK
export LOCAL_RANK=0
export VLLM_CACHE_ROOT=/tmp/vllm_cache_${OMPI_COMM_WORLD_RANK}
mkdir -p $VLLM_CACHE_ROOT
python -u src/open_r1/grpo.py \
    --use_vllm true \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name "$DATASET_JSON" \
    --output_dir "$CHECKPOINT_DIR" \
    --bf16 true \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing true \
    --learning_rate 1e-6 \
    --lr_scheduler_type cosine \
    --weight_decay 0.01 \
    --num_train_epochs 1 \
    --exit_after_steps 1000 \
    --max_prompt_length 16384 \
    --max_completion_length 768 \
    --min_pixels 3136 \
    --max_pixels 501760 \
    --beta 0.04 \
    --temperature 1.0 \
    --num_generations 8 \
    --generation_batch_size 8 \
    --max_grad_norm 5.0 \
    --temporal "$TEMPORAL" \
    --len_control true \
    --vllm_gpu_memory_utilization 0.5 \
    --attn_implementation flash_attention_2 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_only_model false \
    --report_to wandb \
    --run_name "$RUN_NAME" \
    --deepspeed "$DS_CONFIG"
'

echo "Training finished: $(date)"
