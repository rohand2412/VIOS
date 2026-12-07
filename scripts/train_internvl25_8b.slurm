#!/bin/bash
#SBATCH -J vios-internvl25-8b
#SBATCH -p gh
#SBATCH -N 8
#SBATCH -n 8
#SBATCH -t 6:00:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

# ===========================================================================
# VIOS training — InternVL2.5-8B on TACC Vista GH200 (1 GPU per node).
#
# Ports the main Qwen2.5-VL config (gap gate, 100 steps) to the
# HF-converted InternVL2_5-8B-HF (see tools/convert_internvl25_to_hf.py), with
# complen 4096 (backward OOMs at 8192: global-max padded batches of
# 8x16.8k-token seqs) and 32 video frames (256 tok each; max_model_length
# 20480). vLLM util 0.55: the sleeping KV reservation persists as an
# allocator high-water mark, and util 0.6 OOM'd on a long-completion batch.
#
# Uses configs/zero3_offload.json (CPU optimizer offload).
#
# Usage:  cd <VIOS repo root> && sbatch scripts/train_internvl25_8b.slurm
# ===========================================================================

# ===== CONFIGURE =====
RUN_TAG="internvl25-8b"
CONDA_ROOT="$WORK/miniconda3"          # conda installation root
CONDA_ENV="vios"                       # conda environment name
MODEL_PATH="${SLURM_SUBMIT_DIR}/models/InternVL2_5-8B-HF"              # from tools/convert_internvl25_to_hf.py --size 8b
DATASET_JSON="$SCRATCH/Video-R1-data/Video-R1-260k.json"    # training set
DATASET_PATH="$SCRATCH/Video-R1-data"                       # media root for the dataset
MASTER_PORT=29550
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
# Training reads videos with decord (InternVL-native frame sampling)
export DECORD_EOF_RETRY_MAX=20480

mkdir -p $TRITON_CACHE_DIR $HF_DATASETS_CACHE

# DeepSpeed JIT-compiles cpu_adam (needed for offload_optimizer=cpu).
# TACC's cuda/12.4 module on aarch64 ships only cudart+npp, so the build
# can't find -lcurand. The conda env has only libcurand.so.10, so link
# libcurand.so to it. Add it to LIBRARY_PATH (build) and LD_LIBRARY_PATH
# (runtime). Also redirect the torch_extensions JIT cache to /tmp.
NV_LIB_BASE="${CONDA_ROOT}/envs/${CONDA_ENV}/lib/python3.12/site-packages/nvidia"
ln -sf libcurand.so.10 "${NV_LIB_BASE}/curand/lib/libcurand.so"
export LIBRARY_PATH="${NV_LIB_BASE}/curand/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="${NV_LIB_BASE}/curand/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR="/tmp/torch_extensions_${USER}"
mkdir -p "$TORCH_EXTENSIONS_DIR"

# ---------- paths ----------
export MODEL_PATH DATASET_JSON DATASET_PATH CHECKPOINT_DIR
export DS_CONFIG="${PROJECT_DIR}/configs/zero3_offload.json"

# ---------- distributed setup ----------
export MASTER_ADDR=$(scontrol show hostname "$SLURM_NODELIST" | head -n1)
export MASTER_PORT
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
ibrun -np ${WORLD_SIZE} bash -c "
export RANK=\$OMPI_COMM_WORLD_RANK
export LOCAL_RANK=0
export VLLM_CACHE_ROOT=/tmp/vllm_cache_\${OMPI_COMM_WORLD_RANK}
mkdir -p \$VLLM_CACHE_ROOT
# Re-export inside the per-rank shell since OpenMPI may not forward these.
export LIBRARY_PATH='${LIBRARY_PATH}'
export LD_LIBRARY_PATH='${LD_LIBRARY_PATH}'
export TORCH_EXTENSIONS_DIR='${TORCH_EXTENSIONS_DIR}'
# Reduce CUDA-allocator fragmentation: lets PyTorch grow/shrink reserved
# segments rather than holding stranded blocks. PyTorch 2.10 renamed the
# var from PYTORCH_CUDA_ALLOC_CONF to PYTORCH_ALLOC_CONF.
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -u src/train.py \
    --model_family internvl2.5 \
    --model_name_or_path \"\$MODEL_PATH\" \
    --dataset_name \"\$DATASET_JSON\" \
    --dataset_path \"\$DATASET_PATH\" \
    --output_dir \"\$CHECKPOINT_DIR\" \
    --bf16 true \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing true \
    --learning_rate 2e-6 \
    --lr_scheduler_type cosine \
    --weight_decay 0.01 \
    --warmup_ratio 0.0 \
    --num_train_epochs 1 \
    --exit_after_steps 100 \
    --max_completion_length 4096 \
    --beta 0.5 \
    --temperature 1.1 \
    --top_k 20 \
    --ema_teacher \
    --max_grad_norm 5.0 \
    --vllm_gpu_memory_utilization 0.55 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_only_model false \
    --report_to wandb \
    --run_name \"\$RUN_NAME\" \
    --deepspeed \"\$DS_CONFIG\" \
    --contrastive_weight 0.5 \
    --gate
"

echo "Training finished: $(date)"
