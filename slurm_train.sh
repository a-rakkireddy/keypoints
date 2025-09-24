#!/bin/bash
#SBATCH --job-name=keypoints-train
#SBATCH --partition=dgx5
#SBATCH --qos=gpu2
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_train_%j.out
#SBATCH --error=slurm_train_%j.err

set -euo pipefail

#############################
# User-configurable section #
#############################
PROJECT_DIR="/home/somdyutiai/avinash/keypoints"
CONDA_ROOT="/home/somdyutiai/Pavan/miniconda3"
ENV_PATH="${CONDA_ROOT}/envs/keypoints-env"

RUN_ID=3
CONFIG="configs/keypoints_celeba.yaml"
CHECKPOINT="data/models/keypoints/F/run_3/checkpoint/"   # leave empty "" to start fresh
DEVICE="cuda:0"                                          # Slurm exposes GPUs inside job
BATCH_SIZE_PER_GPU=16                                    # tune per-GPU batch size

#####################################
# Environment activation and checks #
#####################################
mkdir -p "${PROJECT_DIR}/logs"
echo "[$(date)] Activating conda env: ${ENV_PATH}"
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${ENV_PATH}"

echo "[$(date)] CWD -> ${PROJECT_DIR}"
cd "${PROJECT_DIR}"

echo "[$(date)] Python:"
python -V
python -c "import sys; print('sys.executable=', sys.executable)"
python -c "import torch, os; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available())"

echo "[$(date)] SLURM summary:"
echo "  SLURM_JOB_ID=${SLURM_JOB_ID:-NA}"
echo "  SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-NA}"
echo "  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-NA}"
echo "  SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-NA}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-NA}"

# GPU availability check
GPU_COUNT="$(python - <<'PY'
import torch, os
print(torch.cuda.device_count())
PY
)"
if [[ "${GPU_COUNT}" -lt 1 ]]; then
  echo "ERROR: No GPUs visible inside job (torch.cuda.device_count()=${GPU_COUNT}). Exiting."
  exit 1
fi
echo "[$(date)] Visible GPUs: ${GPU_COUNT}"

# Sanity checks: config, checkpoint, write perms
if [[ ! -f "${CONFIG}" ]]; then
  echo "ERROR: Config not found: ${CONFIG}"
  exit 1
fi
if [[ -n "${CHECKPOINT}" && ! -d "${CHECKPOINT}" ]]; then
  echo "WARN: Checkpoint directory not found: ${CHECKPOINT} (starting without --load)"
  CHECKPOINT=""
fi
TEST_WRITE="${PROJECT_DIR}/logs/.write_test_${SLURM_JOB_ID:-$$}"
touch "${TEST_WRITE}" 2>/dev/null || { echo "ERROR: Cannot write to ${PROJECT_DIR}/logs"; exit 1; }
rm -f "${TEST_WRITE}"

#####################################
# Runtime and NCCL/multiprocess env #
#####################################
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

# NCCL best practices for single-node multi-GPU
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0

# Batch size scaling: effective batch = per-GPU * num-GPUs
EFFECTIVE_BS=$(( BATCH_SIZE_PER_GPU * GPU_COUNT ))
echo "[$(date)] Batch size per GPU: ${BATCH_SIZE_PER_GPU} | Effective batch size: ${EFFECTIVE_BS}"

#####################################
# Informative banner before running #
#####################################
echo "================ RUN INFO ================"
echo "Project dir:        ${PROJECT_DIR}"
echo "Conda env:          ${ENV_PATH}"
echo "Config:             ${CONFIG}"
echo "Checkpoint:         ${CHECKPOINT:-<none>}"
echo "GPUs:               ${GPU_COUNT} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-NA})"
echo "Effective batch:    ${EFFECTIVE_BS}"
echo "=========================================="

#####################################
# Launch training (DataParallel)    #
#####################################
# Notes:
# - Ensure keypoints.py wraps the model with DataParallel when torch.cuda.device_count()>1:
#   if torch.cuda.device_count() > 1: kp_network = torch.nn.DataParallel(kp_network)
#
# - Pass --device cuda:0 (Slurm maps to the first visible GPU; DP uses all)
#
CMD=( python keypoints.py
        --run_id "${RUN_ID}"
        --config "${CONFIG}"
        --device "${DEVICE}"
      )

# tune batch via config or override if your parser supports --batch_size
# CMD+=( --batch_size "${EFFECTIVE_BS}" )

if [[ -n "${CHECKPOINT}" ]]; then
  CMD+=( --load "${CHECKPOINT}" )
fi

echo "[$(date)] Exec: ${CMD[*]}"
"${CMD[@]}"

echo "[$(date)] Job done."