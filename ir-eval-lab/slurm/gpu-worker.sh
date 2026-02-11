#!/bin/bash -l
#SBATCH --job-name=ir-eval-gpu-worker
#SBATCH --cluster=ub-hpc
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus-per-node=2
#SBATCH --constraint=H100
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=/vscratch/%g/ir-eval-lab/logs/worker-%j.out
#SBATCH --error=/vscratch/%g/ir-eval-lab/logs/worker-%j.err

export IR_EVAL_HOME="/vscratch/${SLURM_JOB_ACCOUNT}/ir-eval-lab"
export HF_HOME="${IR_EVAL_HOME}/models/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"
export TORCH_HOME="${IR_EVAL_HOME}/models/torch"
export TMPDIR="${SLURMTMPDIR}"
export IR_EVAL_SCRATCH="${SLURMTMPDIR}/ir-eval"

mkdir -p "${IR_EVAL_SCRATCH}"

echo "=== IR EVAL GPU WORKER ==="
echo "Node: $(hostname)"
echo "Job:  ${SLURM_JOB_ID}"
echo "Port: 9000 (127.0.0.1 only)"
echo "Tunnel: ssh -L 9000:$(hostname):9000 ${USER}@vortex.ccr.buffalo.edu"
echo "Token: set IR_EVAL_TOKEN env var"
echo "Wall:  $(squeue -j ${SLURM_JOB_ID} -h -o '%l')"
echo "=========================="

# NOTE: no --wall-seconds arg. Worker reads SLURM_JOB_END_TIME directly.
apptainer exec --nv \
    --bind "${IR_EVAL_HOME}:${IR_EVAL_HOME}" \
    --bind "${SLURMTMPDIR}:${SLURMTMPDIR}" \
    "${IR_EVAL_HOME}/containers/ir-eval-worker.sif" \
    python -m gpu_worker.server \
        --host 127.0.0.1 \
        --port 9000 \
        --log-file "${IR_EVAL_HOME}/logs/worker-${SLURM_JOB_ID}.log"
