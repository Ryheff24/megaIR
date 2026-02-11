#!/bin/bash
# scripts/connect-hpc.sh — autossh with auto-reconnect + node range expansion

set -e

CCR_USER="${CCR_USER:?Set CCR_USER env var}"
CCR_HOST="vortex.ccr.buffalo.edu"

JOB_INFO=$(ssh ${CCR_USER}@${CCR_HOST} \
    "squeue -u ${CCR_USER} --name=ir-eval-gpu-worker -h -o '%i %N'" 2>/dev/null | head -1)

if [ -z "$JOB_INFO" ]; then
    echo "ERROR: No ir-eval-gpu-worker job running."
    echo "Submit: ssh ${CCR_USER}@${CCR_HOST} 'sbatch /vscratch/.../slurm/gpu-worker.sh'"
    exit 1
fi

JOB=$(echo "$JOB_INFO" | awk '{print $1}')
RAW_NODES=$(echo "$JOB_INFO" | awk '{print $2}')

# Expand compressed node ranges (e.g. cpn-h21-[32-33] → cpn-h21-32)
NODE=$(ssh ${CCR_USER}@${CCR_HOST} \
    "scontrol show hostnames ${RAW_NODES}" 2>/dev/null | head -1)

if [ -z "$NODE" ]; then
    echo "ERROR: Could not resolve node from '${RAW_NODES}'"
    exit 1
fi

echo "Worker: node=${NODE}, job=${JOB}"
echo "Starting autossh tunnel: localhost:9000 → ${NODE}:9000"

export AUTOSSH_GATETIME=0
autossh -M 0 -N \
    -o "ServerAliveInterval=15" \
    -o "ServerAliveCountMax=3" \
    -o "ExitOnForwardFailure=yes" \
    -L 9000:${NODE}:9000 \
    ${CCR_USER}@${CCR_HOST}
