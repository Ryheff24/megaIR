#!/bin/bash -l
#SBATCH --job-name=ir-eval-embed-corpus
#SBATCH --cluster=ub-hpc
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus-per-node=2
#SBATCH --constraint=H100
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=/vscratch/%g/ir-eval-lab/logs/embed-%j.out
#SBATCH --error=/vscratch/%g/ir-eval-lab/logs/embed-%j.err

export IR_EVAL_HOME="/vscratch/${SLURM_JOB_ACCOUNT}/ir-eval-lab"
export HF_HOME="${IR_EVAL_HOME}/models/huggingface"
export TMPDIR="${SLURMTMPDIR}"

MODEL=${1:-"Alibaba-NLP/qwen3-embedding-8b"}

apptainer exec --nv \
    --bind "${IR_EVAL_HOME}:${IR_EVAL_HOME}" \
    --bind "${SLURMTMPDIR}:${SLURMTMPDIR}" \
    "${IR_EVAL_HOME}/containers/ir-eval-worker.sif" \
    python -m gpu_worker.embed_corpus \
        --model "${MODEL}" \
        --corpus "${IR_EVAL_HOME}/data/msmarco/collection.tsv" \
        --output "${IR_EVAL_HOME}/embeddings/$(echo ${MODEL} | tr '/' '--')" \
        --batch-size 256 \
        --checkpoint-every 10000 \
        --precision float16 \
        --num-gpus 2
