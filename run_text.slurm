#!/bin/bash
#SBATCH --job-name=trellis_text
#SBATCH --partition=gpu_ampere
#SBATCH --gres=gpu:a100:1
#SBATCH --account=deepl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=trellis_text_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname)"
singularity --version
if [[ $# -eq 0 ]]; then
    set -- --prompt "A container in the port" --name container_001 --output-dir Trellis_text_outputs
fi
exec bash run_text.sh "$@"
