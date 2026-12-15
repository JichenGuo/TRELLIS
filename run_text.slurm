#!/bin/bash
#SBATCH --job-name=train_synthetic_data
#SBATCH --partition=gpu_ampere
#SBATCH --gres=gpu:a100:1
#SBATCH --account=deepl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jichen.guo@dfki.de
#SBATCH --chdir=/mnt/beegfs/home/jguo/projects/TRELLIS
#SBATCH --output=/mnt/beegfs/home/jguo/projects/TRELLIS/HPC_outputs/slurm_%j.out
#SBATCH --error=/mnt/beegfs/home/jguo/projects/TRELLIS/HPC_outputs/slurm_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname)"
singularity --version
if [[ $# -eq 0 ]]; then
    set -- --prompt "A realistic 3D scene of a cross-border logistics corridor featuring multiple congested lanes of freight trucks, customs inspection booths, border control facilities, cargo inspection areas, access roads, and truck parking zones. Accurate road geometry, realistic vehicle proportions, textured surfaces, and an elevated aerial viewpoint." --name scene_003_v2 --output-dir Trellis_text_outputs/scene_003_v2
fi
exec bash run_text.sh "$@"
