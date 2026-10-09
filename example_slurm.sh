#!/bin/bash
# Example SLURM job: GEOM-Drugs stage-1 training on four GPUs. Submit from the repository root:
#   sbatch example_slurm.sh
# A one-GPU job requests one GPU and runs: python run.py --gpu "$CUDA_VISIBLE_DEVICES" ...
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --time=72:00:00

eval "$(conda shell.bash hook)" && conda activate hifm-semla
# Start run.py once with the GPUs SLURM assigned; it launches the four training processes itself.
python run.py --gpus "$CUDA_VISIBLE_DEVICES" semla-geom train --config semlaflow/configs/geom/stage1.json
