#!/usr/bin/env bash
#SBATCH -A cs551
#SBATCH -p academic
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH -C A30
#SBATCH -t 24:00:00
#SBATCH --mem 12G
#SBATCH --job-name="P4"
#SBATCH -o logs/slurm-%j.out
#SBATCH -e logs/slurm-%j.err

# Activate conda properly
source /home/tfnu/miniconda3/etc/profile.d/conda.sh
conda activate myenv

cd /home/tfnu/DQN-Atari-Breakout

# Run training
python main.py --train_dqn