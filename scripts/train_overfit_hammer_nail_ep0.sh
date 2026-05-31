#!/usr/bin/env bash
set -euo pipefail

# Overfit DP3 on the first DexJoCo hammer_nail episode only, logging to W&B online.
# Usage: bash scripts/train_overfit_hammer_nail_ep0.sh [gpu_id] [seed] [num_epochs] [max_train_steps]

gpu_id=${1:-0}
seed=${2:-0}
num_epochs=${3:-1000}
max_train_steps=${4:-null}
exp_name="dexjoco_hammer_nail-dp3-overfit_ep0"
run_dir="/home/cyf5/3D-Diffusion-Policy/outputs/${exp_name}_seed${seed}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
zarr_path="${repo_root}/data/dexjoco_hammer_nail_ego_xyz.zarr"

cd "${repo_root}/3D-Diffusion-Policy"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export WANDB_MODE=online

python train.py --config-name=dp3.yaml \
    task=dexjoco_hammer_nail \
    hydra.run.dir="${run_dir}" \
    exp_name="${exp_name}" \
    task.dataset.zarr_path="${zarr_path}" \
    task.env_runner.restore_initial_state_from_zarr="${zarr_path}" \
    task.env_runner.restore_initial_state_episode=0 \
    task.env_runner.eval_episodes=1 \
    training.debug=false \
    training.seed="${seed}" \
    training.device="cuda:0" \
    training.resume=false \
    training.num_epochs="${num_epochs}" \
    training.max_train_steps="${max_train_steps}" \
    training.rollout_every=1000000 \
    training.checkpoint_every=100 \
    training.sample_every=1 \
    task.dataset.val_ratio=0.0 \
    'task.dataset.train_episode_indices=[0]' \
    dataloader.shuffle=true \
    dataloader.batch_size=64 \
    dataloader.num_workers=4 \
    val_dataloader.num_workers=0 \
    logging.mode=online \
    logging.project=dp3 \
    logging.group="${exp_name}" \
    logging.name="seed${seed}" \
    checkpoint.save_ckpt=true
