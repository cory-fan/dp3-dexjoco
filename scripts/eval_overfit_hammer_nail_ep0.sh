#!/usr/bin/env bash
set -euo pipefail

# Evaluate the hammer_nail episode-0 overfit run from the recorded episode-0 initial state.
# Usage: bash scripts/eval_overfit_hammer_nail_ep0.sh [gpu_id] [seed]

gpu_id=${1:-0}
seed=${2:-0}
exp_name="dexjoco_hammer_nail-dp3-overfit_ep0"
run_dir="/home/cyf5/3D-Diffusion-Policy/outputs/${exp_name}_seed${seed}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
zarr_path="${repo_root}/data/dexjoco_hammer_nail_ego_xyz.zarr"

cd "${repo_root}/3D-Diffusion-Policy"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${gpu_id}"

python eval.py --config-name=dp3.yaml \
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
    logging.mode=offline \
    checkpoint.save_ckpt=false
