#!/usr/bin/env bash
set -euo pipefail

# Roll out the hammer_nail episode-0 overfit checkpoint from the recorded
# episode-0 initial state and write an MP4 to the run output directory.
# Usage: bash scripts/rollout_overfit_hammer_nail_ep0_latest.sh [gpu_id] [seed]

gpu_id=${1:-0}
seed=${2:-0}
exp_name="dexjoco_hammer_nail-dp3-overfit_ep0"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
zarr_path="${repo_root}/data/dexjoco_hammer_nail_ego_xyz.zarr"
run_dir="/home/cyf5/3D-Diffusion-Policy/outputs/${exp_name}_seed${seed}"
video_path="${run_dir}/rollout_latest.mp4"
ckpt_path="${run_dir}/checkpoints/latest.ckpt"
legacy_ckpt_path="/home/cyf5/data/outputs/${exp_name}_seed${seed}/checkpoints/latest.ckpt"

if [[ ! -f "${ckpt_path}" ]]; then
    if [[ -f "${legacy_ckpt_path}" ]]; then
        mkdir -p "${run_dir}/checkpoints"
        ln -sfn "${legacy_ckpt_path}" "${ckpt_path}"
    else
        echo "Missing checkpoint: ${ckpt_path}" >&2
        echo "Also checked legacy checkpoint: ${legacy_ckpt_path}" >&2
        exit 1
    fi
fi

cd "${repo_root}/3D-Diffusion-Policy"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export WANDB_MODE=offline

python eval.py --config-name=dp3.yaml \
    task=dexjoco_hammer_nail \
    hydra.run.dir="${run_dir}" \
    exp_name="${exp_name}" \
    task.dataset.zarr_path="${zarr_path}" \
    task.env_runner.restore_initial_state_from_zarr="${zarr_path}" \
    task.env_runner.restore_initial_state_episode=0 \
    task.env_runner.eval_episodes=1 \
    +task.env_runner.video_path="${video_path}" \
    training.debug=false \
    training.seed="${seed}" \
    training.device="cuda:0" \
    logging.mode=offline \
    logging.name="rollout_latest_seed${seed}" \
    checkpoint.save_ckpt=false

echo "Loaded checkpoint: ${ckpt_path}"
echo "Rendered video: ${video_path}"
echo "Offline W&B rollout output: ${run_dir}/wandb"
