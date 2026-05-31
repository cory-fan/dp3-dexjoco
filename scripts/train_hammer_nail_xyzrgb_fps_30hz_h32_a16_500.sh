#!/usr/bin/env bash
set -euo pipefail

# Full DP3 training on the FPS-sampled XYZRGB DexJoCo hammer_nail dataset.
# - 30 Hz policy/env control to match the raw DexJoCo timestamps
# - prediction horizon 32
# - execute 16 predicted actions per policy call
# - 500 epochs
# - no validation holdout
# - evaluation every 50 epochs on 10 fixed seeds
# Usage: bash scripts/train_hammer_nail_xyzrgb_fps_30hz_h32_a16_500.sh [gpu_id] [train_seed]

gpu_id=${1:-0}
seed=${2:-0}
num_epochs=500
control_dt="0.03333333333333333"
exp_name="dexjoco_hammer_nail-dp3-xyzrgb-fps_30hz_h32_a16_500ep"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
zarr_path="${repo_root}/data/dexjoco_hammer_nail_ego_xyzrgb_fps.zarr"
run_dir="${repo_root}/outputs/${exp_name}_seed${seed}"

if [[ ! -d "${zarr_path}" ]]; then
    echo "Missing dataset: ${zarr_path}" >&2
    echo "Convert the DexJoCo data with --point-fields xyzrgb --point-sampling-method fps before launching training." >&2
    exit 1
fi

cd "${repo_root}/3D-Diffusion-Policy"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export WANDB_MODE=online

python train.py --config-name=dp3.yaml \
    task=dexjoco_hammer_nail \
    hydra.run.dir="${run_dir}" \
    exp_name="${exp_name}" \
    task.dataset.zarr_path="${zarr_path}" \
    task.dataset.val_ratio=0.0 \
    task.dataset.max_train_episodes=null \
    task.dataset.train_episode_indices=null \
    task.shape_meta.obs.point_cloud.shape='[2048,6]' \
    policy.use_pc_color=true \
    policy.pointcloud_encoder_cfg.in_channels=6 \
    horizon=32 \
    n_action_steps=16 \
    task.env_runner.num_points=2048 \
    task.env_runner.point_fields=xyzrgb \
    task.env_runner.point_sampling_method=fps_cuda \
    task.env_runner.fps=30 \
    task.env_runner.control_dt="${control_dt}" \
    task.env_runner.env_control_dt="${control_dt}" \
    task.env_runner.eval_episodes=10 \
    task.env_runner.eval_workers=10 \
    '+task.env_runner.eval_seeds=[101,202,303,404,505,606,707,808,909,1001]' \
    training.debug=false \
    training.seed="${seed}" \
    training.device="cuda:0" \
    training.resume=false \
    training.num_epochs="${num_epochs}" \
    training.rollout_every=50 \
    training.checkpoint_every=50 \
    training.sample_every=50 \
    training.val_every=1000000 \
    dataloader.shuffle=true \
    dataloader.batch_size=128 \
    dataloader.num_workers=8 \
    val_dataloader.num_workers=0 \
    logging.mode=online \
    logging.project=dp3 \
    logging.group="${exp_name}" \
    logging.name="seed${seed}" \
    checkpoint.save_ckpt=true \
    checkpoint.save_last_ckpt=true
