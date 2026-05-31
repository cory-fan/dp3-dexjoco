#!/usr/bin/env bash
set -euo pipefail

# Replay recorded hammer_nail raw demo actions through the DP3 DexJoCoEnv wrapper
# and render one MP4 per demo. The raw replay.zarr is the source of truth for
# initial state and actions; actions are converted to DP3 rotvec format on the fly.
# Usage: bash scripts/replay_dp3_hammer_nail_dataset.sh [demo_indices_csv] [max_steps] [output_dir] [raw_root]
# Example: bash scripts/replay_dp3_hammer_nail_dataset.sh 0,1,2 -1 outputs/dp3_hammer_nail_dataset_replay_videos

demo_indices_csv=${1:-0,1,2}
max_steps=${2:--1}
output_dir=${3:-outputs/dp3_hammer_nail_dataset_replay_videos}
raw_root=${4:-data/dexjoco_raw/dexjoco_raw_datasets/hammer_nail}

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-/home/cyf5/.conda/envs/dp3/bin/python}"

cd "${repo_root}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

"${python_bin}" -u - "${demo_indices_csv}" "${max_steps}" "${output_dir}" "${raw_root}" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "3D-Diffusion-Policy")

import imageio.v2 as imageio
import numpy as np
import zarr
from scipy.spatial.transform import Rotation

from diffusion_policy_3d.env.dexjoco.dexjoco_wrapper import DexJoCoEnv


def parse_indices(value):
    indices = []
    for item in value.split(","):
        item = item.strip()
        if item:
            indices.append(int(item))
    if not indices:
        raise ValueError("demo_indices_csv did not contain any demo indices")
    return indices


def raw_action_to_dp3_action(action):
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape == (22,):
        return action
    if action.shape != (23,):
        raise ValueError(f"Expected raw hammer_nail action shape (23,) or DP3 shape (22,), got {action.shape}")
    quat_wxyz = action[3:7].astype(np.float64)
    quat_wxyz = quat_wxyz / np.linalg.norm(quat_wxyz)
    rotvec = Rotation.from_quat(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    ).as_rotvec()
    return np.concatenate([action[:3], rotvec, action[7:23]], axis=0).astype(np.float32)


demo_indices = parse_indices(sys.argv[1])
max_steps = int(sys.argv[2])
output_dir = Path(sys.argv[3])
raw_root = Path(sys.argv[4])
output_dir.mkdir(parents=True, exist_ok=True)

raw_paths = sorted(raw_root.glob("*/replay.zarr"))
if not raw_paths:
    raise FileNotFoundError(f"No replay.zarr demos found under {raw_root}")

for demo_idx in demo_indices:
    if demo_idx < 0 or demo_idx >= len(raw_paths):
        raise ValueError(f"Demo index {demo_idx} outside valid range [0, {len(raw_paths)})")

    zarr_path = raw_paths[demo_idx]
    root = zarr.open(str(zarr_path), mode="r")
    raw_actions = np.asarray(root["data"]["action"][:], dtype=np.float32)
    initial_state = np.asarray(root["data"]["state"][0], dtype=np.float32).reshape(-1)
    replay_actions = raw_actions if max_steps < 0 else raw_actions[:max_steps]

    env = DexJoCoEnv(
        task_name="hammer_nail",
        num_points=2048,
        point_camera="ego",
        render_camera="ego",
        randomize=False,
        randomize_dynamics=False,
        control_dt=0.02,
    )
    # Use the same raw-demo state[0] restore source as native DexJoCo replay.
    env.restore_initial_state = initial_state

    try:
        env.reset()
        frames = [env.render()]
        total_reward = 0.0
        saw_success = False
        print(f"\ndemo {demo_idx}: {zarr_path.parent.name}")
        print(f"demo {demo_idx}: replaying {len(replay_actions)} raw actions through DP3 wrapper")

        for i, raw_action in enumerate(replay_actions):
            dp3_action = raw_action_to_dp3_action(raw_action)
            env_action = env._rotvec_action_to_env_action(dp3_action)
            _, reward, done, info = env.step(dp3_action)
            frames.append(env.render())
            total_reward += float(reward)
            success = bool(np.max(info.get("success", info.get("succeed", False))))
            saw_success = saw_success or success
            print(
                f"  step {i:03d}: raw={raw_action.shape}, dp3={dp3_action.shape}, "
                f"env={env_action.shape}, reward={float(reward):.3f}, "
                f"done={done}, success={success}"
            )
            if done:
                break

        video_path = output_dir / f"hammer_nail_demo{demo_idx}_first_{len(frames) - 1}_steps.mp4"
        with imageio.get_writer(video_path, fps=10, macro_block_size=1) as writer:
            for frame in frames:
                writer.append_data(np.asarray(frame, dtype=np.uint8))

        print(f"demo {demo_idx}: total_reward={total_reward:.3f}, saw_success={saw_success}")
        print(f"demo {demo_idx}: wrote {video_path}")
    finally:
        env.close()
PY
