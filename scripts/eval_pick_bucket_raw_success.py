#!/usr/bin/env python3
"""Replay raw DexJoCo pick-bucket zarr demos and report success rate."""

import argparse
import random
import sys
from pathlib import Path

import mujoco
import numpy as np
import zarr


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dexjoco" / "dexjoco"))

from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.tasks.state_restorers import restore_initial_state


ALLEGRO_SENSOR_NAMES = [
    "allegro_right/ffj0_pos",
    "allegro_right/ffj1_pos",
    "allegro_right/ffj2_pos",
    "allegro_right/ffj3_pos",
    "allegro_right/mfj0_pos",
    "allegro_right/mfj1_pos",
    "allegro_right/mfj2_pos",
    "allegro_right/mfj3_pos",
    "allegro_right/rfj0_pos",
    "allegro_right/rfj1_pos",
    "allegro_right/rfj2_pos",
    "allegro_right/rfj3_pos",
    "allegro_right/thj0_pos",
    "allegro_right/thj1_pos",
    "allegro_right/thj2_pos",
    "allegro_right/thj3_pos",
]


def state_only_observation(raw_env):
    tcp_pos = raw_env._data.sensor("franka/flange_pos").data
    tcp_quat = raw_env._data.sensor("franka/flange_quat").data
    allegro_qpos = np.array(
        [raw_env._data.sensor(name).data for name in ALLEGRO_SENSOR_NAMES],
        dtype=np.float32,
    )
    return {
        "state": {
            "tcp_pose": np.concatenate([tcp_pos, tcp_quat]),
            "gripper_pose": allegro_qpos,
            "bucket_ori_pose": raw_env.bucket_ori_pose,
            "boxed_food_ori_pose": raw_env.box_food_ori_pose,
            "table_delta_height": np.asarray([raw_env.delta_h], dtype=np.float64),
        },
        "images": {},
    }


def patch_out_rendering(env):
    raw_env = env.unwrapped
    raw_env._prime_rgb_array_renderer = lambda: None
    raw_env._compute_observation = lambda: state_only_observation(raw_env)


def reset_env(env, seed):
    random.seed(seed)
    np.random.seed(seed)
    result = env.reset(seed=seed)
    return result[0] if isinstance(result, tuple) else result


def step_with_recorded_action(env, action):
    raw_env = env.unwrapped
    raw_obs, reward, terminated, truncated, info = raw_env.step(np.asarray(action, dtype=np.float64))
    obs = env.observation(raw_obs)
    return obs, reward, terminated or truncated, info


def load_demo(zarr_path):
    root = zarr.open(str(zarr_path), mode="r")
    actions = np.asarray(root["data"]["action"])
    states = np.asarray(root["data"]["state"])
    if states.ndim == 3 and states.shape[1] == 1:
        states = states[:, 0, :]
    return actions, states


def replay_demo(env, config, zarr_path, seed, max_steps, restore_state):
    actions, states = load_demo(zarr_path)
    obs = reset_env(env, seed)
    if restore_state:
        obs = restore_initial_state(env, "pick_bucket", config, states[0].ravel())

    total = len(actions) if max_steps < 0 else min(max_steps, len(actions))
    last_info = {}
    success_step = None
    for i in range(total):
        obs, reward, done, last_info = step_with_recorded_action(env, actions[i])
        if bool(last_info.get("succeed", False)):
            success_step = i + 1
            break
        if done:
            break
    return success_step is not None, success_step, last_info, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO / "data" / "dexjoco_raw" / "dexjoco_raw_datasets" / "pick_bucket",
    )
    parser.add_argument("--num-demos", type=int, default=-1)
    parser.add_argument("--start", type=int, default=0, help="Start index into sorted replay.zarr list.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--no-restore-state", action="store_true")
    parser.add_argument(
        "--render-observations",
        action="store_true",
        help="Keep RGB/depth observation rendering enabled. Much slower; not needed for success rate.",
    )
    args = parser.parse_args()

    zarr_paths = sorted(args.input_dir.glob("*/replay.zarr"))
    if args.start:
        zarr_paths = zarr_paths[args.start:]
    if args.num_demos >= 0:
        zarr_paths = zarr_paths[: args.num_demos]
    if not zarr_paths:
        raise FileNotFoundError(f"No replay.zarr demos found under {args.input_dir}")

    config = CONFIG_MAPPING["pick_bucket"]()
    env = config.get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=False,
        randomize_dynamics=False,
        seed=args.seed,
    )
    if not args.render_observations:
        patch_out_rendering(env)

    successes = []
    try:
        for idx, zarr_path in enumerate(zarr_paths):
            success, success_step, info, total = replay_demo(
                env,
                config,
                zarr_path,
                seed=args.seed + idx,
                max_steps=args.max_steps,
                restore_state=not args.no_restore_state,
            )
            successes.append(success)
            k = int(sum(successes))
            n = len(successes)
            step_text = f" at step {success_step}" if success_step is not None else ""
            print(
                f"[{n:03d}/{len(zarr_paths):03d}] {zarr_path.parent.name}: "
                f"{'SUCCESS' if success else 'FAIL'}{step_text} "
                f"running={k}/{n} ({100.0 * k / n:.1f}%) info={info}",
                flush=True,
            )
    finally:
        env.close()

    n = len(successes)
    k = int(sum(successes))
    print(f"\nPick-bucket raw replay success rate: {k}/{n} = {100.0 * k / max(n, 1):.2f}%")


if __name__ == "__main__":
    main()
