#!/usr/bin/env python3
"""Replay all local LeRobot pick-bucket demos in DexJoCo and report success rate.

The local LeRobot pick-bucket files store 23-D observation.state values
(tcp_pose + Allegro hand joints). They do not store bucket/food/table pose, so
this script restores the recorded robot initialization and replays the recorded
actions on the env reset state. If you later evaluate a dataset whose state
contains the full DexJoCo proprio vector, the script will use DexJoCo's state
restorer to patch object/table state too.
"""

import argparse
import random
import sys
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dexjoco" / "dexjoco"))

from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.tasks.state_restorers import has_restorer, restore_initial_state


PICK_BUCKET_PROPRIO_DIM = 38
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


def stack_column(series, name):
    values = [np.asarray(v, dtype=np.float32).reshape(-1) for v in series.to_list()]
    if not values:
        raise ValueError(f"No values found in parquet column {name!r}.")
    return np.stack(values, axis=0)


def load_episodes(dataset_root):
    files = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")

    frames = []
    for parquet in files:
        frames.append(
            pd.read_parquet(
                parquet,
                columns=["episode_index", "frame_index", "action", "observation.state"],
            )
        )
    df = pd.concat(frames, ignore_index=True).sort_values(["episode_index", "frame_index"])

    episodes = {}
    for episode_index, ep in df.groupby("episode_index", sort=True):
        episodes[int(episode_index)] = {
            "actions": stack_column(ep["action"], "action"),
            "states": stack_column(ep["observation.state"], "observation.state"),
        }
    return episodes


def rotvec_action_to_quat_action(action):
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] != 22:
        raise ValueError(f"Expected 22-D LeRobot action, got {action.shape}")
    xyz = action[:3]
    rotvec = action[3:6]
    hand = action[6:22]
    quat_xyzw = Rotation.from_rotvec(rotvec).as_quat()
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float32)
    return np.concatenate([xyz, quat_wxyz, hand], axis=0).astype(np.float32)


def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, terminated or truncated, info
    obs, reward, done, info = result
    return obs, reward, done, info


def state_only_observation(raw_env):
    tcp_pos = raw_env._data.sensor("franka/flange_pos").data
    tcp_quat = raw_env._data.sensor("franka/flange_quat").data
    tcp_pose = np.concatenate([tcp_pos, tcp_quat])
    allegro_qpos = np.array(
        [raw_env._data.sensor(name).data for name in ALLEGRO_SENSOR_NAMES],
        dtype=np.float32,
    )
    return {
        "state": {
            "tcp_pose": tcp_pose,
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


def observation_from_raw(env):
    raw_env = env.unwrapped
    return env.observation(raw_env._compute_observation())


def restore_robot_state(env, state):
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    raw_env = env.unwrapped
    raw_env._data.mocap_pos[0] = state[:3]
    raw_env._data.mocap_quat[0] = state[3:7]

    if hasattr(raw_env, "_allegro_dof_ids"):
        raw_env._data.qpos[raw_env._allegro_dof_ids] = state[7:23]
    if hasattr(raw_env, "_allegro_ctrl_ids"):
        ctrl_ids = np.asarray(raw_env._allegro_ctrl_ids)
        valid = ctrl_ids >= 0
        raw_env._data.ctrl[ctrl_ids[valid].astype(int)] = state[7:23][valid]

    mujoco.mj_forward(raw_env._model, raw_env._data)
    return observation_from_raw(env)


def reset_env(env, seed):
    random.seed(seed)
    np.random.seed(seed)
    result = env.reset(seed=seed)
    return result[0] if isinstance(result, tuple) else result


def replay_episode(env, config, episode, seed, max_steps, restore_mode):
    obs = reset_env(env, seed)
    initial_state = episode["states"][0]

    if restore_mode == "full" or (restore_mode == "auto" and initial_state.shape[0] >= PICK_BUCKET_PROPRIO_DIM):
        if not has_restorer("pick_bucket"):
            raise RuntimeError("No state restorer registered for pick_bucket")
        obs = restore_initial_state(env, "pick_bucket", config, initial_state)
    elif restore_mode in ("auto", "robot"):
        obs = restore_robot_state(env, initial_state)

    actions = episode["actions"]
    total = len(actions) if max_steps < 0 else min(max_steps, len(actions))
    last_info = {}
    success_step = None

    for step in range(total):
        action = rotvec_action_to_quat_action(actions[step])
        obs, reward, done, last_info = step_env(env, action)
        if bool(last_info.get("succeed", False)):
            success_step = step + 1
            break
        if done:
            break

    return success_step is not None, success_step, last_info, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO / "data" / "dexjoco" / "dexjoco_lerobot_datasets" / "pick_bucket",
    )
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument(
        "--restore-mode",
        choices=["auto", "robot", "full", "none"],
        default="auto",
        help="auto uses full restoration only if the dataset state is long enough; otherwise robot-only.",
    )
    parser.add_argument(
        "--render-observations",
        action="store_true",
        help="Keep image/depth observation rendering on. Much slower; not needed for success rate.",
    )
    args = parser.parse_args()

    episodes = load_episodes(args.dataset_root)
    selected = [ep for ep in sorted(episodes) if ep >= args.start_episode]
    if args.num_episodes >= 0:
        selected = selected[: args.num_episodes]
    if not selected:
        raise ValueError("No episodes selected.")

    config = CONFIG_MAPPING["pick_bucket"]()
    env = config.get_environment(policy_mode=True, render_mode="rgb_array", randomize=False)
    if not args.render_observations:
        patch_out_rendering(env)

    successes = []
    try:
        for i, episode_index in enumerate(selected):
            success, success_step, info, steps_run = replay_episode(
                env,
                config,
                episodes[episode_index],
                seed=args.seed + int(episode_index),
                max_steps=args.max_steps,
                restore_mode=args.restore_mode,
            )
            successes.append(success)
            rate = 100.0 * np.mean(successes)
            status = "SUCCESS" if success else "FAIL"
            step_text = f" at step {success_step}" if success_step is not None else ""
            print(
                f"episode {episode_index:03d}: {status}{step_text} "
                f"({sum(successes)}/{len(successes)} = {rate:.1f}%) info={info}",
                flush=True,
            )
    finally:
        env.close()

    n = len(successes)
    k = int(sum(successes))
    print(f"\nPick-bucket replay success rate: {k}/{n} = {100.0 * k / max(n, 1):.2f}%")
    if args.restore_mode in ("auto", "robot"):
        first_dim = episodes[selected[0]]["states"].shape[1]
        if first_dim < PICK_BUCKET_PROPRIO_DIM:
            print(
                "Note: this LeRobot state is only "
                f"{first_dim}D, so bucket/food/table initialization was not restored."
            )


if __name__ == "__main__":
    main()
