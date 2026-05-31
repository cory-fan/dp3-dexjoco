#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "dexjoco" / "dexjoco"))

from dexjoco.tasks.mappings import CONFIG_MAPPING


def reset_env(env, seed):
    result = env.reset(seed=seed)
    return result[0] if isinstance(result, tuple) else result


def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, terminated or truncated, info
    obs, reward, done, info = result
    return obs, reward, done, info


def get_ego_frame(obs):
    if "ego" in obs:
        return np.asarray(obs["ego"])
    if "images" in obs and "ego" in obs["images"]:
        return np.asarray(obs["images"]["ego"])
    if "wrist" in obs:
        return np.asarray(obs["wrist"])
    if "images" in obs and "wrist" in obs["images"]:
        return np.asarray(obs["images"]["wrist"])
    raise KeyError(f"No ego/wrist image found. Observation keys: {list(obs.keys())}")


def stack_column(series, name):
    values = [np.asarray(v, dtype=np.float32).reshape(-1) for v in series.to_list()]
    if not values:
        raise ValueError(f"No values found in parquet column {name!r}.")
    return np.stack(values, axis=0)


def load_lerobot_episode(dataset_root, episode_index):
    import pandas as pd

    files = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No LeRobot parquet files found under {dataset_root / 'data'}")

    frames = []
    for parquet in files:
        df = pd.read_parquet(
            parquet,
            columns=["episode_index", "frame_index", "action", "observation.state"],
        )
        df = df[df["episode_index"] == episode_index]
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError(f"Episode {episode_index} was not found in {dataset_root}")

    episode = pd.concat(frames, ignore_index=True).sort_values("frame_index")
    actions = stack_column(episode["action"], "action")
    states = stack_column(episode["observation.state"], "observation.state")
    return actions, states


def rotvec_action_to_quat_action(action):
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] != 22:
        raise ValueError(f"Expected 22-D LeRobot single-arm action, got {action.shape}")

    xyz = action[:3]
    rotvec = action[3:6]
    hand = action[6:22]
    quat_xyzw = Rotation.from_rotvec(rotvec).as_quat()
    quat_wxyz = np.array(
        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
        dtype=np.float32,
    )
    return np.concatenate([xyz, quat_wxyz, hand], axis=0).astype(np.float32)


def is_zero_lerobot_action(action):
    action = np.asarray(action)
    return np.allclose(action[:6], 0.0) and np.allclose(action[6:], 0.0)


def restore_robot_initial_state(env, initial_state):
    """Restore the robot part stored in LeRobot observation.state.

    The single-arm LeRobot files in this repo store 23 values: tcp_pose(7) and
    Allegro hand joints(16). They do not store object/table initialization, so
    object placement still comes from env.reset(randomize=False).
    """
    state = np.asarray(initial_state, dtype=np.float64).reshape(-1)
    if state.shape[0] < 23:
        return reset_obs_from_raw(env)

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
    return reset_obs_from_raw(env)


def reset_obs_from_raw(env):
    raw_env = env.unwrapped
    return env.observation(raw_env._compute_observation())


def make_sweep_action(obs, step, total_steps, motion):
    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    if state.shape[0] < 23:
        raise ValueError(f"Expected state to start with 23-D tcp+hand pose, got {state.shape}")

    action = state[:23].copy()
    if motion == "zero":
        return action

    phase = 2.0 * np.pi * float(step) / max(float(total_steps - 1), 1.0)
    action[0] += 0.16 * np.sin(phase)
    action[1] += 0.10 * (np.cos(phase) - 1.0)
    action[2] += 0.08 * np.sin(0.5 * phase)
    action[7:23] += 0.25 * np.sin(phase)
    return action.astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=["dataset", "sweep", "zero"],
        default="dataset",
        help="dataset replays LeRobot actions; sweep/zero are camera checks.",
    )
    parser.add_argument(
        "--keep-leading-zero-action",
        action="store_true",
        help="Do not skip a leading all-zero LeRobot action row.",
    )
    parser.add_argument(
        "--no-restore-robot-state",
        action="store_true",
        help="Do not restore the 23-D initial tcp/hand state from LeRobot.",
    )
    args = parser.parse_args()

    env = CONFIG_MAPPING[args.task]().get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=False,
    )

    dataset_actions = None
    dataset_states = None
    if args.mode == "dataset":
        dataset_root = args.dataset_root
        if dataset_root is None:
            dataset_root = repo / "data" / "dexjoco" / "dexjoco_lerobot_datasets" / args.task
        dataset_actions, dataset_states = load_lerobot_episode(dataset_root, args.episode_index)
        if (
            not args.keep_leading_zero_action
            and len(dataset_actions) > 0
            and is_zero_lerobot_action(dataset_actions[0])
        ):
            dataset_actions = dataset_actions[1:]
            dataset_states = dataset_states[1:]
        print(
            f"Loaded {len(dataset_actions)} actions from {dataset_root} "
            f"episode {args.episode_index}",
            flush=True,
        )

    frames = []
    last_info = {}
    try:
        obs = reset_env(env, seed=args.seed)
        if args.mode == "dataset" and not args.no_restore_robot_state:
            obs = restore_robot_initial_state(env, dataset_states[0])

        if args.mode == "dataset":
            total = len(dataset_actions) if args.steps < 0 else min(args.steps, len(dataset_actions))
        else:
            total = 90 if args.steps < 0 else args.steps

        for step in range(total):
            frames.append(get_ego_frame(obs))
            if args.mode == "dataset":
                action = rotvec_action_to_quat_action(dataset_actions[step])
            else:
                action = make_sweep_action(obs, step, total, args.mode)
            obs, reward, done, last_info = step_env(env, action)
            if done:
                print(f"Environment ended at step {step + 1}: {last_info}", flush=True)
                break
    finally:
        env.close()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=args.fps, macro_block_size=1) as writer:
        for frame in frames:
            frame = np.asarray(frame)
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            writer.append_data(frame)

    print(f"Wrote {out} ({len(frames)} frames). Last info: {last_info}", flush=True)


if __name__ == "__main__":
    main()
