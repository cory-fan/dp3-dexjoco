#!/usr/bin/env python3
"""Replay a hammer-nail LeRobot episode in DexJoCo and save egocentric renders.

This replays the recorded 22-D LeRobot action sequence on a fresh hammer-nail
environment reset. The LeRobot dataset stores robot proprioception, not the full
sim scene state, so this is action replay through the current environment rather
than an exact state-for-state reconstruction of the original recording.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEXJOCO_SRC = REPO_ROOT / "dexjoco" / "dexjoco"
if str(DEXJOCO_SRC) not in sys.path:
    sys.path.insert(0, str(DEXJOCO_SRC))


def _import_or_raise():
    missing = []
    try:
        import imageio.v2 as imageio
    except ImportError:
        imageio = None
        missing.append("imageio")
    try:
        import pandas as pd
    except ImportError:
        pd = None
        missing.append("pandas")
    try:
        from scipy.spatial.transform import Rotation
    except ImportError:
        Rotation = None
        missing.append("scipy")
    try:
        from dexjoco.tasks.mappings import CONFIG_MAPPING
    except ImportError as exc:
        CONFIG_MAPPING = None
        missing.append(f"dexjoco ({exc})")

    if missing:
        raise RuntimeError(
            "Missing required packages: "
            + ", ".join(missing)
            + ". Activate your DexJoCo env and install the missing dependencies."
        )
    return imageio, pd, Rotation, CONFIG_MAPPING


def _stack_column(series, name: str) -> np.ndarray:
    values = []
    for value in series.to_list():
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        values.append(arr)
    if not values:
        raise ValueError(f"No values found in parquet column {name!r}.")
    return np.stack(values, axis=0)


def _load_episode_actions(dataset_root: Path, episode_index: int, pd) -> np.ndarray:
    files = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")

    frames = []
    for path in files:
        df = pd.read_parquet(path, columns=["episode_index", "frame_index", "action"])
        df = df[df["episode_index"] == episode_index]
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError(f"Episode {episode_index} was not found in {dataset_root}")

    episode = pd.concat(frames, ignore_index=True).sort_values("frame_index")
    actions = _stack_column(episode["action"], "action")
    if actions.shape[1] != 22:
        raise ValueError(f"Expected 22-D hammer-nail actions, got {actions.shape[1]}-D")
    return actions


def _rotvec_action_to_quat_action(action: np.ndarray, Rotation) -> np.ndarray:
    """Convert [xyz, rotvec, hand16] to [xyz, quat_wxyz, hand16]."""
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    xyz = action[:3]
    rotvec = action[3:6]
    hand = action[6:]

    quat_xyzw = Rotation.from_rotvec(rotvec).as_quat()
    quat_wxyz = np.array(
        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
        dtype=np.float32,
    )
    return np.concatenate([xyz, quat_wxyz, hand], axis=0).astype(np.float32)


def _reset_env(env, seed: int):
    result = env.reset(seed=seed)
    if isinstance(result, tuple):
        return result[0]
    return result


def _step_env(env, action: np.ndarray):
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, terminated or truncated, info
    obs, reward, done, info = result
    return obs, reward, done, info


def _get_frame(obs: dict, key: str) -> np.ndarray:
    if key in obs:
        return np.asarray(obs[key])
    if "images" in obs and key in obs["images"]:
        return np.asarray(obs["images"][key])
    raise KeyError(f"Observation does not contain {key!r}; keys: {sorted(obs.keys())}")


def _save_video(path: Path, frames: list[np.ndarray], fps: int, imageio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, macro_block_size=1) as writer:
        for frame in frames:
            frame = np.asarray(frame)
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            writer.append_data(frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "dexjoco"
        / "dexjoco_lerobot_datasets"
        / "hammer_nail",
    )
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument(
        "--camera-key",
        default="ego",
        help="Egocentric RGB observation key to save. Use 'wrist' for old envs.",
    )
    parser.add_argument(
        "--depth-key",
        default="ego_depth",
        help="Depth observation key to save. Use '' to skip depth.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "hammer_nail_ego_ep0.mp4",
    )
    parser.add_argument(
        "--depth-output",
        type=Path,
        default=REPO_ROOT / "outputs" / "hammer_nail_ego_ep0_depth.npz",
    )
    args = parser.parse_args()

    imageio, pd, Rotation, CONFIG_MAPPING = _import_or_raise()
    actions = _load_episode_actions(args.dataset_root, args.episode_index, pd)
    if args.max_steps > 0:
        actions = actions[: args.max_steps]

    config = CONFIG_MAPPING["hammer_nail"]()
    env = config.get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=False,
    )

    rgb_frames = []
    depth_frames = []
    try:
        obs = _reset_env(env, args.seed)
        rgb_frames.append(_get_frame(obs, args.camera_key))
        if args.depth_key:
            depth_frames.append(_get_frame(obs, args.depth_key))

        done = False
        for i, action in enumerate(actions):
            env_action = _rotvec_action_to_quat_action(action, Rotation)
            obs, reward, done, info = _step_env(env, env_action)
            rgb_frames.append(_get_frame(obs, args.camera_key))
            if args.depth_key:
                depth_frames.append(_get_frame(obs, args.depth_key))
            if done:
                print(f"Environment ended after step {i + 1}.")
                break
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()

    _save_video(args.output, rgb_frames, args.fps, imageio)
    print(f"Wrote RGB video: {args.output}")

    if args.depth_key and depth_frames:
        args.depth_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.depth_output, depth=np.asarray(depth_frames))
        print(f"Wrote depth array: {args.depth_output}")


if __name__ == "__main__":
    main()
