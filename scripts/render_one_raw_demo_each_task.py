#!/usr/bin/env python3
"""Render one raw DexJoCo replay.zarr demo for each task."""

import argparse
import copy
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import zarr


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dexjoco" / "dexjoco"))

from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.tasks.state_restorers import has_restorer, restore_initial_state


DEFAULT_TASKS = [
    "hammer_nail",
    "pick_bucket",
    "fold_glasses",
    "click_mouse",
    "pinch_tongs",
    "water_plant",
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
    "bimanual_photograph",
    "bimanual_unlock_ipad",
]


def load_demo(zarr_path):
    root = zarr.open(str(zarr_path), mode="r")
    actions = np.asarray(root["data"]["action"])
    states = np.asarray(root["data"]["state"]) if "state" in root["data"] else None
    if states is not None and states.ndim == 3 and states.shape[1] == 1:
        states = states[:, 0, :]
    return actions, states


def step_with_recorded_action(env, action):
    raw_env = env.unwrapped
    action = np.asarray(action, dtype=np.float64)
    if action.shape == (46,):
        raw_action = {"right": action[:23], "left": action[23:46]}
    else:
        raw_action = action
    raw_obs, reward, terminated, truncated, info = raw_env.step(raw_action)
    return env.observation(raw_obs), reward, terminated or truncated, info


def image_keys(obs):
    keys = []
    for key, value in obs.items():
        arr = np.asarray(value) if isinstance(value, np.ndarray) else None
        if arr is not None and arr.ndim >= 3 and arr.shape[-1] == 3:
            keys.append(key)
    return keys


def write_videos(frames_by_key, out_dir, fps):
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, frames in frames_by_key.items():
        if not frames:
            continue
        path = out_dir / f"{key}.mp4"
        with imageio.get_writer(path, fps=fps, macro_block_size=1) as writer:
            for frame in frames:
                frame = np.asarray(frame)
                if frame.dtype != np.uint8:
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
                writer.append_data(frame)
        print(f"  wrote {path}", flush=True)


def task_extra_kwargs(task):
    kwargs = {}
    if task == "bimanual_photograph":
        kwargs["camera_screen_effect"] = False
    if task == "bimanual_unlock_ipad":
        kwargs["ipad_screen_effect"] = False
    return kwargs


def render_task(task, zarr_path, out_dir, fps, max_steps, randomize):
    print(f"\n[{task}] {zarr_path.parent.name}", flush=True)
    actions, states = load_demo(zarr_path)

    config = CONFIG_MAPPING[task]()
    env = config.get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=randomize,
        randomize_dynamics=False,
        **task_extra_kwargs(task),
    )

    frames_by_key = {}
    last_info = {}
    try:
        obs, _ = env.reset()
        if states is not None and len(states) and has_restorer(task):
            obs = restore_initial_state(env, task, config, states[0].ravel())

        keys = image_keys(obs)
        frames_by_key = {key: [] for key in keys}
        total = len(actions) if max_steps < 0 else min(max_steps, len(actions))

        for step in range(total):
            for key in keys:
                frames_by_key[key].append(copy.deepcopy(obs[key]))
            obs, reward, done, last_info = step_with_recorded_action(env, actions[step])
            if done:
                break
    finally:
        env.close()

    write_videos(frames_by_key, out_dir / task, fps)
    print(f"  last_info={last_info}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        default=REPO / "data" / "dexjoco_raw" / "dexjoco_raw_datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "outputs" / "raw_demo_one_each_task",
    )
    parser.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    parser.add_argument("--demo-index", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--randomize", action="store_true")
    args = parser.parse_args()

    for task in args.tasks:
        task_dir = args.input_root / task
        zarr_paths = sorted(task_dir.glob("*/replay.zarr"))
        if not zarr_paths:
            print(f"\n[{task}] no replay.zarr found under {task_dir}; skipping", flush=True)
            continue
        if args.demo_index >= len(zarr_paths):
            print(f"\n[{task}] demo-index {args.demo_index} out of range ({len(zarr_paths)} demos); skipping", flush=True)
            continue
        render_task(
            task=task,
            zarr_path=zarr_paths[args.demo_index],
            out_dir=args.output_dir,
            fps=args.fps,
            max_steps=args.max_steps,
            randomize=args.randomize,
        )


if __name__ == "__main__":
    main()
