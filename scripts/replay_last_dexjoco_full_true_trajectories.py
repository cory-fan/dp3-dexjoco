#!/usr/bin/env python3
"""Replay stored DexJoCo demonstration trajectories for the latest full DP3 run.

By default this finds the newest outputs/dexjoco_*full*/checkpoints/latest.ckpt,
loads its Hydra config, selects the first eval_episodes dataset episodes, and
replays their stored DP3 actions into DexJoCo. For a 10 Hz run config, actions
are strided by 5 by default and the wrapper interpolates them internally at
50 Hz.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio.v2 as imageio
import numpy as np
import zarr

REPO_ROOT = Path(__file__).resolve().parents[1]
DP3_ROOT = REPO_ROOT / "3D-Diffusion-Policy"
if str(DP3_ROOT) not in sys.path:
    sys.path.insert(0, str(DP3_ROOT))
os.chdir(REPO_ROOT)

from diffusion_policy_3d.env.dexjoco.dexjoco_wrapper import DexJoCoEnv  # noqa: E402

BASE_CONTROL_DT = 0.02


def find_latest_full_checkpoint(outputs_dir: Path) -> Path:
    candidates = list(outputs_dir.glob("dexjoco_*full*/checkpoints/latest.ckpt"))
    if not candidates:
        candidates = list(outputs_dir.glob("dexjoco_*full*/checkpoints/*.ckpt"))
    if not candidates:
        raise FileNotFoundError(f"No dexjoco full checkpoints found under {outputs_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime).resolve()


def load_cfg(ckpt_path: Path):
    import dill
    import torch
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    payload = torch.load(ckpt_path.open("rb"), pickle_module=dill, map_location="cpu")
    return OmegaConf.create(OmegaConf.to_container(payload["cfg"], resolve=False))


def parse_episode_indices(value: str | None, count: int) -> list[int]:
    if value is None or value.strip() == "":
        return list(range(count))
    result = []
    for item in value.split(","):
        item = item.strip()
        if item:
            result.append(int(item))
    if not result:
        raise ValueError("--episode-indices did not contain any indices")
    return result


def episode_slice(episode_ends: np.ndarray, episode_idx: int) -> slice:
    if episode_idx < 0 or episode_idx >= len(episode_ends):
        raise ValueError(f"Episode {episode_idx} outside [0, {len(episode_ends)})")
    start = 0 if episode_idx == 0 else int(episode_ends[episode_idx - 1])
    end = int(episode_ends[episode_idx])
    return slice(start, end)


def resolve_action_stride(value: str, control_dt: float) -> int:
    if value == "auto":
        ratio = control_dt / BASE_CONTROL_DT
        stride = int(round(ratio))
        if not np.isclose(ratio, stride):
            raise ValueError(
                f"control_dt={control_dt} is not an integer multiple of {BASE_CONTROL_DT}; "
                "pass --action-stride explicitly."
            )
        return max(1, stride)
    stride = int(value)
    if stride < 1:
        raise ValueError("--action-stride must be >= 1")
    return stride


def save_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--zarr-path", type=Path, default=None)
    parser.add_argument("--episode-indices", default=None, help="Comma-separated zarr episode indices. Defaults to first eval_episodes episodes.")
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--control-dt", type=float, default=None, help="Defaults to the run env_runner.control_dt.")
    parser.add_argument("--action-stride", default="auto", help="Use 'auto' for control_dt / 0.02, or an integer. Use 1 for native stored-action replay.")
    parser.add_argument("--native", action="store_true", help="Replay every stored action at 50 Hz: equivalent to --control-dt 0.02 --action-stride 1.")
    args = parser.parse_args()

    ckpt_path = (args.checkpoint or find_latest_full_checkpoint(args.outputs_dir)).expanduser().resolve()
    cfg = load_cfg(ckpt_path)
    runner_cfg = cfg.task.env_runner
    dataset_cfg = cfg.task.dataset

    zarr_path = (args.zarr_path or Path(dataset_cfg.zarr_path)).expanduser().resolve()
    root = zarr.open(str(zarr_path), mode="r")
    episode_ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)

    count = args.num_episodes or int(getattr(runner_cfg, "eval_episodes", 10))
    episode_indices = parse_episode_indices(args.episode_indices, count)

    if args.native:
        control_dt = BASE_CONTROL_DT
        action_stride = 1
    else:
        control_dt = float(args.control_dt if args.control_dt is not None else runner_cfg.control_dt)
        action_stride = resolve_action_stride(str(args.action_stride), control_dt)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = ckpt_path.parents[1] / "true_trajectory_replays"
    output_dir.mkdir(parents=True, exist_ok=True)

    fps = int(args.fps if args.fps is not None else round(1.0 / control_dt))
    task_name = str(runner_cfg.task_name)

    print(f"checkpoint: {ckpt_path}")
    print(f"zarr_path:  {zarr_path}")
    print(f"episodes:   {episode_indices}")
    print(f"control_dt: {control_dt}  action_stride: {action_stride}  fps: {fps}")
    if float(getattr(dataset_cfg, "val_ratio", 0.0)) == 0.0:
        print("note: this full run used task.dataset.val_ratio=0.0, so these are selected dataset episodes, not a held-out validation split.")

    for episode_idx in episode_indices:
        ep_slice = episode_slice(episode_ends, episode_idx)
        actions = np.asarray(root["data"]["action"][ep_slice], dtype=np.float32)
        actions = actions[::action_stride]
        if args.max_steps > 0:
            actions = actions[: args.max_steps]

        env = DexJoCoEnv(
            task_name=task_name,
            num_points=int(runner_cfg.num_points),
            point_camera=str(runner_cfg.point_camera),
            render_camera=str(runner_cfg.render_camera),
            use_point_crop=bool(runner_cfg.use_point_crop),
            point_sampling_method=str(runner_cfg.point_sampling_method),
            randomize=False,
            randomize_dynamics=False,
            control_dt=control_dt,
            restore_initial_state_from_zarr=str(zarr_path),
            restore_initial_state_episode=int(episode_idx),
        )
        frames = []
        total_reward = 0.0
        success = False
        try:
            env.reset()
            frames.append(env.render())
            for step_idx, action in enumerate(actions):
                _, reward, done, info = env.step(action)
                frames.append(env.render())
                total_reward += float(reward)
                success = success or bool(info.get("success", info.get("succeed", False)))
                if done:
                    print(f"episode {episode_idx}: env ended at replay step {step_idx + 1}")
                    break
        finally:
            env.close()

        video_path = output_dir / f"{task_name}_episode{episode_idx:03d}_true_replay.mp4"
        save_video(video_path, frames, fps=fps)
        print(
            f"episode {episode_idx:03d}: stored_steps={ep_slice.stop - ep_slice.start}, "
            f"replayed_steps={len(frames) - 1}, total_reward={total_reward:.3f}, "
            f"success={success}, video={video_path}"
        )


if __name__ == "__main__":
    main()
