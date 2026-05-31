#!/usr/bin/env python3
"""Evaluate the latest DP3 hammer_nail checkpoint on random rollouts."""

from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import random
import sys

import numpy as np


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DP3_ROOT = REPO_ROOT / "3D-Diffusion-Policy"
sys.path.insert(0, str(DP3_ROOT))
os.chdir(REPO_ROOT)


def find_latest_checkpoint(outputs_dir: pathlib.Path) -> pathlib.Path:
    latest_ckpts = list(outputs_dir.glob("*/checkpoints/latest.ckpt"))
    candidates = latest_ckpts or list(outputs_dir.glob("*/checkpoints/*.ckpt"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoints found under {outputs_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the most recent DP3 hammer_nail policy."
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=None,
        help="Checkpoint to evaluate. Defaults to newest outputs/*/checkpoints/latest.ckpt.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "outputs",
        help="Directory searched when --checkpoint is omitted.",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--eval-workers", type=int, default=None, help="Number of parallel rollout workers.")
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Override executed action horizon for this eval only.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for generating rollout seeds. Omit for fresh random rollouts.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device for policy inference.",
    )
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument(
        "--video-path",
        type=pathlib.Path,
        default=None,
        help="Optional local MP4 path. Saves the final evaluated episode and enables video capture.",
    )
    parser.add_argument(
        "--video-dir",
        type=pathlib.Path,
        default=None,
        help="Optional directory for per-episode MP4 videos. Enables video capture.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf, open_dict

    from diffusion_policy_3d.env_runner.base_runner import BaseRunner
    from train import TrainDP3Workspace

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver(
        "now", lambda pattern: datetime.datetime.now().strftime(pattern), replace=True
    )

    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    ckpt_path = args.checkpoint or find_latest_checkpoint(args.outputs_dir)
    ckpt_path = ckpt_path.expanduser().resolve()

    seed_rng = np.random.default_rng(args.seed)
    eval_seeds = seed_rng.integers(0, 2**31 - 1, size=args.episodes).astype(int).tolist()

    random.seed(args.seed)
    np.random.seed(args.seed if args.seed is not None else eval_seeds[0])
    torch.manual_seed(args.seed if args.seed is not None else eval_seeds[0])

    payload = torch.load(ckpt_path.open("rb"), pickle_module=dill, map_location="cpu")
    workspace = TrainDP3Workspace(payload["cfg"])
    workspace.load_payload(payload)
    cfg = OmegaConf.create(OmegaConf.to_container(workspace.cfg, resolve=False))

    with open_dict(cfg):
        cfg.task.env_runner.eval_episodes = args.episodes
        cfg.task.env_runner.eval_seeds = eval_seeds
        if args.n_action_steps is not None:
            cfg.task.env_runner.n_action_steps = args.n_action_steps
        if args.eval_workers is not None:
            cfg.task.env_runner.eval_workers = args.eval_workers
        cfg.training.device = args.device

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(torch.device(args.device))
    policy.eval()

    env_runner: BaseRunner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=str(ckpt_path.parents[1]),
        video_path=str(args.video_path.expanduser()) if args.video_path is not None else None,
        video_dir=str(args.video_dir.expanduser()) if args.video_dir is not None else None,
    )
    try:
        with torch.no_grad():
            result = env_runner.run(policy, save_video=args.save_video or args.video_path is not None or args.video_dir is not None)
    finally:
        if hasattr(env_runner, "close"):
            env_runner.close()

    successes = float(result["mean_success_rates"])
    print(f"checkpoint: {ckpt_path}")
    print(f"eval_seeds: {eval_seeds}")
    print(f"success_rate: {successes:.3f} ({int(round(successes * args.episodes))}/{args.episodes})")
    print(f"mean_traj_rewards: {float(result['mean_traj_rewards']):.3f}")


if __name__ == "__main__":
    main()
