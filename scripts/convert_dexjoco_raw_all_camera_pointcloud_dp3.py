#!/usr/bin/env python3
"""Convert raw DexJoCo demos to DP3 zarr with one fused all-camera XYZRGB cloud.

The point cloud is produced by backprojecting every selected RGB-D camera into
MuJoCo world coordinates, applying table Z/XY bounds in world space, concatenating
all camera points, then running one FPS pass on the fused cloud.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tqdm
import zarr

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dexjoco" / "dexjoco"))
sys.path.insert(0, str(REPO / "3D-Diffusion-Policy"))
sys.path.insert(0, str(REPO / "scripts"))

from convert_dexjoco_raw_ego_pointcloud_dp3 import (  # noqa: E402
    SINGLE_ARM_TASKS,
    _create_output_arrays,
    _raw_action_to_dp3_action,
    _raw_action_to_env_action,
    _rgbd_to_point_cloud,
    _task_extra_kwargs,
)
from dexjoco.tasks.mappings import CONFIG_MAPPING  # noqa: E402
from dexjoco.tasks.state_restorers import has_restorer, restore_initial_state  # noqa: E402
from diffusion_policy_3d.common.point_cloud_sampling import sample_point_cloud  # noqa: E402

DEFAULT_CAMERAS = ("front", "ego", "ego_left", "ego_right", "wrist")


def _load_raw_demo(zarr_path):
    root = zarr.open(str(zarr_path), mode="r")
    actions = np.asarray(root["data"]["action"])
    states = np.asarray(root["data"]["state"])
    if states.ndim == 3 and states.shape[1] == 1:
        states = states[:, 0, :]
    return actions, states


def _camera_model_name(camera_key):
    return "back" if camera_key == "ego" else camera_key


def _available_cameras(obs, requested):
    cameras = []
    for camera in requested:
        if camera in obs and f"{camera}_depth" in obs:
            cameras.append(camera)
    if not cameras:
        raise KeyError(f"None of requested cameras are available: {requested}")
    return cameras


def _log(args, message):
    if getattr(args, "verbose", False):
        print(message, flush=True)


def _all_camera_point_cloud(raw_env, obs, cameras, num_points, rng, args):
    camera_clouds = []
    for camera in cameras:
        t_camera = time.perf_counter()
        pc = _rgbd_to_point_cloud(
            raw_env=raw_env,
            rgb=obs[camera],
            depth=obs[f"{camera}_depth"],
            camera_name=_camera_model_name(camera),
            num_points="all",
            point_fields="xyzrgb",
            rng=rng,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            min_bound=args.min_bound,
            max_bound=args.max_bound,
            world_frame=True,
            filter_table_z=args.filter_table_z,
            table_z_offset=args.table_z_offset,
            max_height_above_table=args.max_height_above_table,
            filter_table_xy=args.filter_table_xy,
            table_xy_margin=args.table_xy_margin,
            point_sampling_method="uniform",
        )
        _log(args, f"      camera {camera}: {pc.shape[0]} filtered points in {time.perf_counter() - t_camera:.2f}s")
        camera_clouds.append(pc)
    points = np.concatenate(camera_clouds, axis=0)
    _log(args, f"      fused candidates before final sampling: {points.shape[0]}")
    t_sample = time.perf_counter()
    points = sample_point_cloud(points, num_points, method=args.point_sampling_method, rng=rng)
    _log(args, f"      final {args.point_sampling_method} sample to {num_points}: {time.perf_counter() - t_sample:.2f}s")
    return points.astype(np.float32, copy=False)


def _render_point_cloud_png(points, output_path, title="all-camera XYZRGB FPS"):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xyz = points[:, :3]
    rgb = np.clip(points[:, 3:6], 0.0, 1.0)
    fig = plt.figure(figsize=(12, 5), dpi=180)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=rgb, s=1)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=25, azim=-55)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(xyz[:, 0], xyz[:, 1], c=rgb, s=1)
    ax2.set_title("top-down XY")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _convert_demo_worker(worker_args):
    task = worker_args["task"]
    zarr_path = Path(worker_args["zarr_path"])
    steps = int(worker_args["steps"])
    demo_index = int(worker_args["demo_index"])
    seed = int(worker_args["seed"])
    single_arm = task in SINGLE_ARM_TASKS

    actions, states = _load_raw_demo(zarr_path)
    actions = actions[:steps]
    states = states[:steps]

    ns = argparse.Namespace(**worker_args)
    ns.min_bound = np.asarray(ns.min_bound, dtype=np.float32) if ns.min_bound is not None else None
    ns.max_bound = np.asarray(ns.max_bound, dtype=np.float32) if ns.max_bound is not None else None
    _log(ns, f"Worker {demo_index}: starting {zarr_path.parent.name} with {steps} frame(s)")
    t_worker = time.perf_counter()
    config = CONFIG_MAPPING[task]()
    env = config.get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=worker_args["randomize"],
        randomize_dynamics=False,
        seed=seed + demo_index,
        **_task_extra_kwargs(task),
    )
    rng = np.random.default_rng(seed + demo_index)

    action_dim = int(_raw_action_to_dp3_action(actions[0], single_arm).shape[0])
    state_dim = int(states.shape[1])
    out_state = np.empty((steps, state_dim), dtype=np.float32)
    out_action = np.empty((steps, action_dim), dtype=np.float32)
    out_pc = np.empty((steps, ns.num_points, 6), dtype=np.float32)
    out_img = np.empty((steps,) + tuple(ns.image_shape), dtype=np.uint8)
    out_depth = np.empty((steps,) + tuple(ns.depth_shape), dtype=np.float32)
    example_points = None

    try:
        _log(ns, f"Worker {demo_index}: environment constructed in {time.perf_counter() - t_worker:.2f}s")
        t_reset = time.perf_counter()
        obs, _ = env.reset()
        _log(ns, f"Worker {demo_index}: reset in {time.perf_counter() - t_reset:.2f}s")
        if has_restorer(task):
            obs = restore_initial_state(env, task, config, states[0].ravel())
        cameras = _available_cameras(obs, ns.cameras)
        _log(ns, f"Worker {demo_index}: using cameras {cameras}")

        for step in range(steps):
            if ns.verbose and (step < 3 or step % ns.log_every == 0):
                print(f"Worker {demo_index}: frame {step + 1}/{steps}", flush=True)
            t_frame = time.perf_counter()
            raw_env = env.unwrapped
            points = _all_camera_point_cloud(raw_env, obs, cameras, ns.num_points, rng, ns)
            if step == 0 and demo_index == 0:
                example_points = points.copy()
            out_state[step] = states[step].ravel().astype(np.float32, copy=False)
            out_action[step] = _raw_action_to_dp3_action(actions[step], single_arm)
            out_pc[step] = points
            out_img[step] = np.asarray(obs[cameras[0]], dtype=np.uint8)
            out_depth[step] = np.asarray(obs[f"{cameras[0]}_depth"], dtype=np.float32)

            raw_action = _raw_action_to_env_action(actions[step], single_arm)
            raw_obs, _, _, _, _ = env.unwrapped.step(raw_action)
            obs = env.observation(raw_obs)
            if ns.verbose and (step < 3 or step % ns.log_every == 0):
                print(f"Worker {demo_index}: frame {step + 1}/{steps} done in {time.perf_counter() - t_frame:.2f}s", flush=True)
    finally:
        env.close()

    return {
        "demo_index": demo_index,
        "zarr_path": str(zarr_path),
        "steps": steps,
        "state": out_state,
        "action": out_action,
        "point_cloud": out_pc,
        "img": out_img,
        "depth": out_depth,
        "example_points": example_points,
    }


def _run_workers(worker_args, workers, mp_start_method):
    if workers <= 1:
        for args in worker_args:
            yield _convert_demo_worker(args)
        return
    ctx = mp.get_context(mp_start_method)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_convert_demo_worker, args) for args in worker_args]
        for future in concurrent.futures.as_completed(futures):
            yield future.result()


def convert_task(args):
    output = args.output
    if output is None:
        output = REPO / "data" / f"dexjoco_{args.task}_all_cameras_xyzrgb_fps.zarr"
    output = Path(output)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {output}. Pass --overwrite to replace it.")
        shutil.rmtree(output)

    task_root = args.input_root / args.task
    paths = sorted(task_root.glob("*/replay.zarr"))
    if args.max_demos >= 0:
        paths = paths[: args.max_demos]
    if not paths:
        raise FileNotFoundError(f"No replay.zarr files found under {task_root}")

    demo_cache = []
    total_steps = 0
    for path in paths:
        actions, states = _load_raw_demo(path)
        steps = len(actions) if args.max_steps < 0 else min(args.max_steps, len(actions))
        if steps <= 0:
            continue
        demo_cache.append((path, steps, total_steps))
        total_steps += steps
    if total_steps == 0:
        raise RuntimeError("No frames selected for conversion.")

    # Probe shapes from the first selected camera for schema compatibility. The
    # training loader uses point_cloud/state/action; img/depth are diagnostic.
    config = CONFIG_MAPPING[args.task]()
    env = config.get_environment(policy_mode=True, render_mode="rgb_array", randomize=args.randomize, randomize_dynamics=False, seed=args.seed, **_task_extra_kwargs(args.task))
    try:
        obs, _ = env.reset()
        cameras = _available_cameras(obs, args.cameras)
        image_shape = tuple(np.asarray(obs[cameras[0]]).shape)
        depth_shape = tuple(np.asarray(obs[f"{cameras[0]}_depth"]).shape)
    finally:
        env.close()

    first_actions, first_states = _load_raw_demo(demo_cache[0][0])
    single_arm = args.task in SINGLE_ARM_TASKS
    action_dim = int(_raw_action_to_dp3_action(first_actions[0], single_arm).shape[0])
    state_dim = int(first_states.shape[-1])
    root = zarr.group(str(output))
    arrays = _create_output_arrays(root, total_steps, state_dim, action_dim, args.num_points, 6, image_shape, depth_shape)

    worker_args = []
    episode_ends = []
    for demo_i, (path, steps, offset) in enumerate(demo_cache):
        worker_args.append(vars(args) | {"zarr_path": str(path), "steps": steps, "demo_index": demo_i, "image_shape": image_shape, "depth_shape": depth_shape})
        episode_ends.append(offset + steps)
    offsets = {demo_i: offset for demo_i, (_, _, offset) in enumerate(demo_cache)}

    example_points = None
    workers = min(args.num_workers, max(1, len(worker_args)))
    print(f"Converting {len(worker_args)} demos / {total_steps} frames with {workers} worker(s).", flush=True)
    print(f"Cameras: {list(args.cameras)}", flush=True)
    print(f"Sampling: fused all-camera candidates -> {args.num_points} points via {args.point_sampling_method}", flush=True)
    print(f"Table filters: z={args.filter_table_z} offset={args.table_z_offset} max_height={args.max_height_above_table}; xy={args.filter_table_xy} margin={args.table_xy_margin}", flush=True)
    if args.point_sampling_method == "fps":
        print("WARNING: CPU FPS on fused all-camera 640x640 clouds can be extremely slow. Prefer --point-sampling-method fps_cuda or use --prefilter-points-per-camera once added.", flush=True)
    with tqdm.tqdm(total=total_steps, desc=f"{args.task} all-camera RGB-D to DP3") as progress:
        for result in _run_workers(worker_args, workers, args.mp_start_method):
            offset = offsets[int(result["demo_index"])]
            n = int(result["steps"])
            sl = slice(offset, offset + n)
            arrays["state"][sl] = result["state"]
            arrays["action"][sl] = result["action"]
            arrays["point_cloud"][sl] = result["point_cloud"]
            arrays["img"][sl] = result["img"]
            arrays["depth"][sl] = result["depth"]
            if example_points is None and result["example_points"] is not None:
                example_points = result["example_points"]
            progress.update(n)
            progress.set_postfix_str(Path(result["zarr_path"]).parent.name)

    arrays["episode_ends"].resize((len(episode_ends),))
    arrays["episode_ends"][:] = np.asarray(episode_ends, dtype=np.int64)
    if args.example_png is not None and example_points is not None:
        _render_point_cloud_png(example_points, args.example_png, title=f"{args.task} all-camera XYZRGB FPS")
        print(f"Wrote example render: {args.example_png}")
    print(f"Wrote {output}")
    print(f"  point_cloud: {arrays['point_cloud'].shape} (world XYZRGB from {list(args.cameras)})")
    print(f"  episode_ends:{arrays['episode_ends'].shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--input-root", type=Path, default=REPO / "data" / "dexjoco_raw" / "dexjoco_raw_datasets")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS))
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--point-sampling-method", choices=["fps", "fps_cuda", "uniform"], default="fps")
    parser.add_argument("--min-depth", type=float, default=1e-6)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--min-bound", type=float, nargs=3, default=None)
    parser.add_argument("--max-bound", type=float, nargs=3, default=None)
    parser.add_argument("--filter-table-z", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--table-z-offset", type=float, default=0.0)
    parser.add_argument("--max-height-above-table", type=float, default=2.0)
    parser.add_argument("--filter-table-xy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--table-xy-margin", type=float, default=0.0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-demos", type=int, default=-1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--mp-start-method", default="forkserver", choices=("forkserver", "spawn", "fork"))
    parser.add_argument("--verbose", action="store_true", help="Print per-worker/per-frame timing details.")
    parser.add_argument("--log-every", type=int, default=25, help="Verbose frame logging interval per worker.")
    parser.add_argument("--example-png", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    convert_task(args)


if __name__ == "__main__":
    main()
