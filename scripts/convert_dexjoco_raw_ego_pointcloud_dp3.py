#!/usr/bin/env python3
"""Convert raw DexJoCo demos to DP3 zarr using ego RGB-D point clouds.

The output zarr schema matches the local DP3 dataset loader:

    data/state
    data/action
    data/point_cloud
    data/img
    data/depth
    meta/episode_ends

By default, point_cloud is XYZRGB with shape (T, N, 6), where RGB is in [0, 1].
If you want to use the existing DexJoCo DP3 configs unchanged, pass
`--point-fields xyz` so point_cloud is (T, N, 3).
"""

import argparse
import concurrent.futures
import multiprocessing as mp
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import tqdm
import zarr
from scipy.spatial.transform import Rotation


os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dexjoco" / "dexjoco"))
sys.path.insert(0, str(REPO / "3D-Diffusion-Policy"))

from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.tasks.state_restorers import has_restorer, restore_initial_state
from diffusion_policy_3d.common.point_cloud_sampling import sample_point_cloud


SINGLE_ARM_TASKS = {
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
}


def _task_extra_kwargs(task):
    kwargs = {}
    if task == "bimanual_photograph":
        kwargs["camera_screen_effect"] = False
    if task == "bimanual_unlock_ipad":
        kwargs["ipad_screen_effect"] = False
    return kwargs


def _load_raw_demo(zarr_path):
    root = zarr.open(str(zarr_path), mode="r")
    actions = np.asarray(root["data"]["action"])
    states = np.asarray(root["data"]["state"])
    if states.ndim == 3 and states.shape[1] == 1:
        states = states[:, 0, :]
    return actions, states


def _quat_wxyz_to_rotvec(quat_wxyz):
    quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64)
    quat_xyzw = np.array(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
        dtype=np.float64,
    )
    return Rotation.from_quat(quat_xyzw).as_rotvec()


def _raw_action_to_dp3_action(action, single_arm):
    """Convert raw DexJoCo action to the rotvec action shape used by DP3."""
    action = np.asarray(action, dtype=np.float32).ravel()
    if single_arm:
        if action.shape[0] == 22:
            return action
        if action.shape[0] != 23:
            raise ValueError(f"Expected single-arm action dim 22 or 23, got {action.shape[0]}")
        return np.concatenate(
            [action[:3], _quat_wxyz_to_rotvec(action[3:7]), action[7:23]],
            axis=0,
        ).astype(np.float32)

    if action.shape[0] == 44:
        return action
    if action.shape[0] != 46:
        raise ValueError(f"Expected bimanual action dim 44 or 46, got {action.shape[0]}")
    right = action[:23]
    left = action[23:46]
    return np.concatenate(
        [
            right[:3],
            _quat_wxyz_to_rotvec(right[3:7]),
            right[7:23],
            left[:3],
            _quat_wxyz_to_rotvec(left[3:7]),
            left[7:23],
        ],
        axis=0,
    ).astype(np.float32)


def _raw_action_to_env_action(action, single_arm):
    """Convert flat raw action arrays to what the wrapped DexJoCo env expects."""
    action = np.asarray(action, dtype=np.float64).ravel()
    if single_arm:
        return action
    if action.shape[0] == 46:
        return {"right": action[:23], "left": action[23:46]}
    return action


def _camera_id(raw_env, camera_name):
    try:
        return int(raw_env.model.camera(camera_name).id)
    except Exception:
        return int(raw_env.model.camera("back").id)


def _table_z(raw_env):
    try:
        return float(raw_env.data.site_xpos[raw_env.model.site("table_top").id][2])
    except Exception:
        pass
    try:
        return float(raw_env.data.site_xpos[raw_env._table_site_id][2])
    except Exception:
        pass
    table_body_z = float(raw_env.model.body("table").pos[2])
    return table_body_z + 0.92


def _table_xy_bounds(raw_env, margin=0.0):
    for geom_name in ("table_collision", "table_visual"):
        try:
            geom_id = int(raw_env.model.geom(geom_name).id)
            center = np.asarray(raw_env.data.geom_xpos[geom_id, :2], dtype=np.float32)
            half_extent = np.asarray(raw_env.model.geom_size[geom_id, :2], dtype=np.float32)
            margin_arr = np.asarray([margin, margin], dtype=np.float32)
            return center - half_extent - margin_arr, center + half_extent + margin_arr
        except Exception:
            pass

    table_xy = np.asarray(raw_env.model.body("table").pos[:2], dtype=np.float32)
    half_extent = np.asarray([0.4, 0.8], dtype=np.float32)
    margin_arr = np.asarray([margin, margin], dtype=np.float32)
    return table_xy - half_extent - margin_arr, table_xy + half_extent + margin_arr


def _rgbd_to_point_cloud(
    raw_env,
    rgb,
    depth,
    camera_name,
    num_points,
    point_fields,
    rng,
    min_depth,
    max_depth,
    min_bound,
    max_bound,
    world_frame,
    filter_table_z,
    table_z_offset,
    max_height_above_table,
    filter_table_xy,
    table_xy_margin,
    point_sampling_method,
):
    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype=np.float32)
    h, w = depth.shape
    cam_id = _camera_id(raw_env, camera_name)
    fovy = float(raw_env.model.cam_fovy[cam_id])
    fy = 0.5 * h / np.tan(np.deg2rad(fovy) / 2.0)
    fx = fy

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    z = depth.reshape(-1)
    x = (xx.reshape(-1) - (w - 1) / 2.0) * z / fx
    y = ((h - 1) / 2.0 - yy.reshape(-1)) * z / fy
    xyz = np.stack([x, y, z], axis=1).astype(np.float32)

    valid = np.isfinite(xyz).all(axis=1) & (z > min_depth) & (z < max_depth)
    xyz = xyz[valid]
    colors = rgb.reshape(-1, 3)[valid].astype(np.float32) / 255.0

    world_xyz = xyz
    if xyz.size:
        cam_xpos = np.asarray(raw_env.data.cam_xpos[cam_id], dtype=np.float32)
        cam_xmat = np.asarray(raw_env.data.cam_xmat[cam_id], dtype=np.float32).reshape(3, 3)
        mujoco_cam_xyz = xyz * np.asarray([1.0, 1.0, -1.0], dtype=np.float32)
        world_xyz = mujoco_cam_xyz @ cam_xmat.T + cam_xpos
        if world_frame:
            xyz = world_xyz

    if filter_table_z and xyz.size:
        table_z = _table_z(raw_env)
        keep = world_xyz[:, 2] > (table_z + table_z_offset)
        if max_height_above_table is not None:
            keep &= world_xyz[:, 2] <= (table_z + max_height_above_table)
        xyz = xyz[keep]
        world_xyz = world_xyz[keep]
        colors = colors[keep]

    if filter_table_xy and xyz.size:
        table_xy_min, table_xy_max = _table_xy_bounds(raw_env, margin=table_xy_margin)
        keep = np.all(world_xyz[:, :2] >= table_xy_min, axis=1) & np.all(world_xyz[:, :2] <= table_xy_max, axis=1)
        xyz = xyz[keep]
        world_xyz = world_xyz[keep]
        colors = colors[keep]

    if min_bound is not None:
        xyz_mask = np.all(xyz >= min_bound, axis=1)
        xyz = xyz[xyz_mask]
        colors = colors[xyz_mask]
    if max_bound is not None:
        xyz_mask = np.all(xyz <= max_bound, axis=1)
        xyz = xyz[xyz_mask]
        colors = colors[xyz_mask]

    if point_fields == "xyzrgb":
        points = np.concatenate([xyz, colors], axis=1)
    else:
        points = xyz

    if points.shape[0] == 0:
        raise ValueError("No valid point-cloud points remained after filtering.")

    points = sample_point_cloud(points, num_points, method=point_sampling_method, rng=rng)
    return points.astype(np.float32, copy=False)


def _get_rgb_depth(obs, camera_name):
    image_key = camera_name if camera_name in obs else "ego"
    depth_key = f"{image_key}_depth"
    if depth_key not in obs:
        raise KeyError(f"Observation has '{image_key}' but not '{depth_key}'")
    return obs[image_key], obs[depth_key], image_key


def _append_to_arrays(arrays, start, state, action, point_cloud, image, depth):
    arrays["state"][start] = state.astype(np.float32, copy=False)
    arrays["action"][start] = action.astype(np.float32, copy=False)
    arrays["point_cloud"][start] = point_cloud.astype(np.float32, copy=False)
    arrays["img"][start] = image.astype(np.uint8, copy=False)
    arrays["depth"][start] = depth.astype(np.float32, copy=False)


def _create_output_arrays(root, total_steps, state_dim, action_dim, num_points, point_dim, image_shape, depth_shape):
    compressor = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)
    data = root.create_group("data", overwrite=True)
    meta = root.create_group("meta", overwrite=True)
    chunk_len = min(100, max(1, total_steps))
    image_chunks = (chunk_len,) + tuple(image_shape)
    depth_chunks = (chunk_len,) + tuple(depth_shape)
    arrays = {
        "state": data.create_dataset(
            "state",
            shape=(total_steps, state_dim),
            chunks=(chunk_len, state_dim),
            dtype="float32",
            compressor=compressor,
            overwrite=True,
        ),
        "action": data.create_dataset(
            "action",
            shape=(total_steps, action_dim),
            chunks=(chunk_len, action_dim),
            dtype="float32",
            compressor=compressor,
            overwrite=True,
        ),
        "point_cloud": data.create_dataset(
            "point_cloud",
            shape=(total_steps, num_points, point_dim),
            chunks=(chunk_len, num_points, point_dim),
            dtype="float32",
            compressor=compressor,
            overwrite=True,
        ),
        "img": data.create_dataset(
            "img",
            shape=(total_steps,) + tuple(image_shape),
            chunks=image_chunks,
            dtype="uint8",
            compressor=compressor,
            overwrite=True,
        ),
        "depth": data.create_dataset(
            "depth",
            shape=(total_steps,) + tuple(depth_shape),
            chunks=depth_chunks,
            dtype="float32",
            compressor=compressor,
            overwrite=True,
        ),
        "episode_ends": meta.create_dataset(
            "episode_ends",
            shape=(0,),
            chunks=(100,),
            dtype="int64",
            compressor=compressor,
            overwrite=True,
        ),
    }
    return arrays


def _raw_demo_step_count(zarr_path, max_steps):
    root = zarr.open(str(zarr_path), mode="r")
    n_steps = int(root["data"]["action"].shape[0])
    if max_steps >= 0:
        n_steps = min(n_steps, max_steps)
    return n_steps


def _probe_image_shape(task, camera, randomize, seed):
    config = CONFIG_MAPPING[task]()
    env = config.get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=randomize,
        randomize_dynamics=False,
        seed=seed,
        **_task_extra_kwargs(task),
    )
    try:
        obs, _ = env.reset()
        rgb, _, _ = _get_rgb_depth(obs, camera)
        return tuple(np.asarray(rgb).shape)
    finally:
        env.close()


def _convert_demo_worker(worker_args):
    task = worker_args["task"]
    zarr_path = Path(worker_args["zarr_path"])
    steps = int(worker_args["steps"])
    demo_index = int(worker_args["demo_index"])
    seed = int(worker_args["seed"])
    single_arm = task in SINGLE_ARM_TASKS

    actions, states = _load_raw_demo(zarr_path)
    states = states[:steps]
    actions = actions[:steps]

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
    min_bound = (
        np.asarray(worker_args["min_bound"], dtype=np.float32)
        if worker_args["min_bound"] is not None
        else None
    )
    max_bound = (
        np.asarray(worker_args["max_bound"], dtype=np.float32)
        if worker_args["max_bound"] is not None
        else None
    )

    point_dim = 6 if worker_args["point_fields"] == "xyzrgb" else 3
    action_dim = int(_raw_action_to_dp3_action(actions[0], single_arm).shape[0])
    state_dim = int(states.shape[1])
    image_shape = tuple(worker_args["image_shape"])
    depth_shape = tuple(worker_args["depth_shape"])

    out_state = np.empty((steps, state_dim), dtype=np.float32)
    out_action = np.empty((steps, action_dim), dtype=np.float32)
    out_pc = np.empty((steps, worker_args["num_points"], point_dim), dtype=np.float32)
    out_img = np.empty((steps,) + image_shape, dtype=np.uint8)
    out_depth = np.empty((steps,) + depth_shape, dtype=np.float32)

    try:
        obs, _ = env.reset()
        if has_restorer(task):
            obs = restore_initial_state(env, task, config, states[0].ravel())

        for step in range(steps):
            rgb, depth, actual_camera = _get_rgb_depth(obs, worker_args["camera"])
            raw_env = env.unwrapped
            out_state[step] = states[step].ravel().astype(np.float32, copy=False)
            out_action[step] = _raw_action_to_dp3_action(actions[step], single_arm)
            out_pc[step] = _rgbd_to_point_cloud(
                raw_env=raw_env,
                rgb=rgb,
                depth=depth,
                camera_name="back" if actual_camera == "ego" else actual_camera,
                num_points=worker_args["num_points"],
                point_fields=worker_args["point_fields"],
                rng=rng,
                min_depth=worker_args["min_depth"],
                max_depth=worker_args["max_depth"],
                min_bound=min_bound,
                max_bound=max_bound,
                world_frame=worker_args["world_frame"],
                filter_table_z=worker_args["filter_table_z"],
                table_z_offset=worker_args["table_z_offset"],
                max_height_above_table=worker_args["max_height_above_table"],
                filter_table_xy=worker_args["filter_table_xy"],
                table_xy_margin=worker_args["table_xy_margin"],
                point_sampling_method=worker_args["point_sampling_method"],
            )
            out_img[step] = np.asarray(rgb, dtype=np.uint8)
            out_depth[step] = np.asarray(depth, dtype=np.float32)

            raw_action = _raw_action_to_env_action(actions[step], single_arm)
            raw_obs, _, _, _, _ = env.unwrapped.step(raw_action)
            obs = env.observation(raw_obs)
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
    }


def _write_result(arrays, result, offset):
    n = int(result["steps"])
    sl = slice(offset, offset + n)
    arrays["state"][sl] = result["state"]
    arrays["action"][sl] = result["action"]
    arrays["point_cloud"][sl] = result["point_cloud"]
    arrays["img"][sl] = result["img"]
    arrays["depth"][sl] = result["depth"]


def _demo_label(worker_args):
    demo_path = Path(worker_args["zarr_path"]).parent.name
    return f"demo {worker_args['demo_index']} ({demo_path}, {worker_args['steps']} frames)"


def _run_demo_workers(worker_args, num_workers, start_method):
    if num_workers <= 1:
        for item in worker_args:
            print(f"Running {_demo_label(item)} in the main process.", flush=True)
            yield _convert_demo_worker(item)
        return

    ctx = mp.get_context(start_method)
    print(
        f"Starting process pool with {num_workers} workers "
        f"(start method: {start_method}).",
        flush=True,
    )
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
    ) as executor:
        args_iter = iter(worker_args)
        pending = set()

        for launch_index in range(num_workers):
            try:
                item = next(args_iter)
            except StopIteration:
                break
            print(
                f"Launching initial worker {launch_index + 1}/{num_workers}: "
                f"{_demo_label(item)}.",
                flush=True,
            )
            pending.add(executor.submit(_convert_demo_worker, item))

        print(f"Launched {len(pending)} initial worker(s); waiting for results.", flush=True)

        while pending:
            done, pending = concurrent.futures.wait(
                pending,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                yield future.result()
                try:
                    pending.add(executor.submit(_convert_demo_worker, next(args_iter)))
                except StopIteration:
                    pass


def convert_task(args):
    task_dir = args.input_root / args.task
    zarr_paths = sorted(task_dir.glob("*/replay.zarr"))
    if args.max_demos is not None:
        zarr_paths = zarr_paths[: args.max_demos]
    if not zarr_paths:
        raise FileNotFoundError(f"No replay.zarr demos found under {task_dir}")

    output = args.output
    if output is None:
        suffix = "xyzrgb" if args.point_fields == "xyzrgb" else "xyz"
        output = REPO / "data" / f"dexjoco_{args.task}_ego_{suffix}.zarr"
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output} exists. Pass --overwrite to replace it.")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    demo_cache = []
    total_steps = 0
    for path in zarr_paths:
        actions, states = _load_raw_demo(path)
        steps = len(actions) if args.max_steps < 0 else min(args.max_steps, len(actions))
        if steps <= 0:
            continue
        demo_cache.append((path, actions, states, steps, total_steps))
        total_steps += steps
    if total_steps == 0:
        raise RuntimeError("No frames selected for conversion.")

    single_arm = args.task in SINGLE_ARM_TASKS
    config = CONFIG_MAPPING[args.task]()
    env = config.get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=args.randomize,
        randomize_dynamics=False,
        seed=args.seed,
        **_task_extra_kwargs(args.task),
    )

    first_actions, first_states = demo_cache[0][1], demo_cache[0][2]
    action_dim = int(_raw_action_to_dp3_action(first_actions[0], single_arm).shape[0])
    state_dim = int(first_states.shape[1])
    point_dim = 6 if args.point_fields == "xyzrgb" else 3

    try:
        probe_obs, _ = env.reset()
        probe_rgb, probe_depth, _ = _get_rgb_depth(probe_obs, args.camera)
        image_shape = tuple(np.asarray(probe_rgb).shape)
        depth_shape = tuple(np.asarray(probe_depth).shape)
    except Exception:
        env.close()
        raise

    root = zarr.group(str(output))
    arrays = _create_output_arrays(
        root=root,
        total_steps=total_steps,
        state_dim=state_dim,
        action_dim=action_dim,
        num_points=args.num_points,
        point_dim=point_dim,
        image_shape=image_shape,
        depth_shape=depth_shape,
    )

    env.close()

    requested_workers = min(args.num_workers, max(1, len(demo_cache)))
    workers = min(requested_workers, args.max_active_workers)
    if workers < requested_workers:
        print(
            f"Requested {requested_workers} demo workers, capping active workers to "
            f"{workers}. Increase --max-active-workers only if this machine can sustain "
            "more simultaneous MuJoCo offscreen renderers.",
            flush=True,
        )
    print(
        f"Converting {len(demo_cache)} demos / {total_steps} frames with "
        f"{workers} demo worker(s).",
        flush=True,
    )

    worker_args = []
    episode_ends = []
    for demo_i, (zarr_path, _, _, steps, offset) in enumerate(demo_cache):
        worker_args.append(
            {
                "task": args.task,
                "zarr_path": str(zarr_path),
                "steps": steps,
                "demo_index": demo_i,
                "seed": args.seed,
                "randomize": args.randomize,
                "camera": args.camera,
                "num_points": args.num_points,
                "point_fields": args.point_fields,
                "min_depth": args.min_depth,
                "max_depth": args.max_depth,
                "min_bound": args.min_bound,
                "max_bound": args.max_bound,
                "world_frame": args.world_frame,
                "filter_table_z": args.filter_table_z,
                "table_z_offset": args.table_z_offset,
                "max_height_above_table": args.max_height_above_table,
                "filter_table_xy": args.filter_table_xy,
                "table_xy_margin": args.table_xy_margin,
                "point_sampling_method": args.point_sampling_method,
                "image_shape": image_shape,
                "depth_shape": depth_shape,
            }
        )
        episode_ends.append(offset + steps)

    offsets = {demo_i: offset for demo_i, (_, _, _, _, offset) in enumerate(demo_cache)}
    with tqdm.tqdm(total=total_steps, desc=f"{args.task} ego RGB-D to DP3") as progress:
        for result in _run_demo_workers(worker_args, workers, args.mp_start_method):
            offset = offsets[int(result["demo_index"])]
            _write_result(arrays, result, offset)
            progress.update(int(result["steps"]))
            progress.set_postfix_str(Path(result["zarr_path"]).parent.name)

    arrays["episode_ends"].resize((len(episode_ends),))
    arrays["episode_ends"][:] = np.asarray(episode_ends, dtype=np.int64)

    print(f"Wrote {output}")
    print(f"  state:       {arrays['state'].shape}")
    print(f"  action:      {arrays['action'].shape}")
    print(f"  point_cloud: {arrays['point_cloud'].shape} ({args.point_fields})")
    print(f"  img:         {arrays['img'].shape}")
    print(f"  depth:       {arrays['depth'].shape}")
    print(f"  episode_ends:{arrays['episode_ends'].shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="DexJoCo task name, e.g. pick_bucket.")
    parser.add_argument(
        "--input-root",
        type=Path,
        default=REPO / "data" / "dexjoco_raw" / "dexjoco_raw_datasets",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--camera", default="ego")
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--point-fields", choices=["xyzrgb", "xyz"], default="xyzrgb")
    parser.add_argument("--point-sampling-method", choices=["fps", "uniform"], default="fps")
    parser.add_argument("--world-frame", action="store_true", help="Transform XYZ from camera frame into MuJoCo world frame.")
    parser.add_argument("--no-filter-table-z", dest="filter_table_z", action="store_false", help="Disable filtering out points at table height or lower.")
    parser.set_defaults(filter_table_z=True)
    parser.add_argument("--table-z-offset", type=float, default=0.0, help="Extra margin above the detected table top for point filtering.")
    parser.add_argument("--max-height-above-table", type=float, default=2.0, help="Drop points higher than table_z plus this value. Pass a negative value to disable the upper height crop.")
    parser.add_argument("--no-filter-table-xy", dest="filter_table_xy", action="store_false", help="Disable filtering out points outside the table XY footprint.")
    parser.set_defaults(filter_table_xy=True)
    parser.add_argument("--table-xy-margin", type=float, default=0.0, help="Extra XY margin around the detected table footprint for point filtering.")
    parser.add_argument("--min-depth", type=float, default=1e-6)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--min-bound", type=float, nargs=3, default=None, help="Optional XYZ crop lower bound.")
    parser.add_argument("--max-bound", type=float, nargs=3, default=None, help="Optional XYZ crop upper bound.")
    parser.add_argument("--max-demos", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-workers", type=int, default=32, help="Number of parallel demo-conversion workers.")
    parser.add_argument(
        "--max-active-workers",
        type=int,
        default=8,
        help="Safety cap for simultaneous MuJoCo render workers. Lower this if EGL reports incomplete offscreen framebuffers.",
    )
    parser.add_argument("--mp-start-method", choices=["spawn", "forkserver", "fork"], default="forkserver", help="Multiprocessing start method for demo workers.")
    args = parser.parse_args()

    if args.max_height_above_table is not None and args.max_height_above_table < 0:
        args.max_height_above_table = None

    if args.task not in CONFIG_MAPPING:
        raise ValueError(f"Unknown task '{args.task}'. Available: {sorted(CONFIG_MAPPING)}")
    convert_task(args)


if __name__ == "__main__":
    main()
