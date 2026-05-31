import sys
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import gym
import numpy as np
import zarr
from gym import spaces
from scipy.spatial.transform import Rotation as R

from diffusion_policy_3d.common.point_cloud_sampling import sample_point_cloud

def point_cloud_sampling(point_cloud: np.ndarray, num_points: int, method: str = "uniform"):
    if num_points == "all":
        return point_cloud
    if point_cloud.shape[0] == 0:
        return np.zeros((num_points, 3), dtype=np.float32)
    if point_cloud.shape[0] < num_points:
        pad = np.zeros((num_points - point_cloud.shape[0], point_cloud.shape[1]), dtype=point_cloud.dtype)
        return np.concatenate([point_cloud, pad], axis=0)
    if method != "uniform":
        raise NotImplementedError("DexJoCoEnv currently supports uniform point sampling only.")
    indices = np.random.choice(point_cloud.shape[0], num_points, replace=False)
    return point_cloud[indices]


def _ensure_dexjoco_on_path():
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "dexjoco" / "dexjoco"
        if (candidate / "dexjoco" / "tasks" / "mappings.py").exists():
            path = str(candidate)
            if path not in sys.path:
                sys.path.insert(0, path)
            return
    fallback = Path.cwd() / "dexjoco" / "dexjoco"
    if fallback.exists():
        path = str(fallback)
        if path not in sys.path:
            sys.path.insert(0, path)


_SINGLE_ARM_TASKS = {
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
}

_DEXJOCO_CONTROL_DT = 0.02
_POINT_CLOUD_MIN_DEPTH = 1e-6
_POINT_CLOUD_MAX_DEPTH = 10.0
_POINT_CLOUD_FILTER_TABLE_Z = True
_POINT_CLOUD_TABLE_Z_OFFSET = 0.0
_POINT_CLOUD_MAX_HEIGHT_ABOVE_TABLE = 2.0
_POINT_CLOUD_FILTER_TABLE_XY = True
_POINT_CLOUD_TABLE_XY_MARGIN = 0.0


class DexJoCoEnv(gym.Env):
    metadata = {"render.modes": ["rgb_array"], "video.frames_per_second": 10}

    def __init__(
        self,
        task_name,
        num_points=512,
        point_camera="ego",
        render_camera="ego",
        point_fields="xyz",
        use_point_crop=True,
        min_bound=None,
        max_bound=None,
        point_sampling_method="fps",
        randomize=False,
        randomize_dynamics=False,
        control_dt=0.02,
        env_control_dt=None,
        render_mode="rgb_array",
        seed=0,
        restore_initial_state_from_zarr=None,
        restore_initial_state_episode=0,
    ):
        super().__init__()
        _ensure_dexjoco_on_path()
        from dexjoco.tasks import CONFIG_MAPPING
        from dexjoco.tasks.state_restorers import has_restorer

        if task_name not in CONFIG_MAPPING:
            raise ValueError(f"Unknown DexJoCo task '{task_name}'.")
        self.task_name = task_name
        self.single_arm = task_name in _SINGLE_ARM_TASKS
        self.num_points = num_points
        self.point_camera = point_camera
        self.render_camera = render_camera
        if point_fields not in ("xyz", "xyzrgb"):
            raise ValueError(f"point_fields must be 'xyz' or 'xyzrgb', got {point_fields!r}.")
        self.point_fields = point_fields
        self.use_point_crop = use_point_crop
        self.min_bound = np.asarray(min_bound, dtype=np.float32) if min_bound is not None else None
        self.max_bound = np.asarray(max_bound, dtype=np.float32) if max_bound is not None else None
        self.point_sampling_method = point_sampling_method
        self.point_rng = np.random.default_rng(seed)
        self.control_dt = float(control_dt)
        self.env_control_dt = float(_DEXJOCO_CONTROL_DT if env_control_dt is None else env_control_dt)
        control_ratio = self.control_dt / self.env_control_dt
        self.interpolation_steps = int(round(control_ratio))
        if not np.isclose(control_ratio, self.interpolation_steps):
            raise ValueError(
                f"DexJoCo control_dt={self.control_dt} must be an integer multiple "
                f"of env_control_dt={self.env_control_dt} for interpolation."
            )
        if self.interpolation_steps < 1:
            raise ValueError(
                f"DexJoCo control_dt={self.control_dt} must be at least {self.env_control_dt}."
            )
        self._last_action = None

        self.config = CONFIG_MAPPING[task_name]()
        self.restore_initial_state = None
        if restore_initial_state_from_zarr is not None:
            if not has_restorer(task_name):
                raise ValueError(f"No DexJoCo initial-state restorer registered for {task_name}.")
            self.restore_initial_state = self._load_initial_state(
                restore_initial_state_from_zarr,
                restore_initial_state_episode,
            )

        self.env = self.config.get_environment(
            policy_mode=True,
            render_mode=render_mode,
            randomize=randomize,
            randomize_dynamics=randomize_dynamics,
            control_dt=self.env_control_dt,
            seed=seed,
        )
        raw_env = self.env.unwrapped
        if hasattr(raw_env, "hz"):
            raw_env.hz = int(round(1.0 / self.env_control_dt))

        self.action_dim = 22 if self.single_arm else 44
        self.action_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.action_dim,), dtype=np.float32
        )
        self.obs_sensor_dim = int(self.env.observation_space["state"].shape[0])
        self.image_shape = self._infer_image_shape()
        self.observation_space = spaces.Dict({
            "image": spaces.Box(
                low=0, high=255, shape=(3, self.image_shape[0], self.image_shape[1]), dtype=np.float32
            ),
            "depth": spaces.Box(
                low=0, high=np.inf, shape=self.image_shape, dtype=np.float32
            ),
            "agent_pos": spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.obs_sensor_dim,), dtype=np.float32
            ),
            "point_cloud": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.num_points, 6 if self.point_fields == "xyzrgb" else 3),
                dtype=np.float32,
            ),
        })

    def _load_initial_state(self, zarr_path, episode_idx):
        root = zarr.open(os.path.expanduser(str(zarr_path)), mode="r")
        if "state" not in root["data"]:
            raise ValueError(f"No data/state array found in {zarr_path}.")
        episode_ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
        episode_idx = int(episode_idx)
        if episode_idx < 0 or episode_idx >= len(episode_ends):
            raise ValueError(
                f"restore_initial_state_episode must be within [0, {len(episode_ends)}), "
                f"got {episode_idx}"
            )
        start = 0 if episode_idx == 0 else int(episode_ends[episode_idx - 1])
        return np.asarray(root["data"]["state"][start]).ravel()

    def _infer_image_shape(self):
        images = self.env.observation_space
        if self.point_camera in images:
            shape = images[self.point_camera].shape[:2]
        elif "ego" in images:
            shape = images["ego"].shape[:2]
        else:
            shape = images["wrist"].shape[:2]
        return tuple(int(v) for v in shape)

    def _rotvec_action_to_env_action(self, action):
        action = np.asarray(action, dtype=np.float64)
        expected_shape = (self.action_dim,)
        if action.shape != expected_shape:
            raise ValueError(
                f"DexJoCo {self.task_name} expected DP3 action shape {expected_shape}, "
                f"got {action.shape}. Actions must be rotvec format: "
                "single-arm [xyz(3), rotvec(3), hand(16)] or "
                "bimanual [right xyz(3), right rotvec(3), right hand(16), "
                "left xyz(3), left rotvec(3), left hand(16)]."
            )
        if not np.isfinite(action).all():
            raise ValueError(f"DexJoCo {self.task_name} received non-finite DP3 action values.")

        if self.single_arm:
            xyz = action[:3]
            quat = R.from_rotvec(action[3:6]).as_quat(scalar_first=True)
            hand = action[6:22]
            return np.concatenate([xyz, quat, hand], axis=0)

        r_xyz = action[:3]
        r_quat = R.from_rotvec(action[3:6]).as_quat(scalar_first=True)
        r_hand = action[6:22]
        l_xyz = action[22:25]
        l_quat = R.from_rotvec(action[25:28]).as_quat(scalar_first=True)
        l_hand = action[28:44]
        return np.concatenate([r_xyz, r_quat, l_xyz, l_quat, r_hand, l_hand], axis=0)

    def _interpolate_action(self, start_action, end_action, t):
        return (1.0 - t) * start_action + t * end_action

    def _step_env_action(self, env_action):
        result = self.env.step(env_action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = bool(terminated or truncated)
        else:
            obs, reward, done, info = result
        info = dict(info)
        info.setdefault("success", info.get("succeed", False))
        return obs, reward, done, info

    def _camera_id(self, camera_name):
        raw_env = self.env.unwrapped
        try:
            return int(raw_env.model.camera(camera_name).id)
        except Exception:
            return int(raw_env.model.camera("back").id)

    def _table_z(self):
        raw_env = self.env.unwrapped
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

    def _table_xy_bounds(self, margin=0.0):
        raw_env = self.env.unwrapped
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

    def _depth_to_point_cloud(self, depth, camera_name, rgb=None):
        raw_env = self.env.unwrapped
        depth = np.asarray(depth, dtype=np.float32)
        h, w = depth.shape
        cam_id = self._camera_id(camera_name)
        fovy = float(raw_env.model.cam_fovy[cam_id])
        fy = 0.5 * h / np.tan(np.deg2rad(fovy) / 2.0)
        fx = fy

        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        z = depth.reshape(-1)
        x = (xx.reshape(-1) - (w - 1) / 2.0) * z / fx
        y = ((h - 1) / 2.0 - yy.reshape(-1)) * z / fy
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)

        valid = (
            np.isfinite(xyz).all(axis=1)
            & (z > _POINT_CLOUD_MIN_DEPTH)
            & (z < _POINT_CLOUD_MAX_DEPTH)
        )
        xyz = xyz[valid]
        colors = None
        if self.point_fields == "xyzrgb":
            if rgb is None:
                raise ValueError("rgb is required when point_fields='xyzrgb'.")
            colors = np.asarray(rgb).reshape(-1, 3)[valid].astype(np.float32) / 255.0

        world_xyz = xyz
        if xyz.size:
            cam_xpos = np.asarray(raw_env.data.cam_xpos[cam_id], dtype=np.float32)
            cam_xmat = np.asarray(raw_env.data.cam_xmat[cam_id], dtype=np.float32).reshape(3, 3)
            mujoco_cam_xyz = xyz * np.asarray([1.0, 1.0, -1.0], dtype=np.float32)
            world_xyz = mujoco_cam_xyz @ cam_xmat.T + cam_xpos

        if _POINT_CLOUD_FILTER_TABLE_Z and xyz.size:
            table_z = self._table_z()
            keep = world_xyz[:, 2] > (table_z + _POINT_CLOUD_TABLE_Z_OFFSET)
            keep &= world_xyz[:, 2] <= (table_z + _POINT_CLOUD_MAX_HEIGHT_ABOVE_TABLE)
            xyz = xyz[keep]
            world_xyz = world_xyz[keep]
            if colors is not None:
                colors = colors[keep]

        if _POINT_CLOUD_FILTER_TABLE_XY and xyz.size:
            table_xy_min, table_xy_max = self._table_xy_bounds(margin=_POINT_CLOUD_TABLE_XY_MARGIN)
            keep = np.all(world_xyz[:, :2] >= table_xy_min, axis=1) & np.all(world_xyz[:, :2] <= table_xy_max, axis=1)
            xyz = xyz[keep]
            world_xyz = world_xyz[keep]
            if colors is not None:
                colors = colors[keep]

        if self.use_point_crop:
            if self.min_bound is not None:
                keep = np.all(xyz >= self.min_bound, axis=1)
                xyz = xyz[keep]
                if colors is not None:
                    colors = colors[keep]
            if self.max_bound is not None:
                keep = np.all(xyz <= self.max_bound, axis=1)
                xyz = xyz[keep]
                if colors is not None:
                    colors = colors[keep]

        if xyz.shape[0] == 0:
            raise ValueError("No valid point-cloud points remained after filtering.")

        points = np.concatenate([xyz, colors], axis=1) if colors is not None else xyz
        points = sample_point_cloud(
            points,
            self.num_points,
            method=self.point_sampling_method,
            rng=self.point_rng,
        )
        return points.astype(np.float32, copy=False)

    def _process_obs(self, obs):
        image_key = self.point_camera if self.point_camera in obs else "ego"
        depth_key = f"{image_key}_depth"
        if depth_key not in obs:
            image_key = "wrist"
            depth_key = "wrist_depth"
        image = np.asarray(obs[image_key], dtype=np.float32)
        depth = np.asarray(obs[depth_key], dtype=np.float32)
        point_cloud = self._depth_to_point_cloud(depth, "back" if image_key == "ego" else image_key, rgb=image)
        if image.ndim == 3 and image.shape[0] != 3:
            image = image.transpose(2, 0, 1)
        return {
            "image": image.astype(np.float32, copy=False),
            "depth": depth.astype(np.float32, copy=False),
            "agent_pos": np.asarray(obs["state"], dtype=np.float32),
            "point_cloud": point_cloud,
        }

    def reset(self):
        from dexjoco.tasks.state_restorers import restore_initial_state

        self._last_action = None
        result = self.env.reset()
        obs = result[0] if isinstance(result, tuple) else result
        if self.restore_initial_state is not None:
            obs = restore_initial_state(
                self.env,
                self.task_name,
                self.config,
                self.restore_initial_state,
            )
        return self._process_obs(obs)

    def _step_raw_action_chunk(self, action):
        action = np.asarray(action, dtype=np.float64)
        self._rotvec_action_to_env_action(action)

        start_action = action if self._last_action is None else self._last_action
        rewards = []
        success = False
        done = False
        obs = None
        info = {}
        for step_idx in range(self.interpolation_steps):
            t = (step_idx + 1) / self.interpolation_steps
            interp_action = self._interpolate_action(start_action, action, t)
            env_action = self._rotvec_action_to_env_action(interp_action)
            obs, reward, done, info = self._step_env_action(env_action)
            rewards.append(reward)
            success = success or bool(info.get("success", info.get("succeed", False)))
            if done:
                break

        self._last_action = action.copy()
        reward = float(np.max(rewards)) if rewards else 0.0
        info["success"] = success
        return obs, reward, done, info

    def step_without_observation(self, action):
        _, reward, done, info = self._step_raw_action_chunk(action)
        return None, reward, done, info

    def step(self, action):
        obs, reward, done, info = self._step_raw_action_chunk(action)
        return self._process_obs(obs), reward, done, info

    def render(self, mode="rgb_array"):
        obs = getattr(self.env.unwrapped, "_compute_observation")()
        images = obs.get("images", {})
        key = self.render_camera if self.render_camera in images else "ego"
        if key not in images:
            key = "front" if "front" in images else "wrist"
        return np.asarray(images[key], dtype=np.uint8)

    def close(self):
        self.env.close()

    def is_success(self):
        raw = self.env.unwrapped
        if hasattr(raw, "_compute_success"):
            return bool(raw._compute_success())
        return False
