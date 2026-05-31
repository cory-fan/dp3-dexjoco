import collections
import queue
import threading
import pathlib

import imageio.v2 as imageio
import numpy as np
import torch
import tqdm
import wandb
from termcolor import cprint

import diffusion_policy_3d.common.logger_util as logger_util
from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.env.dexjoco.dexjoco_wrapper import DexJoCoEnv
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
from diffusion_policy_3d.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy_3d.gym_util.video_recording_wrapper import SimpleVideoRecordingWrapper
from diffusion_policy_3d.policy.base_policy import BasePolicy


class DexJoCoRunner(BaseRunner):
    def __init__(
        self,
        output_dir,
        eval_episodes=20,
        max_steps=300,
        n_obs_steps=8,
        n_action_steps=8,
        fps=10,
        crf=22,
        render_size=84,
        tqdm_interval_sec=5.0,
        task_name=None,
        num_points=512,
        point_camera="ego",
        render_camera="ego",
        point_fields="xyz",
        use_point_crop=True,
        point_sampling_method="uniform",
        randomize=False,
        randomize_dynamics=False,
        control_dt=0.1,
        env_control_dt=None,
        seed=0,
        restore_initial_state_from_zarr=None,
        restore_initial_state_episode=0,
        video_path=None,
        video_dir=None,
        eval_seeds=None,
        eval_workers=1,
    ):
        super().__init__(output_dir)
        self.task_name = task_name
        self.seed = seed
        self.eval_seeds = list(eval_seeds) if eval_seeds is not None else None
        self.env_kwargs = {
            "task_name": task_name,
            "num_points": num_points,
            "point_camera": point_camera,
            "render_camera": render_camera,
            "point_fields": point_fields,
            "use_point_crop": use_point_crop,
            "point_sampling_method": point_sampling_method,
            "randomize": randomize,
            "randomize_dynamics": randomize_dynamics,
            "control_dt": control_dt,
            "env_control_dt": env_control_dt,
            "restore_initial_state_from_zarr": restore_initial_state_from_zarr,
            "restore_initial_state_episode": restore_initial_state_episode,
        }

        self.eval_episodes = len(self.eval_seeds) if self.eval_seeds is not None else eval_episodes
        self.eval_workers = max(1, int(eval_workers))
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.env = self._make_env(seed) if self.eval_workers <= 1 else None
        self.video_path = video_path
        self.video_dir = video_dir
        self.tqdm_interval_sec = tqdm_interval_sec
        self.logger_util_test = logger_util.LargestKRecorder(K=3)
        self.logger_util_test10 = logger_util.LargestKRecorder(K=5)

    def _make_env(self, seed):
        return MultiStepWrapper(
            SimpleVideoRecordingWrapper(
                DexJoCoEnv(
                    **self.env_kwargs,
                    seed=seed,
                )
            ),
            n_obs_steps=self.n_obs_steps,
            n_action_steps=self.n_action_steps,
            max_episode_steps=self.max_steps,
            reward_agg_method="sum",
        )

    def close(self):
        if getattr(self, "env", None) is not None:
            self.env.close()
            self.env = None

    def _write_episode_video(self, env, video_label, video_dir, saved_video_paths, episode_videos, save_video):
        if not save_video:
            return
        video = env.env.get_video()
        if len(video.shape) == 5:
            video = video[:, 0]
        episode_videos.append((video_label, video))
        if video_dir is not None:
            video_path = video_dir / f"episode_{video_label}.mp4"
            frames = video.transpose(0, 2, 3, 1)
            with imageio.get_writer(video_path, fps=self.fps, macro_block_size=1) as writer:
                for frame in frames:
                    writer.append_data(frame.astype(np.uint8, copy=False))
            saved_video_paths.append(str(video_path))
            cprint(f"Saved rollout video: {video_path}", "green")

    def _predict_actions(self, policy, obs_batch, device):
        obs_dict = {
            key: torch.from_numpy(np.stack([obs[key] for obs in obs_batch], axis=0)).to(device=device)
            for key in ("point_cloud", "agent_pos")
        }
        with torch.no_grad():
            action_dict = policy.predict_action(obs_dict)
        return action_dict["action"].detach().to("cpu").numpy()

    def _run_single_worker_eval(self, policy, episode_seeds, video_dir, saved_video_paths, episode_videos, save_video):
        device = policy.device
        env = self.env
        all_traj_rewards = []
        all_success_rates = []
        for episode_idx, episode_seed in enumerate(tqdm.tqdm(
            episode_seeds,
            desc=f"Eval in DexJoCo {self.task_name} Pointcloud Env",
            leave=False,
            mininterval=self.tqdm_interval_sec,
        )):
            if episode_seed is not None:
                if env is not None:
                    env.close()
                env = self._make_env(int(episode_seed))
                self.env = env
            obs = env.reset()
            policy.reset()
            done = False
            traj_reward = 0.0
            is_success = False

            while not done:
                action = self._predict_actions(policy, [obs], device)[0]
                obs, reward, done, info = env.step(action)
                traj_reward += reward
                done = np.all(done)
                success = info.get("success", info.get("succeed", False))
                is_success = is_success or bool(np.max(success))

            all_success_rates.append(is_success)
            all_traj_rewards.append(traj_reward)
            video_label = episode_seed if episode_seed is not None else episode_idx
            self._write_episode_video(env, video_label, video_dir, saved_video_paths, episode_videos, save_video)
        return all_traj_rewards, all_success_rates

    def _run_env_worker(self, seed, action_queue, result_queue, save_video):
        env = None
        try:
            env = self._make_env(seed)
            obs = env.reset()
            result_queue.put(("reset", obs, None, None, None, None))
            while True:
                action = action_queue.get()
                if action is None:
                    break
                obs, reward, done, info = env.step(action)
                done = np.all(done)
                video = None
                if done:
                    if save_video:
                        video = env.env.get_video()
                        if len(video.shape) == 5:
                            video = video[:, 0]
                    result_queue.put(("done", obs, reward, done, info, video))
                    break
                result_queue.put(("step", obs, reward, done, info, None))
        except Exception as exc:
            result_queue.put(("error", None, None, None, exc, None))
        finally:
            if env is not None:
                env.close()

    def _launch_env_worker(self, seed, save_video):
        action_queue = queue.Queue(maxsize=1)
        result_queue = queue.Queue(maxsize=1)
        thread = threading.Thread(
            target=self._run_env_worker,
            args=(seed, action_queue, result_queue, save_video),
            daemon=True,
        )
        thread.start()
        kind, obs, _, _, info, _ = result_queue.get()
        if kind == "error":
            action_queue.put(None)
            thread.join(timeout=1.0)
            raise info
        if kind != "reset":
            action_queue.put(None)
            thread.join(timeout=1.0)
            raise RuntimeError(f"Unexpected env worker startup result: {kind}")
        return action_queue, result_queue, thread, obs

    def _run_parallel_eval(self, policy, episode_seeds, video_dir, saved_video_paths, episode_videos, save_video):
        device = policy.device
        all_traj_rewards = []
        all_success_rates = []
        next_episode_idx = 0
        active = []

        def launch_one():
            nonlocal next_episode_idx
            if next_episode_idx >= len(episode_seeds):
                return None
            episode_idx = next_episode_idx
            episode_seed = episode_seeds[episode_idx]
            seed = self.seed if episode_seed is None else int(episode_seed)
            action_queue, result_queue, thread, obs = self._launch_env_worker(seed, save_video)
            next_episode_idx += 1
            return {
                "action_queue": action_queue,
                "result_queue": result_queue,
                "thread": thread,
                "obs": obs,
                "episode_idx": episode_idx,
                "episode_seed": episode_seed,
                "label": episode_seed if episode_seed is not None else episode_idx,
                "traj_reward": 0.0,
                "is_success": False,
            }

        for _ in range(min(self.eval_workers, len(episode_seeds))):
            item = launch_one()
            if item is not None:
                active.append(item)

        policy.reset()
        progress = tqdm.tqdm(
            total=len(episode_seeds),
            desc=f"Eval in DexJoCo {self.task_name} Pointcloud Env ({self.eval_workers} workers)",
            leave=False,
            mininterval=self.tqdm_interval_sec,
        )
        try:
            while active:
                actions = self._predict_actions(policy, [item["obs"] for item in active], device)
                for item, action in zip(active, actions):
                    item["action_queue"].put(action)

                new_active = []
                for item in active:
                    kind, obs, reward, done, info, video = item["result_queue"].get()
                    if kind == "error":
                        raise info
                    item["obs"] = obs
                    item["traj_reward"] += reward
                    success = info.get("success", info.get("succeed", False))
                    item["is_success"] = item["is_success"] or bool(np.max(success))
                    if kind == "done" or done:
                        all_success_rates.append(item["is_success"])
                        all_traj_rewards.append(item["traj_reward"])
                        if save_video and video is not None:
                            episode_videos.append((item["label"], video))
                            if video_dir is not None:
                                video_path = video_dir / f"episode_{item['label']}.mp4"
                                frames = video.transpose(0, 2, 3, 1)
                                with imageio.get_writer(video_path, fps=self.fps, macro_block_size=1) as writer:
                                    for frame in frames:
                                        writer.append_data(frame.astype(np.uint8, copy=False))
                                saved_video_paths.append(str(video_path))
                                cprint(f"Saved rollout video: {video_path}", "green")
                        item["thread"].join(timeout=5.0)
                        progress.update(1)
                        replacement = launch_one()
                        if replacement is not None:
                            new_active.append(replacement)
                    else:
                        new_active.append(item)
                active = new_active
        finally:
            progress.close()
            for item in active:
                item["action_queue"].put(None)
                item["thread"].join(timeout=5.0)
        return all_traj_rewards, all_success_rates

    def run(self, policy: BasePolicy, save_video=True):
        all_traj_rewards = []
        all_success_rates = []
        episode_videos = []
        saved_video_paths = []
        video_dir = pathlib.Path(self.video_dir) if self.video_dir is not None else None
        if save_video and video_dir is not None:
            video_dir.mkdir(parents=True, exist_ok=True)

        episode_seeds = self.eval_seeds if self.eval_seeds is not None else [None] * self.eval_episodes
        if self.eval_workers > 1 and len(episode_seeds) > 1:
            all_traj_rewards, all_success_rates = self._run_parallel_eval(
                policy, episode_seeds, video_dir, saved_video_paths, episode_videos, save_video
            )
        else:
            all_traj_rewards, all_success_rates = self._run_single_worker_eval(
                policy, episode_seeds, video_dir, saved_video_paths, episode_videos, save_video
            )

        log_data = collections.defaultdict(list)
        mean_success = np.mean(all_success_rates)
        log_data["mean_traj_rewards"] = np.mean(all_traj_rewards)
        log_data["mean_success_rates"] = mean_success
        log_data["test_mean_score"] = mean_success
        cprint(f"test_mean_score: {mean_success}", "green")

        self.logger_util_test.record(mean_success)
        self.logger_util_test10.record(mean_success)
        log_data["SR_test_L3"] = self.logger_util_test.average_of_largest_K()
        log_data["SR_test_L5"] = self.logger_util_test10.average_of_largest_K()

        if self.video_path is not None and len(episode_videos) > 0:
            video_path = pathlib.Path(self.video_path)
            video_path.parent.mkdir(parents=True, exist_ok=True)
            frames = episode_videos[-1][1].transpose(0, 2, 3, 1)
            with imageio.get_writer(video_path, fps=self.fps, macro_block_size=1) as writer:
                for frame in frames:
                    writer.append_data(frame.astype(np.uint8, copy=False))
            log_data["sim_video_eval_path"] = str(video_path)
            cprint(f"Saved rollout video: {video_path}", "green")
        if self.video_dir is not None and len(episode_videos) > 0:
            log_data["sim_video_eval_dir"] = str(video_dir)
            log_data["sim_video_eval_paths"] = saved_video_paths
            cprint(f"Saved rollout videos: {video_dir}", "green")
        if save_video:
            for video_label, video in episode_videos:
                log_data[f"sim_video_eval_seed_{video_label}"] = wandb.Video(video, fps=self.fps, format="mp4")
        return dict(log_data)
