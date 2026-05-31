from typing import Dict
import copy

import numpy as np
import torch

from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.common.replay_buffer import ReplayBuffer
from diffusion_policy_3d.common.sampler import SequenceSampler, get_val_mask, downsample_mask
from diffusion_policy_3d.dataset.base_dataset import BaseDataset
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer


def _step_mask_from_episode_mask(episode_ends, episode_mask):
    step_mask = np.zeros(int(episode_ends[-1]), dtype=bool)
    start = 0
    for end, include in zip(episode_ends, episode_mask):
        if include:
            step_mask[start:end] = True
        start = int(end)
    return step_mask


class DexJoCoDataset(BaseDataset):
    def __init__(
        self,
        zarr_path,
        horizon=1,
        pad_before=0,
        pad_after=0,
        stride=1,
        seed=42,
        val_ratio=0.0,
        max_train_episodes=None,
        train_episode_indices=None,
        task_name=None,
    ):
        super().__init__()
        self.task_name = task_name
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=["state", "action", "point_cloud"]
        )
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, val_ratio=val_ratio, seed=seed
        )
        train_mask = ~val_mask
        if train_episode_indices is not None:
            train_episode_indices = np.asarray(train_episode_indices, dtype=np.int64)
            if np.any(train_episode_indices < 0) or np.any(train_episode_indices >= self.replay_buffer.n_episodes):
                raise ValueError(
                    f"train_episode_indices must be within [0, {self.replay_buffer.n_episodes}), "
                    f"got {train_episode_indices.tolist()}"
                )
            train_mask = np.zeros_like(train_mask)
            train_mask[train_episode_indices] = True
        else:
            train_mask = downsample_mask(train_mask, max_n=max_train_episodes, seed=seed)
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            stride=stride,
            episode_mask=train_mask,
        )
        if not np.any(train_mask):
            raise ValueError("DexJoCoDataset selected no training episodes.")
        self.train_mask = train_mask
        self.step_mask = _step_mask_from_episode_mask(
            self.replay_buffer.episode_ends[:], train_mask
        )
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.stride = stride

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            stride=self.stride,
            episode_mask=~self.train_mask,
        )
        val_set.train_mask = ~self.train_mask

        val_set.step_mask = _step_mask_from_episode_mask(
            self.replay_buffer.episode_ends[:], val_set.train_mask
        )
        return val_set

    def get_normalizer(self, mode="limits", **kwargs):
        data = {
            "action": self.replay_buffer["action"][self.step_mask],
            "agent_pos": self.replay_buffer["state"][self.step_mask],
            "point_cloud": self.replay_buffer["point_cloud"][self.step_mask],
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        return {
            "obs": {
                "point_cloud": sample["point_cloud"].astype(np.float32),
                "agent_pos": sample["state"].astype(np.float32),
            },
            "action": sample["action"].astype(np.float32),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        return dict_apply(data, torch.from_numpy)
