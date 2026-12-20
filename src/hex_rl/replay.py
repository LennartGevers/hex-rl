"""A plain FIFO replay buffer kept in host memory (numpy).

Self-play produces fixed-shape batches with some invalid rows (moves from games
that had not finished when the rollout stopped). Those are dropped on insert,
so the buffer holds only samples with a real game outcome as value target.
"""

from typing import NamedTuple

import numpy as np


class Sample(NamedTuple):
    obs: np.ndarray  # (N, H, W, C) bool
    policy_tgt: np.ndarray  # (N, A) float32, MCTS improved policy
    value_tgt: np.ndarray  # (N,) float32, game outcome from the mover's view


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, ...], num_actions: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.bool_)
        self.policy_tgt = np.zeros((capacity, num_actions), dtype=np.float32)
        self.value_tgt = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, sample: Sample) -> None:
        n = len(sample.value_tgt)
        if n == 0:
            return
        if n > self.capacity:  # keep only the newest
            sample = Sample(*(x[-self.capacity :] for x in sample))
            n = self.capacity
        idx = (self.ptr + np.arange(n)) % self.capacity
        self.obs[idx] = sample.obs
        self.policy_tgt[idx] = sample.policy_tgt
        self.value_tgt[idx] = sample.value_tgt
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, rng: np.random.Generator, batch_size: int) -> Sample:
        idx = rng.integers(0, self.size, size=batch_size)
        return Sample(self.obs[idx], self.policy_tgt[idx], self.value_tgt[idx])

    def __len__(self) -> int:
        return self.size
