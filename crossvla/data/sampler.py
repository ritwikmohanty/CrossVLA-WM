import numpy as np
from torch.utils.data import Sampler


class TemperatureSampler(Sampler[int]):
    """Draws robot r with probability p_r ∝ N_r^alpha (1 = proportional, 0 = uniform), then a uniform item of it.

    Assumes the dataset stores each robot's items as one contiguous range, in order.
    """

    def __init__(self, sizes: list[int], alpha: float, num_samples: int, seed: int):
        weights = np.asarray(sizes, dtype=float) ** alpha
        self.probs = weights / weights.sum()
        self.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.sizes = np.asarray(sizes)
        self.num_samples = num_samples
        self.seed = seed
        self.epoch = 0
        self._counts = np.zeros(len(sizes))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        robots = rng.choice(len(self.sizes), size=self.num_samples, p=self.probs)
        self._counts = np.bincount(robots, minlength=len(self.sizes))
        within = (rng.random(self.num_samples) * self.sizes[robots]).astype(int)
        return iter((self.offsets[robots] + within).tolist())

    def __len__(self) -> int:
        return self.num_samples

    def delivered(self) -> list[float]:
        """Share of the last epoch's samples that came from each robot; logged to check the mixture."""
        return (self._counts / max(self._counts.sum(), 1)).tolist()
