from dataclasses import dataclass

import numpy as np

OFFSETS = (4, 8, 16)


@dataclass
class Window:
    """One training example's indices into its episode: observation at t, action chunk t..t+H-1, future frames."""

    episode: int
    t: int
    action_idx: np.ndarray  # [H]
    action_pad: np.ndarray  # [H] True where the chunk ran past the episode end
    future_idx: np.ndarray  # [len(offsets)]
    future_valid: np.ndarray  # [len(offsets)]
    progress: float  # (t + H) / T, capped at 1


def make_windows(episode: int, length: int, H: int = 16, offsets=OFFSETS, stride: int = 1) -> list[Window]:
    last = length - 1
    offsets = np.asarray(offsets)
    windows = []
    for t in range(0, length, stride):
        steps = t + np.arange(H)
        future = t + offsets
        windows.append(
            Window(
                episode=episode,
                t=t,
                action_idx=np.minimum(steps, last),  # padded steps repeat the last action
                action_pad=steps > last,
                future_idx=np.minimum(future, last),
                future_valid=future <= last,
                progress=min((t + H) / length, 1.0),
            )
        )
    return windows
