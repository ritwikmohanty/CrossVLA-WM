import numpy as np


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate k/n; unlike the normal approximation it stays inside [0, 1]."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b with a 95% interval, resampling (task, initial state) pairs. a[i] and b[i] must be the
    same task and initial state, so the noise from easy or hard initial states cancels."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must align: {a.shape} vs {b.shape}")
    diff = a - b
    idx = np.random.default_rng(seed).integers(0, len(diff), (n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def surprise_trace(z_now: np.ndarray, z_pred: np.ndarray) -> np.ndarray:
    """s_k = 1 - cos(prediction made at control step k-1, latent actually reached at step k). Inputs are unit
    vectors [steps, D]; output has one value per step after the first."""
    return 1 - np.sum(z_pred[:-1] * z_now[1:], axis=-1)
