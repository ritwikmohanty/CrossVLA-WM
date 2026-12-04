import numpy as np
import torch

from crossvla.data.cache import FeatureStore, write_episode
from crossvla.data.vision import TinyVisionEncoder, preprocess


def frames(n: int = 4, size: int = 64) -> torch.Tensor:
    return torch.randint(0, 255, (n, size, size, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))


def test_preprocess_shape_and_range():
    out = preprocess(frames(2))
    assert out.shape == (2, 3, 512, 512) and out.min() >= -1 and out.max() <= 1


def test_live_encode_matches_cache(tmp_path):
    enc = TinyVisionEncoder()
    x = frames()
    write_episode(tmp_path, "r", 0, {"main": x}, np.zeros((4, 7)), np.zeros((4, 8)), "task", enc)
    cached = FeatureStore(tmp_path).features("r", 0, "main")[2]
    torch.testing.assert_close(torch.from_numpy(np.array(cached)), enc.encode(x[2:3])[0])


def test_tokens_pooled_to_grid():
    assert TinyVisionEncoder(tokens_per_image=16).encode(frames(1)).shape == (1, 16, 32)
    assert TinyVisionEncoder(tokens_per_image=64).encode(frames(1)).shape == (1, 64, 32)


def test_pooled_is_unit_norm():
    z = TinyVisionEncoder().pooled(TinyVisionEncoder().encode(frames(3)))
    torch.testing.assert_close(z.float().norm(dim=-1), torch.ones(3), atol=1e-3, rtol=0)


def test_shards_are_fp16_and_episode_saved(tmp_path):
    write_episode(tmp_path, "r", 7, {"main": frames()}, np.ones((4, 7)), np.ones((4, 8)), "pick", TinyVisionEncoder())
    store = FeatureStore(tmp_path)
    assert store.features("r", 7, "main").dtype == np.float16
    ep = store.episode("r", 7)
    assert ep["task"] == "pick" and ep["action"].shape == (4, 7)


def test_memmap_cache_bounded_below_fd_limit():  # review: 4096 open memmaps per worker exceed ulimit 1024
    from crossvla.data.cache import _mmap

    assert _mmap.cache_info().maxsize <= 256
