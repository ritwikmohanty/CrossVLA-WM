import torch
import torch.nn.functional as F
from torch import Tensor, nn

SMOLVLM2 = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
IMAGE_SIZE = 512
GRID = 8  # SmolVLM2's connector turns one 512-px image into an 8x8 grid of tokens


def preprocess(images: Tensor) -> Tensor:
    """uint8 [N, H, W, 3] -> float [N, 3, 512, 512] in [-1, 1]. The only path images take, for cache and live control.

    Frames must already be in dataset orientation; the simulator adapters in crossvla.eval.envs guarantee that.
    """
    x = images.permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
    return x * 2 - 1


class VisionEncoder(nn.Module):
    """Frozen image -> LM-space tokens. Wraps any module mapping [N, 3, 512, 512] to [N, 64, D]."""

    def __init__(self, features: nn.Module, dim: int, tokens_per_image: int = 16):
        super().__init__()
        side = int(tokens_per_image**0.5)
        if side * side != tokens_per_image or GRID % side:
            raise ValueError("tokens_per_image must be a square that divides the 8x8 grid: 1, 4, 16 or 64")
        self.features = features.eval().requires_grad_(False)
        self.dim = dim
        self.side = side

    @torch.no_grad()
    def encode(self, images: Tensor, batch_size: int = 32) -> Tensor:
        param = next(self.features.parameters())
        chunks = []
        for start in range(0, len(images), batch_size):
            x = preprocess(images[start : start + batch_size].to(param.device))
            tokens = self.features(x.to(param.dtype))  # [n, 64, D]
            chunks.append(self._pool(tokens.float()).half().cpu())
        return torch.cat(chunks)

    def _pool(self, tokens: Tensor) -> Tensor:
        n = tokens.shape[0]
        grid = tokens.transpose(1, 2).reshape(n, self.dim, GRID, GRID)
        pooled = F.adaptive_avg_pool2d(grid, self.side)
        return pooled.flatten(2).transpose(1, 2)

    @staticmethod
    def pooled(tokens: Tensor) -> Tensor:
        """One L2-normalised vector per image: the world model's prediction target."""
        return F.normalize(tokens.float().mean(dim=-2), dim=-1)

    @classmethod
    def from_pretrained(cls, model_id: str, tokens_per_image: int = 16, device: str = "cpu") -> "VisionEncoder":
        from transformers import AutoModelForImageTextToText

        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
        features = SmolVLMImageFeatures(model.model.vision_model, model.model.connector).to(device)
        return cls(features, model.config.text_config.hidden_size, tokens_per_image)


class SmolVLMImageFeatures(nn.Module):
    """SigLIP vision transformer followed by SmolVLM2's pixel-shuffle connector."""

    def __init__(self, vision_model: nn.Module, connector: nn.Module):
        super().__init__()
        self.vision_model = vision_model
        self.connector = connector

    def forward(self, pixels: Tensor) -> Tensor:
        return self.connector(self.vision_model(pixel_values=pixels).last_hidden_state)


class _TinyFeatures(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, kernel_size=IMAGE_SIZE // GRID, stride=IMAGE_SIZE // GRID)

    def forward(self, pixels: Tensor) -> Tensor:
        return self.conv(pixels).flatten(2).transpose(1, 2)


def TinyVisionEncoder(dim: int = 32, tokens_per_image: int = 16) -> VisionEncoder:
    """Same interface as the real encoder, random weights, for tests."""
    torch.manual_seed(0)
    return VisionEncoder(_TinyFeatures(dim), dim, tokens_per_image)
