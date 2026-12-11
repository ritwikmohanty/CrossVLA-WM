from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_config(path: str, overrides: list[str] | None = None) -> DictConfig:
    """Load a YAML config. A top-level `base:` key names a file (relative to this one) to inherit from."""
    cfg = OmegaConf.load(path)
    if "base" in cfg:
        base = load_config(str(Path(path).parent / cfg.pop("base")))
        cfg = OmegaConf.merge(base, cfg)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg
