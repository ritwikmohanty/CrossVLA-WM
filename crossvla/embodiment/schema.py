import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from crossvla.embodiment.slots import ACTION_SLOTS, CAMERA_SLOTS, DELTA_ONLY, STATE_SLOTS


@dataclass(frozen=True)
class DimSpec:
    """What one native dimension means. `flip` negates it so the canonical convention holds."""

    slot: str | None
    mode: Literal["delta", "absolute"] = "delta"
    flip: bool = False


@dataclass(frozen=True)
class EmbodimentSchema:
    name: str
    robot_id: int
    action: list[DimSpec]
    state: list[DimSpec]
    cameras: dict[str, str]  # camera slot -> dataset key
    data: dict = field(default_factory=dict)  # dataset id, revision, tasks, image flip

    @classmethod
    def load(cls, path: str | Path) -> "EmbodimentSchema":
        doc = yaml.safe_load(Path(path).read_text())
        schema = cls(
            name=doc["name"],
            robot_id=doc["robot_id"],
            action=[DimSpec(**d) for d in doc["action"]],
            state=[DimSpec(**d) for d in doc["state"]],
            cameras=doc["cameras"],
            data=doc.get("data", {}),
        )
        schema.validate()
        return schema

    def validate(self) -> None:
        _check_slots(self.action, ACTION_SLOTS, "action", allow_drop=False)
        _check_slots(self.state, STATE_SLOTS, "state", allow_drop=True)
        for dim in self.action:
            if dim.mode == "absolute" and dim.slot in DELTA_ONLY:
                raise ValueError(f"{self.name}: slot {dim.slot} needs mode delta; absolute targets are not merged")
        unknown = set(self.cameras) - set(CAMERA_SLOTS)
        if unknown or "main" not in self.cameras:
            raise ValueError(f"{self.name}: cameras must include main and use slots {CAMERA_SLOTS}")

    @property
    def cache_name(self) -> str:
        """Which robot's cached data this schema reads; variants of one robot (e.g. padded) share a cache."""
        return self.data.get("cache_name", self.name)

    def hash(self) -> str:
        dump = yaml.safe_dump(asdict(self), sort_keys=True)
        return hashlib.sha256(dump.encode()).hexdigest()[:12]


def _check_slots(dims: list[DimSpec], registry: tuple[str, ...], kind: str, allow_drop: bool) -> None:
    seen: set[str] = set()
    for dim in dims:
        if dim.slot is None:
            if not allow_drop:
                raise ValueError(f"every {kind} dimension must map to a slot, so actions round-trip")
            continue
        if dim.slot not in registry:
            raise ValueError(f"unknown slot {dim.slot!r} in {kind}")
        if dim.slot in seen:
            raise ValueError(f"duplicate slot {dim.slot!r} in {kind}")
        seen.add(dim.slot)
