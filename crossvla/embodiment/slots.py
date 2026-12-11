"""Canonical slots shared by every robot. Adding a slot here grows K; models read K from len(ACTION_SLOTS)."""

ACTION_SLOTS: tuple[str, ...] = ("pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z", "gripper")
STATE_SLOTS: tuple[str, ...] = ACTION_SLOTS

# Slots that only make sense as deltas in the MVP; an absolute-target robot must not be merged into them.
DELTA_ONLY: frozenset[str] = frozenset(ACTION_SLOTS) - {"gripper"}

K = len(ACTION_SLOTS)
CAMERA_SLOTS: tuple[str, ...] = ("main", "wrist")
