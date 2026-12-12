import pytest
from crossvla.data.lerobot_source import select_episodes


def test_selects_only_wanted_tasks_case_insensitive():
    tasks = {0: "Open a drawer.", 1: "Reach a goal position", 2: "Hammer a nail"}
    assert select_episodes(tasks, ["open a drawer", "Reach a goal position"]) == {0: "open a drawer", 1: "Reach a goal position"}


def test_caps_episodes_per_task():
    tasks = {i: "reach" for i in range(10)}
    assert list(select_episodes(tasks, ["reach"], max_per_task=3)) == [0, 1, 2]


def test_files_for_episodes_uses_the_files_own_ranges():  # HuggingFaceVLA/libero's metadata points at the wrong files
    from crossvla.data.lerobot_source import files_for_episodes

    ranges = {"data/chunk-000/file-000.parquet": (0, 2), "data/chunk-000/file-001.parquet": (3, 5),
              "data/chunk-000/file-002.parquet": (6, 7)}
    assert files_for_episodes(ranges, [1, 6, 7]) == ["data/chunk-000/file-000.parquet", "data/chunk-000/file-002.parquet"]
    with pytest.raises(ValueError, match="8"):
        files_for_episodes(ranges, [8])
