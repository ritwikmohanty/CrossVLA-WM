from crossvla.data.lerobot_source import select_episodes


def test_selects_only_wanted_tasks_case_insensitive():
    tasks = {0: "Open a drawer.", 1: "Reach a goal position", 2: "Hammer a nail"}
    assert select_episodes(tasks, ["open a drawer", "Reach a goal position"]) == {0: "open a drawer", 1: "Reach a goal position"}


def test_caps_episodes_per_task():
    tasks = {i: "reach" for i in range(10)}
    assert list(select_episodes(tasks, ["reach"], max_per_task=3)) == [0, 1, 2]
