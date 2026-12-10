import json

import yaml

from crossvla.eval.report import load_references, load_repeats, load_runs, render, replace_block


def fake_run(root, name, experiment, seed, robot, successes):
    run = root / name
    (run / "eval" / robot).mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({"name": experiment, "seed": seed}))
    episodes = [{"task_index": t, "init_id": i, "success": s, "steps": 10, "latency_ms": [30.0, 40.0]}
                for t, row in enumerate(successes) for i, s in enumerate(row)]
    (run / "eval" / robot / "task00.json").write_text(json.dumps({"episodes": episodes}))
    (run / "heldout.json").write_text(json.dumps({robot: {"flow_loss": 0.5, "action_mse": 0.25}}))
    return run


def test_table_rows_cite_run_ids(tmp_path):
    fake_run(tmp_path, "spec_metaworld_s0_x", "spec_metaworld", 0, "sawyer_metaworld", [[True, False], [True, True]])
    fake_run(tmp_path, "joint_semantic_s0_y", "joint_semantic", 0, "sawyer_metaworld", [[True, True], [True, True]])
    text = render(load_runs(tmp_path))
    success_rows = [line for line in text.splitlines() if "%" in line and "sawyer" in line]
    assert success_rows and all("_s0_" in line for line in success_rows)
    assert "75.0%" in text and "100.0%" in text


def test_padded_compared_on_same_robot_family(tmp_path):
    fake_run(tmp_path, "joint_semantic_s0_a", "joint_semantic", 0, "sawyer_metaworld", [[True, True]])
    fake_run(tmp_path, "joint_padded_s0_b", "joint_padded", 0, "sawyer_metaworld_padded", [[False, True]])
    text = render(load_runs(tmp_path))
    assert "joint_semantic − joint_padded" in text and "+50.0" in text


def test_readme_block_replaced_only():
    readme = "intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n"
    out = replace_block(readme, "new table")
    assert out == "intro\n<!-- results:start -->\nnew table\n<!-- results:end -->\noutro\n"


def fake_reference(root, robot, tasks, successes, paired):
    ref = root / f"ref_{robot}"
    ref.mkdir(parents=True)
    meta = {"policy": "org/released", "robot": robot, "tasks": tasks, "paired_init_ids": paired}
    (ref / "meta.json").write_text(json.dumps(meta))
    per_task = [{"task_group": "suite", "task_id": t, "metrics": {"successes": row}}
                for t, row in zip(tasks, successes)]
    (ref / "eval_info.json").write_text(json.dumps({"per_task": per_task}))


def test_reference_paired_only_on_its_tasks(tmp_path):
    fake_run(tmp_path / "runs", "spec_libero_s0_a", "spec_libero", 0, "franka_libero", [[True, True], [False, False]])
    fake_reference(tmp_path / "ref", "franka_libero", [0], [[True, False]], paired=True)
    text = render(load_runs(tmp_path / "runs"), load_references(tmp_path / "ref"))
    row = next(line for line in text.splitlines() if "spec_libero s0" in line)
    assert "100.0%" in row and "+50.0" in row  # task 0 only, paired by initial state


def test_reference_not_paired_when_initial_states_differ(tmp_path):
    fake_run(tmp_path / "runs", "spec_metaworld_s0_a", "spec_metaworld", 0, "sawyer_metaworld", [[True, False]])
    fake_reference(tmp_path / "ref", "sawyer_metaworld", [0], [[True, True, True]], paired=False)
    text = render(load_runs(tmp_path / "runs"), load_references(tmp_path / "ref"))
    assert "not paired" in next(line for line in text.splitlines() if "spec_metaworld s0" in line)


def test_noise_floor_for_every_experiment_with_two_seeds(tmp_path):
    fake_run(tmp_path, "spec_libero_s0_a", "spec_libero", 0, "franka_libero", [[True, True]])
    fake_run(tmp_path, "spec_libero_s1_b", "spec_libero", 1, "franka_libero", [[True, False]])
    text = render(load_runs(tmp_path))
    row = next(line for line in text.splitlines() if "spec_libero seed 1 − seed 0 (noise floor)" in line)
    assert "-50.0" in row and "franka_libero" in row


def test_repeat_evaluation_compares_episode_by_episode(tmp_path):
    runs = [fake_run(tmp_path / "runs", "spec_metaworld_s0_a", "spec_metaworld", 0, "sawyer_metaworld", [[True, True, False, False]])]
    fake_run(tmp_path / "repeats", "spec_metaworld_s0_a", "spec_metaworld", 0, "sawyer_metaworld", [[True, False, True, False]])
    text = render(load_runs(tmp_path / "runs"), repeats=load_repeats(tmp_path / "repeats", load_runs(tmp_path / "runs")))
    row = next(line for line in text.splitlines() if line.startswith("| `spec_metaworld_s0_a`"))
    assert "50.0% | 50.0% | 2/4" in row  # first, second, episodes with the same outcome
