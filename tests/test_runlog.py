import json

from omegaconf import OmegaConf

from crossvla.runlog import RunLog, load_checkpoint


def test_run_meta_records_provenance(tmp_path):
    run = RunLog.create(tmp_path, "x", OmegaConf.create({"seed": 3}), {"schema_hashes": {"a": "h"}})
    meta = json.loads((run.dir / "meta.json").read_text())
    assert {"git_commit", "seed", "schema_hashes", "torch_version"} <= meta.keys()
    assert meta["seed"] == 3
    assert (run.dir / "config.yaml").exists()


def test_metrics_append_jsonl(tmp_path):
    run = RunLog.create(tmp_path, "x", OmegaConf.create({"seed": 0}), {})
    run.log(1, loss=0.5)
    run.log(2, loss=0.4)
    lines = (run.dir / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [1, 2]


def test_checkpoint_round_trip(tmp_path):
    run = RunLog.create(tmp_path, "x", OmegaConf.create({"seed": 0}), {})
    run.save_checkpoint({"w": [1, 2]})
    assert load_checkpoint(run.dir)["w"] == [1, 2]
