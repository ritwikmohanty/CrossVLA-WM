from crossvla.config import load_config


def test_override_wins(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("train:\n  lr: 0.1\n")
    assert load_config(str(path), ["train.lr=0.5"]).train.lr == 0.5


def test_base_inherited(tmp_path):
    (tmp_path / "base.yaml").write_text("train:\n  lr: 0.1\n  steps: 10\n")
    (tmp_path / "exp.yaml").write_text("base: base.yaml\ntrain:\n  steps: 20\n")
    cfg = load_config(str(tmp_path / "exp.yaml"))
    assert cfg.train.lr == 0.1 and cfg.train.steps == 20
