"""Builds every results table from run directories. Nothing here is typed by hand: each row names its runs."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from crossvla.eval.stats import paired_bootstrap, wilson_interval

# (A, B, robot family): the comparisons the experiments were designed to answer.
COMPARISONS = [
    ("joint_semantic", "spec_libero", "franka_libero"),  # H1: joint vs specialist
    ("joint_semantic", "spec_metaworld", "sawyer_metaworld"),  # H1
    ("joint_semantic", "joint_padded", "franka_libero"),  # H2: aligned by meaning vs padded by index
    ("joint_semantic", "joint_padded", "sawyer_metaworld"),  # H2
    ("joint_semantic", "joint_none", "franka_libero"),  # E3: FiLM conditioning vs none
    ("joint_semantic", "joint_none", "sawyer_metaworld"),  # E3
    ("joint_semantic", "joint_token", "franka_libero"),  # E3: FiLM vs one robot token
    ("joint_semantic", "joint_token", "sawyer_metaworld"),  # E3
    ("joint_wm_aux", "joint_semantic", "franka_libero"),  # H7: auxiliary world-model loss vs none
    ("joint_wm_aux", "joint_semantic", "sawyer_metaworld"),  # H7
    ("joint_semantic_40k", "joint_semantic", "franka_libero"),  # H1 confound: twice the steps
    ("joint_semantic_40k", "joint_semantic", "sawyer_metaworld"),
    ("joint_semantic_40k", "spec_metaworld", "sawyer_metaworld"),  # does the Sawyer gap close with equal updates?
    ("joint_sawyer80", "joint_semantic", "franka_libero"),  # E5: 80% Sawyer samples vs proportional (53/47)
    ("joint_sawyer80", "joint_semantic", "sawyer_metaworld"),  # E5
    ("joint_sawyer80", "spec_metaworld", "sawyer_metaworld"),  # does a Sawyer-heavy mix close the gap?
]
BEGIN, END = "<!-- results:start -->", "<!-- results:end -->"


@dataclass
class Run:
    name: str
    experiment: str
    seed: int
    path: Path

    def robots(self) -> list[str]:
        return sorted(p.name for p in (self.path / "eval").glob("*") if p.is_dir())

    def episodes(self, robot: str) -> list[dict]:
        return [ep for f in sorted((self.path / "eval" / robot).glob("task*.json")) for ep in json.loads(f.read_text())["episodes"]]

    def json(self, relative: str) -> dict | None:
        path = self.path / relative
        return json.loads(path.read_text()) if path.exists() else None


@dataclass
class Reference:
    """A released checkpoint scored by LeRobot's own evaluator (its eval_info.json), on some of our tasks."""
    policy: str
    robot: str
    paired: bool  # episode i started from our initial state i, so episodes pair with ours
    successes: dict[tuple[int, int], float]  # (task, initial state or episode index) -> success


def load_references(root: Path) -> list[Reference]:
    """Each folder holds LeRobot's eval_info.json files and a meta.json naming the policy, the robot, our task index
    for each evaluated task in file order, and whether episode i used our initial state i."""
    refs = []
    for meta_path in sorted(Path(root).glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        entries = [t for f in sorted(meta_path.parent.rglob("eval_info.json")) for t in json.loads(f.read_text())["per_task"]]
        successes = {(task, i): float(s) for task, entry in zip(meta["tasks"], entries, strict=True)
                     for i, s in enumerate(entry["metrics"]["successes"])}
        refs.append(Reference(meta["policy"], meta["robot"], meta["paired_init_ids"], successes))
    return refs


def family(robot: str) -> str:
    """Schema variants of one robot (e.g. the padded Sawyer) share its simulator and initial states."""
    return robot.removesuffix("_padded")


def load_runs(root: Path) -> list[Run]:
    runs = []
    for cfg_path in sorted(Path(root).glob("*/config.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text())
        runs.append(Run(cfg_path.parent.name, cfg["name"], cfg["seed"], cfg_path.parent))
    return runs


def load_repeats(root: Path, runs: list[Run]) -> list[tuple[Run, Run]]:
    """(first evaluation, repeat) pairs: <root>/<run name>/eval/ holds a second evaluation of that run's checkpoint.
    The first evaluation stays the result of record; the repeat measures how far a rerun moves it."""
    by_name = {run.name: run for run in runs}
    repeats = []
    for path in sorted(p.parent for p in Path(root).glob("*/eval")):
        first = by_name[path.name]  # a repeat of a run that is not in the results is an error
        repeats.append((first, Run(first.name, first.experiment, first.seed, path)))
    return repeats


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def success_table(runs: list[Run]) -> str:
    rows = []
    for run in runs:
        for robot in run.robots():
            eps = run.episodes(robot)
            if not eps:
                continue
            k, n = sum(e["success"] for e in eps), len(eps)
            lo, hi = wilson_interval(k, n)
            lat = np.concatenate([e["latency_ms"] for e in eps])
            rows.append([run.experiment, run.seed, robot, f"{100 * k / n:.1f}%", f"{100 * lo:.1f}–{100 * hi:.1f}", n,
                         f"{np.percentile(lat, 50):.0f} / {np.percentile(lat, 95):.0f}", f"`{run.name}`"])
    return _table(["Experiment", "Seed", "Robot", "Success", "95% CI (Wilson)", "Episodes", "Latency p50 / p95 (ms)", "Run"], rows)


def _paired_vector(runs: list[Run], robot_family: str) -> tuple[dict, list[str]]:
    """(task, init) -> success averaged over the experiment's seeds, using only pairs every seed evaluated."""
    per_run, names = [], []
    for run in runs:
        for robot in run.robots():
            if family(robot) == robot_family:
                per_run.append({(e["task_index"], e["init_id"]): float(e["success"]) for e in run.episodes(robot)})
                names.append(run.name)
    if not per_run:
        return {}, []
    keys = set.intersection(*(set(d) for d in per_run))
    return {k: np.mean([d[k] for d in per_run]) for k in keys}, names


def comparison_rows(runs: list[Run]) -> list[list]:
    by_exp: dict[str, list[Run]] = {}
    for run in runs:
        by_exp.setdefault(run.experiment, []).append(run)
    pairs = [(f"{a} − {b}", by_exp.get(a, []), by_exp.get(b, []), fam) for a, b, fam in COMPARISONS]
    for exp, exp_runs in sorted(by_exp.items()):  # the noise floor: same config, different training seed
        seeds = sorted(exp_runs, key=lambda r: r.seed)
        if len(seeds) >= 2:
            for fam in ("franka_libero", "sawyer_metaworld"):
                pairs.append((f"{exp} seed {seeds[1].seed} − seed {seeds[0].seed} (noise floor)", [seeds[1]], [seeds[0]], fam))
    rows = []
    for label, runs_a, runs_b, fam in pairs:
        a, names_a = _paired_vector(runs_a, fam)
        b, names_b = _paired_vector(runs_b, fam)
        keys = sorted(set(a) & set(b))
        if not keys:
            continue
        diff, lo, hi = paired_bootstrap(np.array([a[k] for k in keys]), np.array([b[k] for k in keys]))
        runs_cell = ", ".join(f"`{n}`" for n in names_a + names_b)
        rows.append([label, fam, f"{100 * diff:+.1f}", f"{100 * lo:+.1f} to {100 * hi:+.1f}", len(keys), runs_cell])
    return rows


def comparison_table(runs: list[Run]) -> str:
    header = ["Comparison", "Robot", "Difference (points)", "95% CI (paired bootstrap)", "Paired episodes", "Runs"]
    return _table(header, comparison_rows(runs))


def reference_table(runs: list[Run], refs: list[Reference]) -> str:
    """Each released checkpoint next to our runs on the same tasks; paired by initial state where LeRobot used ours."""
    rows = []
    for ref in refs:
        tasks = sorted({task for task, _ in ref.successes})
        span = f"{tasks[0]}–{tasks[-1]}" if len(tasks) > 1 and tasks == list(range(tasks[0], tasks[-1] + 1)) else ", ".join(map(str, tasks))

        def row(model: str, outcomes: list[float], difference: str) -> list:
            k, n = int(sum(outcomes)), len(outcomes)
            lo, hi = wilson_interval(k, n)
            return [model, ref.robot, span, f"{100 * k / n:.1f}%", f"{100 * lo:.1f}–{100 * hi:.1f}", n, difference]

        rows.append(row(f"released SmolVLA `{ref.policy}`", list(ref.successes.values()), "—"))
        for run in runs:
            ours = {(e["task_index"], e["init_id"]): float(e["success"])
                    for robot in run.robots() if family(robot) == ref.robot
                    for e in run.episodes(robot) if e["task_index"] in tasks}
            if not ours:
                continue
            if ref.paired:
                keys = sorted(set(ours) & set(ref.successes))
                diff, lo, hi = paired_bootstrap(np.array([ours[k] for k in keys]), np.array([ref.successes[k] for k in keys]))
                rows.append(row(f"{run.experiment} s{run.seed}", [ours[k] for k in keys],
                                f"{100 * diff:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"))
            else:
                unpaired = "not paired: different initial states"
                rows.append(row(f"{run.experiment} s{run.seed}", list(ours.values()), unpaired))
    header = ["Model", "Robot", "Tasks", "Success", "95% CI (Wilson)", "Episodes",
              "Ours − released (paired bootstrap)"]
    return _table(header, rows)


def heldout_table(runs: list[Run]) -> str:
    rows = []
    for run in runs:
        for robot, m in (run.json("heldout.json") or {}).items():
            rows.append([run.experiment, run.seed, robot, f"{m['flow_loss']:.4f}", f"{m['action_mse']:.4f}", f"`{run.name}`"])
    return _table(["Experiment", "Seed", "Robot", "Held-out flow loss", "Held-out action MSE", "Run"], rows)


def world_model_table(runs: list[Run]) -> str:
    rows = []
    for run in runs:
        r = run.json("wm_eval.json")
        if r:
            for i, offset in enumerate((4, 8, 16)):
                rows.append([f"`{run.name}`", offset, f"{r['model'][i]:.4f}", f"{r['copy_current'][i]:.4f}",
                             f"{r['shuffled'][i]:.4f}", "pass" if r["g6_pass"] else "fail"])
    return _table(["Run", "Offset (steps)", "World model", "Copy-current", "Shuffled actions", "Gate G6"], rows)


def surprise_table(runs: list[Run]) -> str:
    rows = []
    for run in runs:
        for robot in run.robots():
            s = run.json(f"eval/{robot}/surprise.json")
            if s:
                fmt = lambda x, f: "n/a" if x is None else f.format(x)  # noqa: E731
                rows.append([f"`{run.name}`", robot, fmt(s["auroc"], "{:.3f}"), fmt(s["median_lead_steps"], "{:.0f}"),
                             fmt(s["false_alarm_rate"], "{:.2f}"), f"{s['threshold']:.4f}", f"{s['failures']}/{s['episodes']}"])
    header = ["Run", "Robot", "AUROC (failure)", "Median lead (steps)", "False-alarm rate", "Threshold", "Failures"]
    return _table(header, rows)


def repeat_table(repeats: list[tuple[Run, Run]]) -> str:
    rows = []
    for first, second in repeats:
        for robot in second.robots():
            a = {(e["task_index"], e["init_id"]): e["success"] for e in first.episodes(robot)}
            b = {(e["task_index"], e["init_id"]): e["success"] for e in second.episodes(robot)}
            keys = sorted(set(a) & set(b))
            x, y = np.array([a[k] for k in keys], float), np.array([b[k] for k in keys], float)
            diff, lo, hi = paired_bootstrap(y, x)
            rows.append([f"`{first.name}`", robot, f"{100 * x.mean():.1f}%", f"{100 * y.mean():.1f}%",
                         f"{int((x == y).sum())}/{len(keys)}", f"{100 * diff:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"])
    header = ["Run", "Robot", "First evaluation", "Repeat", "Same outcome", "Repeat − first (paired bootstrap)"]
    return _table(header, rows)


def render(runs: list[Run], refs: list[Reference] = (), repeats: list[tuple[Run, Run]] = ()) -> str:
    sections = [
        ("Success rate", success_table(runs)),
        ("Paired differences", comparison_table(runs)),
        ("Released SmolVLA checkpoints on the same tasks", reference_table(runs, list(refs))),
        ("Held-out demonstrations", heldout_table(runs)),
        ("World model against its baselines (cosine error, lower is better)", world_model_table(runs)),
        ("Surprise as a failure predictor", surprise_table(runs)),
        ("Same checkpoint, same initial states, evaluated twice", repeat_table(list(repeats))),
    ]
    return "\n\n".join(f"#### {title}\n\n{table}" for title, table in sections if table.count("\n") > 1)


def replace_block(text: str, block: str) -> str:
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
    return pattern.sub(lambda _: f"{BEGIN}\n{block}\n{END}", text)
