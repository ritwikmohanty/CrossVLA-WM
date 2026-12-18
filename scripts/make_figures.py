"""python scripts/make_figures.py [--runs results/runs] [--reference results/reference] [--out docs/figures]
                                 [--format svg|png]

Draws every results figure in the README from the same run files as make_tables.py. Nothing is typed by hand.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from crossvla.eval.report import comparison_rows, family, load_references, load_runs  # noqa: E402
from crossvla.eval.stats import wilson_interval  # noqa: E402

# One color per model family, in a fixed order (validated categorical palette); the released checkpoint is grey.
COLORS = {"spec": "#257de0", "joint_semantic": "#f47230", "joint_padded": "#00b894", "joint_none": "#f2a600",
          "joint_token": "#ee7fac", "joint_wm_aux": "#008a17", "joint_semantic_40k": "#6a4ce2",
          "joint_sawyer80": "#ec4647", "released": "#8a8a8a"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ROBOTS = {"franka_libero": "Franka · LIBERO-Spatial", "sawyer_metaworld": "Sawyer · Meta-World"}

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10,
    "svg.fonttype": "none", "svg.hashsalt": "crossvla",  # text stays text; ids are stable across runs
    "text.color": TEXT, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


NAMES = {"spec_libero": "LIBERO specialist", "spec_metaworld": "Meta-World specialist",
         "joint_semantic": "Joint, aligned by meaning", "joint_padded": "Joint, padded by index",
         "joint_none": "Joint, no robot conditioning", "joint_token": "Joint, robot as one token",
         "joint_wm_aux": "Joint, world-model loss", "joint_semantic_40k": "Joint, 40,000 steps",
         "joint_sawyer80": "Joint, 80% Sawyer data"}


def label(run) -> str:
    return f"{NAMES[run.experiment]} (seed {run.seed})"


def color(run) -> str:
    return COLORS["spec"] if run.experiment.startswith("spec") else COLORS[run.experiment]


def order(runs):
    rank = {"spec_libero": 0, "spec_metaworld": 0, "joint_semantic": 1, "joint_padded": 2, "joint_none": 3, "joint_token": 4,
            "joint_wm_aux": 5, "joint_semantic_40k": 6, "joint_sawyer80": 7}
    return sorted(runs, key=lambda r: (rank[r.experiment], r.seed))


def episodes_by_family(run, robot_family: str) -> list[dict]:
    return [e for robot in run.robots() if family(robot) == robot_family for e in run.episodes(robot)]


FORMAT = "svg"


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.{FORMAT}", bbox_inches="tight", dpi=150,
                metadata={"Date": None} if FORMAT == "svg" else None)
    plt.close(fig)


def success_figure(runs, refs, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharex=True)
    for ax, (robot, title) in zip(axes, ROBOTS.items()):
        rows = []
        for run in order(runs):
            eps = episodes_by_family(run, robot)
            if eps:
                rows.append((label(run), color(run), sum(e["success"] for e in eps), len(eps)))
        for ref in refs:  # only a reference that covers every task is comparable here
            if ref.robot == robot and len({t for t, _ in ref.successes}) == 10:
                rows.append(("Released SmolVLA (unpaired)", COLORS["released"], int(sum(ref.successes.values())),
                             len(ref.successes)))
        for y, (name, c, k, n) in enumerate(reversed(rows)):
            lo, hi = wilson_interval(k, n)
            ax.plot([100 * lo, 100 * hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(100 * k / n, y, "o", color=c, ms=8, mec="white", mew=1.5)
            ax.text(100 * hi + 2, y, f"{100 * k / n:.1f}%", va="center", fontsize=9)
        ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Episodes succeeded (%), 95% Wilson interval")
    fig.tight_layout(w_pad=3)
    save(fig, out, "success")


def noise_floor_name(row_label: str) -> str:
    """'spec_libero seed 1 − seed 0 (noise floor)' -> 'LIBERO specialist: seed 1 − seed 0 (noise floor)'."""
    experiment, seeds = row_label.removesuffix(" (noise floor)").split(" seed ", 1)
    return f"{NAMES[experiment]}: seed {seeds} (noise floor)"


def differences_figure(runs, out: Path) -> None:
    names = {"joint_semantic − spec_libero": "Joint − LIBERO specialist",
             "joint_semantic − spec_metaworld": "Joint − Meta-World specialist",
             "joint_semantic − joint_padded": "Aligned − padded",
             "joint_semantic − joint_none": "FiLM − no conditioning",
             "joint_semantic − joint_token": "FiLM − robot token",
             "joint_wm_aux − joint_semantic": "World-model loss − none",
             "joint_semantic_40k − joint_semantic": "40,000 − 20,000 steps",
             "joint_semantic_40k − spec_metaworld": "Joint at 40,000 steps − Meta-World specialist",
             "joint_sawyer80 − joint_semantic": "80% Sawyer − proportional mix",
             "joint_sawyer80 − spec_metaworld": "Joint, 80% Sawyer − Meta-World specialist"}
    rows = []
    for label_, robot, diff, ci, *_ in comparison_rows(runs):
        noise = label_.endswith("(noise floor)")
        name = noise_floor_name(label_) if noise else names[label_]
        lo, hi = (float(x) for x in ci.split(" to "))
        rows.append((f"{name}\n{ROBOTS[robot]}", float(diff), lo, hi, noise))
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 0.6))
    for y, (name, d, lo, hi, noise) in enumerate(reversed(rows)):
        c = COLORS["released"] if noise else (COLORS["spec"] if d > 0 else "#ec4647")
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(d, y, "D", color=c, ms=7, mec="white", mew=1.5)
        if d >= 0:  # the value sits beyond the interval's far end, clear of the zero line
            ax.text(hi + 2, y, f"{d:+.1f}", va="center", fontsize=9)
        else:
            ax.text(lo - 2, y, f"{d:+.1f}", va="center", ha="right", fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9)
    ax.set_xlabel("Difference in success rate (points), 95% paired bootstrap over (task, initial state)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-66, 35)
    fig.tight_layout()
    save(fig, out, "differences")


def task_names(robot: str) -> list[str]:
    tasks = yaml.safe_load(Path(f"configs/robots/{robot}.yaml").read_text())["data"]["tasks"]
    if robot == "franka_libero":  # every instruction is "pick up the black bowl <where> and place it on the plate"
        return [t["instruction"].removeprefix("pick up the black bowl ").removesuffix(" and place it on the plate")
                for t in tasks]
    return [t["env"].removesuffix("-v3") for t in tasks]


def per_task_figure(runs, refs, out: Path) -> None:
    columns_max = max(sum(1 for run in runs if episodes_by_family(run, robot)) + 1 for robot in ROBOTS)
    width = max(12, 2 * (0.8 * columns_max + 3.4))  # every column header gets room for "Specialist"
    gap = 2.2 / (0.8 * columns_max)  # wspace is a fraction of a panel's width: about 2.2 inches for the task names
    fig, axes = plt.subplots(1, 2, figsize=(width, 5.2), gridspec_kw={"wspace": gap})
    for ax, (robot, title) in zip(axes, ROBOTS.items()):
        columns, grid = [], []
        for run in order(runs):
            eps = episodes_by_family(run, robot)
            if eps:
                short = {"spec_libero": "Specialist", "spec_metaworld": "Specialist", "joint_semantic": "Aligned",
                         "joint_padded": "Padded", "joint_none": "No cond.", "joint_token": "Token",
                         "joint_wm_aux": "WM loss", "joint_semantic_40k": "40k steps", "joint_sawyer80": "80% Sawyer"}
                columns.append(f"{short[run.experiment]}\nseed {run.seed}")
                grid.append([np.mean([e["success"] for e in eps if e["task_index"] == t]) for t in range(10)])
        for ref in (r for r in refs if r.robot == robot):
            columns.append("Released\nSmolVLA")
            grid.append([np.mean([s for (t, _), s in ref.successes.items() if t == task])
                         if any(t == task for t, _ in ref.successes) else np.nan for task in range(10)])
        values = 100 * np.array(grid).T
        ax.axvline(len(columns) - 1.5, color="white", lw=6)  # the released checkpoint is not one of our runs
        ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, "—" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color=MUTED if np.isnan(v) else ("white" if v >= 60 else TEXT))
        ax.set_xticks(range(len(columns)), columns, fontsize=8)
        ax.set_yticks(range(10), task_names(robot), fontsize=8)
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=34)
    fig.text(0.5, 0.02, "Success per task (%). Ours: 20 episodes per cell. Released SmolVLA: 20 per cell on LIBERO "
             "(task 0 only), 10 per cell on Meta-World with different initial positions.", ha="center", fontsize=8,
             color=MUTED)
    save(fig, out, "per_task")


def world_model_figure(runs, out: Path) -> None:
    offsets = (4, 8, 16)
    series = {"model": ("World model", COLORS["spec"]), "copy_current": ("Copy-current (no change)", MUTED),
              "shuffled": ("Same model, another sample's actions", COLORS["joint_semantic"])}
    results = [r.json("wm_eval.json") for r in sorted(runs, key=lambda r: r.seed) if r.json("wm_eval.json")]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for result, marker in zip(results, "os"):
        for key, (_, c) in series.items():
            ax.plot(offsets, result[key], marker=marker, color=c, lw=2, ms=7, mec="white", mew=1.2)
    for key, (name, _) in series.items():  # direct labels at the line ends instead of a legend
        ax.text(16.6, results[-1][key][-1], name, va="center", fontsize=9)
    ax.set_xticks(offsets, [f"+{o} steps" for o in offsets])
    ax.set_xlim(3, 16.4)
    ax.set_ylabel("Held-out cosine error (1 − cos)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Predicting the future latent: both seeds (circles seed 0, squares seed 1)", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, "world_model")


def surprise_figure(runs, out: Path) -> None:
    rows = []
    for run in order(runs):
        for robot in run.robots():
            s = run.json(f"eval/{robot}/surprise.json")
            if s:
                rows.append((f"{label(run)}\non {ROBOTS[family(robot)].split(' · ')[0]}", color(run), s))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.32 * len(rows) + 1), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key, xlabel, xlim, ref in [
        (axes[0], "auroc", "AUROC: early surprise ranks failures above successes", (0.3, 0.9), 0.5),
        (axes[1], "false_alarm_rate", "False-alarm rate: successful episodes that cross the threshold", (0, 1), None),
    ]:
        for y, (_, c, s) in enumerate(reversed(rows)):
            ax.plot(s[key], y, "o", color=c, ms=8, mec="white", mew=1.5)
            ax.text(s[key] + 0.025 * (xlim[1] - xlim[0]), y, f"{s[key]:.2f}", va="center", fontsize=9)
        if ref is not None:
            ax.axvline(ref, color=MUTED, lw=1, ls="--")
            ax.text(ref, len(rows) - 0.4, " chance", fontsize=8, color=MUTED, va="bottom")
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=8)
    save(fig, out, "surprise")


def training_figure(runs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for run in order(r for r in runs if r.experiment != "world_model"):
        log = [json.loads(line) for line in (run.path / "metrics.jsonl").read_text().splitlines()]
        ax.plot([m["step"] for m in log], [m["loss"] for m in log], color=color(run), lw=1.2,
                ls=":" if run.experiment == "spec_metaworld" else "--" if run.seed == 1 else "-", label=label(run))
    ax.set_yscale("log")
    ax.set_xlabel("Training step (batch 32 × 2 accumulation)")
    ax.set_ylabel("Flow-matching loss (log scale)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))  # beside the plot, off the curves
    save(fig, out, "training")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs", type=Path)
    parser.add_argument("--reference", default="results/reference", type=Path)
    parser.add_argument("--out", default="docs/figures", type=Path)
    parser.add_argument("--format", default="svg", choices=["svg", "png"])
    args = parser.parse_args()
    global FORMAT
    FORMAT = args.format
    args.out.mkdir(parents=True, exist_ok=True)
    runs, refs = load_runs(args.runs), load_references(args.reference)
    policies = [r for r in runs if r.experiment != "world_model"]
    success_figure(policies, refs, args.out)
    differences_figure(runs, args.out)
    per_task_figure(policies, refs, args.out)
    world_model_figure(runs, args.out)
    surprise_figure(policies, args.out)
    training_figure(policies, args.out)
    print("\n".join(str(p) for p in sorted(args.out.glob(f"*.{FORMAT}"))))


if __name__ == "__main__":
    main()
