# CrossVLA-WM

One vision-language-action policy that drives two robots with different action spaces, a 7-D Franka arm in LIBERO and a 4-D Sawyer arm in Meta-World, plus a latent world model that predicts what each action chunk will do and measures how far the world strays from that prediction.

Built in two days, solo, on free Kaggle T4 GPUs. The design started as a written specification; [docs/report.md](docs/report.md) compares that plan with what was built, what worked and what did not.

## Results at a glance

![Success rate per model and robot](docs/figures/success.svg)

Every model ran 200 episodes per robot: 10 tasks × 20 fixed initial states, the same states for every model.

- **Sharing one checkpoint helped the Franka and hurt the Sawyer.** The joint model succeeds in 16.7 more LIBERO episodes per hundred than the LIBERO specialist, and 47.0 fewer Meta-World episodes than the Meta-World specialist. Both intervals exclude zero.
- **Aligning action dimensions by meaning beat padding them by index on the Sawyer** (+7.5 points), not measurably on the Franka (+3.2, interval spans zero). One padded seed on the Sawyer so far, so suggestive rather than settled.
- **The world model learned how actions change the scene.** It beats both sanity baselines at every horizon. But its surprise signal predicts failure only slightly better than chance (AUROC 0.55–0.70 in ten of twelve evaluations).
- **The Meta-World specialist matches the released SmolVLA Meta-World checkpoint** in the same simulator (60.0% vs 58.0%, different initial positions), with a from-scratch action head.

## The problem

Every robot speaks its own action language: how many dimensions, what each one means, which scale, and how the gripper is encoded. Small teams with two or three robot types either train one policy per robot and share nothing, or pad every action vector to the largest size and hope the model sorts it out. A reactive policy also acts without any notion of consequences, so it cannot tell that something went wrong until the episode has failed.

The question here: can a small model (about 0.5B parameters), trained on free GPUs, share what two robots have in common, keep apart only what differs, and know something about the consequences of its actions?

## How it works

### 1. The robot's body is a declared input

![Aligned by meaning vs padded by index](docs/diagrams/action_space.svg)

Each robot is a YAML schema ([Franka](configs/robots/franka_libero.yaml), [Sawyer](configs/robots/sawyer_metaworld.yaml)) that says what every action and state dimension means. A mapper moves native actions into seven named canonical slots with a validity mask, and back again exactly (unit-tested). The naive alternative, padding by index, is the same robot under [another schema](configs/robots/sawyer_metaworld_padded.yaml): its gripper lands in `rot_x`. That one file is the only difference between the two joint models, so the comparison isolates the alignment. Adding a robot means writing a schema, not changing model code.

### 2. One shared policy

![Policy architecture](docs/diagrams/architecture.svg)

SmolVLM2-500M supplies the vision encoder (frozen; its features are computed once and cached) and the language model (first 16 layers, LoRA r = 16). A flow-matching transformer head, written from scratch, turns noise into a 16-step chunk of canonical actions in 10 Euler steps. The loss counts only valid slots and divides by their number, so a 4-D robot's gradients are not shrunk by 4/7. In the joint models, a robot embedding drives FiLM in every head block, zero-initialised so training starts as if unconditioned. The controller executes 8 of the 16 actions, then plans again.

### 3. A world model that watches

![One control cycle](docs/diagrams/control_loop.svg)

A small transformer (4 layers, d = 384) predicts the frozen encoder's pooled latent 4, 8 and 16 steps ahead from the current latent, the canonical state and a candidate chunk. Before it is used, it must beat two baselines: predicting no change, and the same model fed another sample's actions (gate G6). During rollouts, 1 − cos between the +8 prediction and the latent actually reached is the surprise signal, tested as an early warning of failure.

## Results

Every figure and table is generated from the run directories in [`results/runs`](results/runs) by [`scripts/make_figures.py`](scripts/make_figures.py) and [`scripts/make_tables.py`](scripts/make_tables.py). No number is typed by hand, and every table row names its run.

### H1. Does one checkpoint cost either robot anything?

![Paired differences](docs/figures/differences.svg)

Differences are paired: both models ran from the same 200 (task, initial state) pairs, and the interval comes from resampling those pairs. The grey rows are the noise floor, the same joint configuration trained with two seeds: about 5 points apart on each robot.

The Franka gained 16.7 points from sharing; the Sawyer lost 47.0. Held-out demonstrations show the same split before any rollout: the joint models fit held-out LIBERO actions better than the LIBERO specialist (flow loss 0.162–0.172 vs 0.247) and held-out Meta-World actions worse than the Meta-World specialist (0.255–0.438 vs 0.174).

**One confound is not separated.** Every run trained for 20,000 steps. The joint models split them by data size, 53% LIBERO and 47% Meta-World, so each robot got about half the updates its specialist got. The Sawyer's loss may be interference from the Franka data, too few updates, or both. A joint run with 40,000 steps is the test, and it was not run.

### Where the Sawyer lost, and why single tasks are noisy

![Success per task](docs/figures/per_task.svg)

The joint models keep `drawer-close` (60–100%) but lose almost everything the specialist could do on doors and windows (specialist 90–100%, joint 0–15%). On the Franka, the two joint seeds disagree by up to 50 points on single tasks ("on the wooden cabinet": 5% vs 55%), which is why only the paired aggregates above are claimed.

### H2. Aligned by meaning vs padded by index

+7.5 points on the Sawyer (interval +2.8 to +12.2; each joint seed beats the padded run on its own), +3.2 on the Franka (−1.8 to +8.2, two padded seeds). On the Sawyer the padded model has a single seed so far and the seed-to-seed gap is about 5 points, so the Sawyer result is suggestive, not settled.

### World model and surprise (H5)

![World model against its baselines](docs/figures/world_model.svg)

The world model passes gate G6 at every horizon, for both seeds, and its lead over the shuffled-action baseline grows with the horizon: it uses the actions.

![Surprise as a failure predictor](docs/figures/surprise.svg)

As a failure detector it is weak. Early surprise (the mean over the first 4 control cycles) ranks eventual failures above successes with AUROC 0.55–0.70 in ten evaluations and below chance for the joint model on the Sawyer. The alarm threshold, the 95th percentile of per-step surprise on held-out demonstrations, fires in 77–95% of successful episodes: checked at every cycle of a long episode, a per-step threshold is crossed by chance. Per-episode calibration is the next thing to try; it was not tuned here after seeing these numbers, because that would tune the method on its own test set. The padded model has no Meta-World surprise row: the world model refuses a schema it was not trained on.

### Against released SmolVLA checkpoints

LeRobot's own evaluator ran `lerobot/smolvla_metaworld` on the same ten Meta-World tasks: 58.0% over 100 episodes, level with our specialist's 60.0%. Its initial positions differ from ours, so this compares levels, not paired episodes. `HuggingFaceVLA/smolvla_libero` finished only task 0 within the time limit (it queries the policy every step, 126 s per episode): 50.0% on our 20 initial states, where our runs score 70–90%. Task 0 is our easiest LIBERO task (the specialist scores 90% on it and 30.5% overall), so this shows that the simulator and initial states behave for a model we did not train; it does not rank the models.

<details>
<summary><b>All tables</b> (success with Wilson intervals, latency, paired differences, held-out losses, world model, surprise)</summary>

<!-- results:start -->
#### Success rate

| Experiment | Seed | Robot | Success | 95% CI (Wilson) | Episodes | Latency p50 / p95 (ms) | Run |
|---|---|---|---|---|---|---|---|
| joint_none | 0 | franka_libero | 45.5% | 38.7–52.4 | 200 | 145 / 164 | `joint_none_s0_20261215-161318` |
| joint_padded | 0 | franka_libero | 46.0% | 39.2–52.9 | 200 | 152 / 168 | `joint_padded_s0_20261213-103518` |
| joint_padded | 0 | sawyer_metaworld_padded | 5.5% | 3.1–9.6 | 200 | 132 / 141 | `joint_padded_s0_20261213-103518` |
| joint_padded | 1 | franka_libero | 42.0% | 35.4–48.9 | 200 | 145 / 161 | `joint_padded_s1_20261215-190144` |
| joint_semantic | 0 | franka_libero | 51.5% | 44.6–58.3 | 200 | 153 / 169 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 0 | sawyer_metaworld | 15.5% | 11.1–21.2 | 200 | 130 / 140 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 1 | franka_libero | 46.0% | 39.2–52.9 | 200 | 160 / 181 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 1 | sawyer_metaworld | 10.5% | 7.0–15.5 | 200 | 134 / 143 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 2 | franka_libero | 44.0% | 37.3–50.9 | 200 | 153 / 170 | `joint_semantic_s2_20261215-161318` |
| joint_token | 0 | franka_libero | 49.5% | 42.6–56.4 | 200 | 147 / 162 | `joint_token_s0_20261215-185813` |
| spec_libero | 0 | franka_libero | 30.5% | 24.5–37.2 | 200 | 149 / 168 | `spec_libero_s0_20261212-143726` |
| spec_metaworld | 0 | sawyer_metaworld | 60.0% | 53.1–66.5 | 200 | 128 / 139 | `spec_metaworld_s0_20261212-143726` |

#### Paired differences

| Comparison | Robot | Difference (points) | 95% CI (paired bootstrap) | Paired episodes | Runs |
|---|---|---|---|---|---|
| joint_semantic − spec_libero | franka_libero | +16.7 | +10.3 to +23.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `spec_libero_s0_20261212-143726` |
| joint_semantic − spec_metaworld | sawyer_metaworld | -47.0 | -54.0 to -39.8 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `spec_metaworld_s0_20261212-143726` |
| joint_semantic − joint_padded | franka_libero | +3.2 | -1.8 to +8.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_padded_s0_20261213-103518`, `joint_padded_s1_20261215-190144` |
| joint_semantic − joint_padded | sawyer_metaworld | +7.5 | +2.8 to +12.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_padded_s0_20261213-103518` |
| joint_semantic − joint_none | franka_libero | +1.7 | -4.8 to +8.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_none_s0_20261215-161318` |
| joint_semantic − joint_token | franka_libero | -2.3 | -9.2 to +4.3 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_token_s0_20261215-185813` |
| joint_semantic seed 1 − seed 0 (noise floor) | franka_libero | -5.5 | -13.0 to +2.5 | 200 | `joint_semantic_s1_20261213-141243`, `joint_semantic_s0_20261213-103518` |
| joint_semantic seed 1 − seed 0 (noise floor) | sawyer_metaworld | -5.0 | -10.5 to +0.0 | 200 | `joint_semantic_s1_20261213-141243`, `joint_semantic_s0_20261213-103518` |

#### Released SmolVLA checkpoints on the same tasks

| Model | Robot | Tasks | Success | 95% CI (Wilson) | Episodes | Ours − released (paired bootstrap) |
|---|---|---|---|---|---|---|
| released SmolVLA `HuggingFaceVLA/smolvla_libero` | franka_libero | 0 | 50.0% | 29.9–70.1 | 20 | — |
| joint_none s0 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (+10.0 to +45.0) |
| joint_padded s0 | franka_libero | 0 | 70.0% | 48.1–85.5 | 20 | +20.0 (-5.0 to +45.0) |
| joint_padded s1 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (+0.0 to +50.0) |
| joint_semantic s0 | franka_libero | 0 | 85.0% | 64.0–94.8 | 20 | +35.0 (+15.0 to +55.0) |
| joint_semantic s1 | franka_libero | 0 | 80.0% | 58.4–91.9 | 20 | +30.0 (+5.0 to +55.0) |
| joint_semantic s2 | franka_libero | 0 | 80.0% | 58.4–91.9 | 20 | +30.0 (+5.0 to +55.0) |
| joint_token s0 | franka_libero | 0 | 85.0% | 64.0–94.8 | 20 | +35.0 (+15.0 to +55.0) |
| spec_libero s0 | franka_libero | 0 | 90.0% | 69.9–97.2 | 20 | +40.0 (+15.0 to +65.0) |
| released SmolVLA `lerobot/smolvla_metaworld` | sawyer_metaworld | 0–9 | 58.0% | 48.2–67.2 | 100 | — |
| joint_padded s0 | sawyer_metaworld | 0–9 | 5.5% | 3.1–9.6 | 200 | not paired: different initial states |
| joint_semantic s0 | sawyer_metaworld | 0–9 | 15.5% | 11.1–21.2 | 200 | not paired: different initial states |
| joint_semantic s1 | sawyer_metaworld | 0–9 | 10.5% | 7.0–15.5 | 200 | not paired: different initial states |
| spec_metaworld s0 | sawyer_metaworld | 0–9 | 60.0% | 53.1–66.5 | 200 | not paired: different initial states |

#### Held-out demonstrations

| Experiment | Seed | Robot | Held-out flow loss | Held-out action MSE | Run |
|---|---|---|---|---|---|
| joint_none | 0 | franka_libero | 0.1691 | 0.1210 | `joint_none_s0_20261215-161318` |
| joint_none | 0 | sawyer_metaworld | 0.3263 | 0.1457 | `joint_none_s0_20261215-161318` |
| joint_padded | 0 | franka_libero | 0.1713 | 0.1195 | `joint_padded_s0_20261213-103518` |
| joint_padded | 0 | sawyer_metaworld_padded | 0.4210 | 0.1693 | `joint_padded_s0_20261213-103518` |
| joint_padded | 1 | franka_libero | 0.1616 | 0.1196 | `joint_padded_s1_20261215-190144` |
| joint_padded | 1 | sawyer_metaworld_padded | 0.3946 | 0.1586 | `joint_padded_s1_20261215-190144` |
| joint_semantic | 0 | franka_libero | 0.1716 | 0.1148 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 0 | sawyer_metaworld | 0.3524 | 0.1648 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 1 | franka_libero | 0.1628 | 0.1172 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 1 | sawyer_metaworld | 0.4377 | 0.1756 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 2 | franka_libero | 0.1685 | 0.1200 | `joint_semantic_s2_20261215-161318` |
| joint_semantic | 2 | sawyer_metaworld | 0.2552 | 0.1444 | `joint_semantic_s2_20261215-161318` |
| joint_token | 0 | franka_libero | 0.1650 | 0.1165 | `joint_token_s0_20261215-185813` |
| joint_token | 0 | sawyer_metaworld | 0.3551 | 0.1761 | `joint_token_s0_20261215-185813` |
| spec_libero | 0 | franka_libero | 0.2474 | 0.1176 | `spec_libero_s0_20261212-143726` |
| spec_metaworld | 0 | sawyer_metaworld | 0.1743 | 0.0745 | `spec_metaworld_s0_20261212-143726` |

#### World model against its baselines (cosine error, lower is better)

| Run | Offset (steps) | World model | Copy-current | Shuffled actions | Gate G6 |
|---|---|---|---|---|---|
| `world_model_s0_20261213-141121` | 4 | 0.0012 | 0.0016 | 0.0016 | pass |
| `world_model_s0_20261213-141121` | 8 | 0.0013 | 0.0024 | 0.0022 | pass |
| `world_model_s0_20261213-141121` | 16 | 0.0013 | 0.0036 | 0.0031 | pass |
| `world_model_s1_20261213-143459` | 4 | 0.0012 | 0.0016 | 0.0017 | pass |
| `world_model_s1_20261213-143459` | 8 | 0.0013 | 0.0024 | 0.0022 | pass |
| `world_model_s1_20261213-143459` | 16 | 0.0014 | 0.0036 | 0.0031 | pass |

#### Surprise as a failure predictor

| Run | Robot | AUROC (failure) | Median lead (steps) | False-alarm rate | Threshold | Failures |
|---|---|---|---|---|---|---|
| `joint_none_s0_20261215-161318` | franka_libero | 0.545 | 240 | 0.86 | 0.0023 | 109/200 |
| `joint_padded_s0_20261213-103518` | franka_libero | 0.591 | 248 | 0.80 | 0.0023 | 108/200 |
| `joint_padded_s1_20261215-190144` | franka_libero | 0.607 | 248 | 0.85 | 0.0023 | 116/200 |
| `joint_semantic_s0_20261213-103518` | franka_libero | 0.601 | 240 | 0.81 | 0.0023 | 97/200 |
| `joint_semantic_s0_20261213-103518` | sawyer_metaworld | 0.426 | 476 | 0.87 | 0.0018 | 169/200 |
| `joint_semantic_s1_20261213-141243` | franka_libero | 0.582 | 240 | 0.84 | 0.0023 | 108/200 |
| `joint_semantic_s1_20261213-141243` | sawyer_metaworld | 0.405 | 476 | 0.95 | 0.0018 | 179/200 |
| `joint_semantic_s2_20261215-161318` | franka_libero | 0.599 | 240 | 0.90 | 0.0023 | 112/200 |
| `joint_token_s0_20261215-185813` | franka_libero | 0.695 | 248 | 0.85 | 0.0023 | 101/200 |
| `spec_libero_s0_20261212-143726` | franka_libero | 0.591 | 240 | 0.82 | 0.0023 | 139/200 |
| `spec_metaworld_s0_20261212-143726` | sawyer_metaworld | 0.622 | 468 | 0.77 | 0.0018 | 80/200 |
<!-- results:end -->

</details>

## Planned vs built

The [specification](docs/report.md#the-plan) set seven hypotheses and nine experiments. The two-day build ran the core of them; the rest is listed, with the reason, in [docs/report.md](docs/report.md) and [DECISIONS.md](DECISIONS.md).

| Part | Status |
|---|---|
| Schema, mapper, normalizer, masked loss | Built and unit-tested (gate G1) |
| Specialist vs joint (H1), aligned vs padded (H2) | Run: 9 policies, 2,400 rollouts; round-2 Meta-World evaluation pending |
| Latent world model, detached (G6) and surprise (H5) | Built; passes G6; surprise is weak |
| SmolVLA baseline (RQ1) | Released checkpoints evaluated, not fine-tuned |
| Conditioning study none / token / FiLM (H4) | Run on LIBERO, one seed each; Meta-World evaluation pending |
| Mixing (RQ5), low-data transfer (H3) | Code for mixing exists; not run |
| Candidate selection with a scorer and an oracle (H6), world-model loss (H7) | Not built |
| Three seeds per headline variant | One per specialist, three for the joint model, two padded |

## Repository

```
crossvla/
  embodiment/   slot registry, schema, mapper, normalizer
  data/         window slicing, frozen vision encoder, feature cache, dataset, mixture sampler
  model/        backbone + LoRA, conditioning, flow-matching head, policy, world model
  control/      controller: observation -> native action chunk (+ world-model prediction)
  eval/         simulator adapters, rollouts, statistics, surprise metrics, tables
  train.py, train_world_model.py
scripts/        probe, cache_features, train, train_world_model, evaluate, analyze_surprise, make_tables, make_figures
configs/        robots/, experiments/, eval/init_states.yaml
results/        runs/ (configs, logs, per-episode results), reference/ (released SmolVLA), tables.md
docs/           report.md, diagrams/ (drawn), figures/ (generated)
kaggle/         the exact notebook cells for every GPU job
tests/          unit tests; they run offline on a CPU with a tiny stand-in backbone
```

## Reproduce

```bash
pip install -e ".[model,sim,test,figures]"
pytest
python scripts/make_tables.py --readme README.md
python scripts/make_figures.py
```

GPU jobs (probe, feature cache, training, evaluation) are listed with their exact commands in [kaggle/README.md](kaggle/README.md). Each run directory records its resolved config, git commit, dataset revisions, schema hashes and seed.

## Adding a robot

1. Write `configs/robots/<robot>.yaml`, mapping each native action and state dimension to a canonical slot (see the [Meta-World schema](configs/robots/sawyer_metaworld.yaml)).
2. Cache its features: `python scripts/cache_features.py --robot configs/robots/<robot>.yaml`.
3. List it under `robots:` in an experiment config.

The model gets one new embedding row; nothing else changes.

## Next steps, in order of what they would settle

1. Joint model at 40,000 steps, so each robot gets as many updates as its specialist: separates interference from under-training (H1).
2. Meta-World evaluation of the second padded seed: settles H2.
3. Per-episode surprise calibration, fixed before looking at rollouts (H5).
4. Conditioning on the Sawyer (H4), then Sawyer-weighted mixing (RQ5): the code exists, each is one config.
5. Candidate selection against an oracle (H6), then the world-model auxiliary loss (H7).
