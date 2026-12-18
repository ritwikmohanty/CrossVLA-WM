# CrossVLA-WM

One vision-language-action policy that drives two robots with different action spaces, a 7-D Franka arm in LIBERO and a 4-D Sawyer arm in Meta-World, plus a latent world model that predicts what each action chunk will do and measures how far the world strays from that prediction.

Built in two days, solo, on free Kaggle T4 GPUs. The design started as a written specification; [docs/report.md](docs/report.md) compares that plan with what was built, what worked and what did not.

## Results at a glance

![Success rate per model and robot](docs/figures/success.svg)

Every evaluation is 200 episodes: 10 tasks × 20 fixed initial states, the same states for every model.

- **Sharing one checkpoint helped the Franka and hurt the Sawyer.** The joint model succeeds in 24.4 more LIBERO episodes per hundred than the LIBERO specialist, and 38.2 fewer Meta-World episodes than the Meta-World specialist. Both intervals exclude zero.
- **More training does not close the Sawyer's gap.** Twice the steps, so each robot gets about as many updates as its specialist, adds 9.8 points on the Franka and costs 7.8 on the Sawyer. The Sawyer's loss is not under-training.
- **A larger share of each batch does close part of it.** Giving the Sawyer 80% of the samples instead of 47% adds 14.9 points on the Sawyer and 11.3 on the Franka (both intervals exclude zero, two seeds). The joint model still ends 23.2 points below the Meta-World specialist.
- **Aligning action dimensions by meaning beats padding them by index only slightly** (+4.6 points on the Sawyer, +3.2 on the Franka); neither interval clearly excludes zero with two padded seeds.
- **How the model is told which robot it drives made no measurable difference.** With two seeds each, FiLM is within 3.1 points of no conditioning and of a robot token on both robots. The one-seed gaps reported before (10.2 and 11.3 points on the Sawyer) were seed noise: the second seeds moved by 20.5 and 16.5 points.
- **The world model learned how actions change the scene.** It beats both sanity baselines at every horizon. But its surprise signal predicts failure only slightly better than chance (AUROC 0.55–0.70 in eighteen of twenty-eight evaluations).
- **Training the backbone with the world model's loss changed nothing measurable** (+2.3 points on the Franka, −4.3 on the Sawyer; both intervals span zero).
- **The Meta-World specialist reaches the released SmolVLA Meta-World checkpoint's level** in the same simulator (seeds 60.0% and 46.0% vs 58.0%, different initial positions), with a from-scratch action head.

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

Differences are paired: both models ran from the same 200 (task, initial state) pairs, and the interval comes from resampling those pairs. The grey rows are the noise floor, the same configuration trained with two seeds: 1.5 to 20.5 points apart for the joint models (the widest on the Sawyer, for the models without FiLM), 14.0 and 15.5 for the specialists. The intervals resample episodes, not training seeds, so a difference smaller than its noise-floor rows is not claimed.

The Franka gained 24.4 points from sharing; the Sawyer lost 38.2. Held-out demonstrations show the same split before any rollout: the 20,000-step joint models fit held-out LIBERO actions better than the LIBERO specialist (flow loss 0.144–0.172 vs 0.247–0.252) and held-out Meta-World actions worse than the Meta-World specialist (0.225–0.438 vs 0.173–0.174).

Held-out loss does not settle a rollout result on its own. The two LIBERO specialist seeds fit held-out actions equally well (0.247 and 0.252) yet succeed in 30.5% and 15.0% of episodes, 15.5 points apart (interval −22.5 to −9.0); the two Meta-World specialist seeds (0.174 and 0.173) succeed in 60.0% and 46.0%. The specialists are the noisier side of this comparison.

**Not under-training.** A 20,000-step joint run splits its updates by data size, 53% LIBERO and 47% Meta-World, so each robot gets about half the updates its specialist gets. A joint run of 40,000 steps gives each robot about as many updates as its specialist. Against the three 20,000-step seeds it gains 9.8 points on the Franka (interval +3.3 to +16.3) and loses 7.8 on the Sawyer (−12.3 to −3.3), ending 46.0 points below the Meta-World specialist. One 40,000-step seed, but both intervals exclude zero. With equal updates the Sawyer still loses, and loses more, so the shared model trades the Sawyer for the Franka.

**The mix explains part of it (E5).** `joint_sawyer80` draws 80% of its samples from Meta-World instead of 47%, for the same 20,000 steps (the logged mix is 80.0% in both seeds). That is fewer Sawyer samples than the 40,000-step run got (about 16,000 steps' worth against 18,900), but a larger share of every batch. Against the three proportional seeds it gains 14.9 points on the Sawyer (interval +10.2 to +19.7) and 11.3 on the Franka (+5.6 to +17.2). Both seeds (27.0% and 32.5%) beat every proportional seed on the Sawyer (10.5–18.5%) and the 40,000-step run (7.0%), and fit held-out Meta-World actions better than any other joint model (0.225 and 0.234). The Franka gain is the size of the two seeds' own gap on the Franka (11.0 points), so the safe reading there is that a 20% share cost the Franka nothing. The model still ends 23.2 points below the Meta-World specialist (−29.5 to −17.0): the Sawyer's share of each batch matters more than its total count, and sharing still costs it about 23 episodes in 100.

### Where the Sawyer lost, and why single tasks are noisy

![Success per task](docs/figures/per_task.svg)

The aligned joint seeds keep `drawer-close` (60–100%) but fail `door-open` (0–5%) and mostly fail `window-open` (0–35%), which both specialist seeds solve in 75–100% of episodes. The two 80% Sawyer seeds recover `door-open` (50% and 30%) and `bin-picking` (50% and 60%), where the proportional seeds score 0–5% and 0–20%. Which Sawyer tasks a joint model solves changes from run to run: `window-close` ranges from 0% to 100% across joint runs, and from 0% to 100% between the two 80% Sawyer seeds alone. On the Franka, the two specialist seeds disagree by 80 points on one task ("on the cookie box": 85% vs 5%) and the three joint seeds by up to 55 ("on the wooden cabinet": 5%, 55% and 0%), which is why only the paired aggregates above are claimed.

### Rerunning one evaluation

Four round-1 checkpoints were evaluated a second time on Meta-World, from the same initial states with the same sampling seeds (table at the end of the results). Success rates moved by 0.5 to 3.0 points, every interval spanning zero, but 9.5–28% of single episodes changed outcome, most for the specialist. The code seeds both the simulator and the action noise, so the differences are numerical: GPU kernels or library versions that differed between sessions, amplified over up to 500 closed-loop steps. Package versions were not recorded per evaluation, so the cause is not pinned down. The first evaluation stays the result of record; the repeats are in [`results/repeats`](results/repeats). Rerun noise of a few points is smaller than the seed-to-seed gaps above, so it does not change any conclusion here.

### H2. Aligned by meaning vs padded by index

+4.6 points on the Sawyer (interval −0.0 to +9.2), +3.2 on the Franka (−1.8 to +8.2), two padded seeds against three aligned ones. With one padded seed the Sawyer gap was +7.5; the second padded seed scored 15.0% against the first's 5.5%, and the gap shrank. Alignment by meaning may help a little; these runs do not show it clearly.

### Conditioning on the robot (H4)

With two seeds of each, the three variants are level on both robots. FiLM − none: +0.2 on the Franka (−4.7 to +5.2), +0.1 on the Sawyer (−3.8 to +3.8). FiLM − token: −3.1 on the Franka (−8.6 to +2.2), +3.1 on the Sawyer (−0.2 to +6.3). With one seed each, no conditioning had led FiLM on the Sawyer by 10.2 points and the token had trailed it by 11.3, both intervals excluding zero. The second seeds reversed the order: no conditioning fell from 25.0% to 4.5%, the token rose from 3.5% to 20.0%. The one-seed gaps were seed noise, and an interval over episodes could not show it. The robot is never ambiguous here (different cameras, scenes and instructions), so H4 predicted no effect, and two seeds agree. Seed gaps of 16.5 and 20.5 points on the Sawyer also mean two seeds cannot rule out a small effect.

### The world model's loss inside the policy (H7)

A second world model reads the mean of the backbone's context tokens and predicts the future latent; its loss, times 10, is added to the flow loss, so its gradient reaches the LoRA layers. It changes nothing measurable: +2.3 points on the Franka (interval −4.2 to +8.8) and −4.3 on the Sawyer (−9.8 to +1.3), one seed against the three joint seeds.

### World model and surprise (H5)

![World model against its baselines](docs/figures/world_model.svg)

The world model passes gate G6 at every horizon, for both seeds, and its lead over the shuffled-action baseline grows with the horizon: it uses the actions.

![Surprise as a failure predictor](docs/figures/surprise.svg)

As a failure detector it is weak. Early surprise (the mean over the first 4 control cycles) ranks eventual failures above successes with AUROC 0.55–0.70 in eighteen of twenty-eight evaluations, 0.50–0.55 in three, and below chance (0.38–0.49) for four joint models on the Sawyer, each with 163 to 193 failures in 200 episodes. Three Sawyer evaluations reach 0.71–0.81, but the highest of them rests on 9 successes. The alarm threshold, the 95th percentile of per-step surprise on held-out demonstrations, fires in 68–100% of successful episodes: checked at every cycle of a long episode, a per-step threshold is crossed by chance. Per-episode calibration is the next thing to try; it was not tuned here after seeing these numbers, because that would tune the method on its own test set. The padded model has no Meta-World surprise row: the world model refuses a schema it was not trained on.

### Against released SmolVLA checkpoints

LeRobot's own evaluator ran `lerobot/smolvla_metaworld` on the same ten Meta-World tasks: 58.0% over 100 episodes, between our specialist's two seeds (60.0% and 46.0%). Its initial positions differ from ours, so this compares levels, not paired episodes. `HuggingFaceVLA/smolvla_libero` finished only task 0 within the time limit (it queries the policy every step, 126 s per episode): 50.0% on our 20 initial states, where our runs score 50–90%. Task 0 is our easiest LIBERO task (the first specialist seed scores 90% on it and 30.5% overall), so this shows that the simulator and initial states behave for a model we did not train; it does not rank the models.

<details>
<summary><b>All tables</b> (success with Wilson intervals, latency, paired differences, held-out losses, world model, surprise)</summary>

<!-- results:start -->
#### Success rate

| Experiment | Seed | Robot | Success | 95% CI (Wilson) | Episodes | Latency p50 / p95 (ms) | Run |
|---|---|---|---|---|---|---|---|
| joint_none | 0 | franka_libero | 45.5% | 38.7–52.4 | 200 | 145 / 164 | `joint_none_s0_20261215-161318` |
| joint_none | 0 | sawyer_metaworld | 25.0% | 19.5–31.4 | 200 | 120 / 130 | `joint_none_s0_20261215-161318` |
| joint_none | 1 | franka_libero | 48.5% | 41.7–55.4 | 200 | 149 / 169 | `joint_none_s1_20261217-203521` |
| joint_none | 1 | sawyer_metaworld | 4.5% | 2.4–8.3 | 200 | 126 / 137 | `joint_none_s1_20261217-203521` |
| joint_padded | 0 | franka_libero | 46.0% | 39.2–52.9 | 200 | 152 / 168 | `joint_padded_s0_20261213-103518` |
| joint_padded | 0 | sawyer_metaworld_padded | 5.5% | 3.1–9.6 | 200 | 132 / 141 | `joint_padded_s0_20261213-103518` |
| joint_padded | 1 | franka_libero | 42.0% | 35.4–48.9 | 200 | 145 / 161 | `joint_padded_s1_20261215-190144` |
| joint_padded | 1 | sawyer_metaworld_padded | 15.0% | 10.7–20.6 | 200 | 126 / 136 | `joint_padded_s1_20261215-190144` |
| joint_sawyer80 | 0 | franka_libero | 53.0% | 46.1–59.8 | 200 | 155 / 174 | `joint_sawyer80_s0_20261217-161721` |
| joint_sawyer80 | 0 | sawyer_metaworld | 27.0% | 21.3–33.5 | 200 | 132 / 145 | `joint_sawyer80_s0_20261217-161721` |
| joint_sawyer80 | 1 | franka_libero | 64.0% | 57.1–70.3 | 200 | 150 / 167 | `joint_sawyer80_s1_20261217-161721` |
| joint_sawyer80 | 1 | sawyer_metaworld | 32.5% | 26.4–39.3 | 200 | 138 / 151 | `joint_sawyer80_s1_20261217-161721` |
| joint_semantic_40k | 0 | franka_libero | 57.0% | 50.1–63.7 | 200 | 172 / 217 | `joint_semantic_40k_s0_20261216-091524` |
| joint_semantic_40k | 0 | sawyer_metaworld | 7.0% | 4.2–11.4 | 200 | 124 / 137 | `joint_semantic_40k_s0_20261216-091524` |
| joint_semantic | 0 | franka_libero | 51.5% | 44.6–58.3 | 200 | 153 / 169 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 0 | sawyer_metaworld | 15.5% | 11.1–21.2 | 200 | 130 / 140 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 1 | franka_libero | 46.0% | 39.2–52.9 | 200 | 160 / 181 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 1 | sawyer_metaworld | 10.5% | 7.0–15.5 | 200 | 134 / 143 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 2 | franka_libero | 44.0% | 37.3–50.9 | 200 | 153 / 170 | `joint_semantic_s2_20261215-161318` |
| joint_semantic | 2 | sawyer_metaworld | 18.5% | 13.7–24.5 | 200 | 128 / 139 | `joint_semantic_s2_20261215-161318` |
| joint_token | 0 | franka_libero | 49.5% | 42.6–56.4 | 200 | 147 / 162 | `joint_token_s0_20261215-185813` |
| joint_token | 0 | sawyer_metaworld | 3.5% | 1.7–7.0 | 200 | 125 / 135 | `joint_token_s0_20261215-185813` |
| joint_token | 1 | franka_libero | 51.0% | 44.1–57.8 | 200 | 154 / 173 | `joint_token_s1_20261217-203558` |
| joint_token | 1 | sawyer_metaworld | 20.0% | 15.0–26.1 | 200 | 131 / 142 | `joint_token_s1_20261217-203558` |
| joint_wm_aux | 0 | franka_libero | 49.5% | 42.6–56.4 | 200 | 171 / 215 | `joint_wm_aux_s0_20261216-091524` |
| joint_wm_aux | 0 | sawyer_metaworld | 10.5% | 7.0–15.5 | 200 | 130 / 143 | `joint_wm_aux_s0_20261216-091524` |
| spec_libero | 0 | franka_libero | 30.5% | 24.5–37.2 | 200 | 149 / 168 | `spec_libero_s0_20261212-143726` |
| spec_libero | 1 | franka_libero | 15.0% | 10.7–20.6 | 200 | 161 / 198 | `spec_libero_s1_20261216-131426` |
| spec_metaworld | 0 | sawyer_metaworld | 60.0% | 53.1–66.5 | 200 | 128 / 139 | `spec_metaworld_s0_20261212-143726` |
| spec_metaworld | 1 | sawyer_metaworld | 46.0% | 39.2–52.9 | 200 | 121 / 133 | `spec_metaworld_s1_20261216-154008` |

#### Paired differences

| Comparison | Robot | Difference (points) | 95% CI (paired bootstrap) | Paired episodes | Runs |
|---|---|---|---|---|---|
| joint_semantic − spec_libero | franka_libero | +24.4 | +19.2 to +29.7 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `spec_libero_s0_20261212-143726`, `spec_libero_s1_20261216-131426` |
| joint_semantic − spec_metaworld | sawyer_metaworld | -38.2 | -44.5 to -31.7 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `spec_metaworld_s0_20261212-143726`, `spec_metaworld_s1_20261216-154008` |
| joint_semantic − joint_padded | franka_libero | +3.2 | -1.8 to +8.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_padded_s0_20261213-103518`, `joint_padded_s1_20261215-190144` |
| joint_semantic − joint_padded | sawyer_metaworld | +4.6 | -0.0 to +9.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_padded_s0_20261213-103518`, `joint_padded_s1_20261215-190144` |
| joint_semantic − joint_none | franka_libero | +0.2 | -4.7 to +5.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_none_s0_20261215-161318`, `joint_none_s1_20261217-203521` |
| joint_semantic − joint_none | sawyer_metaworld | +0.1 | -3.8 to +3.8 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_none_s0_20261215-161318`, `joint_none_s1_20261217-203521` |
| joint_semantic − joint_token | franka_libero | -3.1 | -8.6 to +2.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_token_s0_20261215-185813`, `joint_token_s1_20261217-203558` |
| joint_semantic − joint_token | sawyer_metaworld | +3.1 | -0.2 to +6.3 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_token_s0_20261215-185813`, `joint_token_s1_20261217-203558` |
| joint_wm_aux − joint_semantic | franka_libero | +2.3 | -4.2 to +8.8 | 200 | `joint_wm_aux_s0_20261216-091524`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_wm_aux − joint_semantic | sawyer_metaworld | -4.3 | -9.8 to +1.3 | 200 | `joint_wm_aux_s0_20261216-091524`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_semantic_40k − joint_semantic | franka_libero | +9.8 | +3.3 to +16.3 | 200 | `joint_semantic_40k_s0_20261216-091524`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_semantic_40k − joint_semantic | sawyer_metaworld | -7.8 | -12.3 to -3.3 | 200 | `joint_semantic_40k_s0_20261216-091524`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_semantic_40k − spec_metaworld | sawyer_metaworld | -46.0 | -52.5 to -39.2 | 200 | `joint_semantic_40k_s0_20261216-091524`, `spec_metaworld_s0_20261212-143726`, `spec_metaworld_s1_20261216-154008` |
| joint_sawyer80 − joint_semantic | franka_libero | +11.3 | +5.6 to +17.2 | 200 | `joint_sawyer80_s0_20261217-161721`, `joint_sawyer80_s1_20261217-161721`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_sawyer80 − joint_semantic | sawyer_metaworld | +14.9 | +10.2 to +19.7 | 200 | `joint_sawyer80_s0_20261217-161721`, `joint_sawyer80_s1_20261217-161721`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_sawyer80 − spec_metaworld | sawyer_metaworld | -23.2 | -29.5 to -17.0 | 200 | `joint_sawyer80_s0_20261217-161721`, `joint_sawyer80_s1_20261217-161721`, `spec_metaworld_s0_20261212-143726`, `spec_metaworld_s1_20261216-154008` |
| joint_none seed 1 − seed 0 (noise floor) | franka_libero | +3.0 | -4.5 to +10.5 | 200 | `joint_none_s1_20261217-203521`, `joint_none_s0_20261215-161318` |
| joint_none seed 1 − seed 0 (noise floor) | sawyer_metaworld | -20.5 | -27.0 to -14.0 | 200 | `joint_none_s1_20261217-203521`, `joint_none_s0_20261215-161318` |
| joint_padded seed 1 − seed 0 (noise floor) | franka_libero | -4.0 | -11.0 to +3.0 | 200 | `joint_padded_s1_20261215-190144`, `joint_padded_s0_20261213-103518` |
| joint_padded seed 1 − seed 0 (noise floor) | sawyer_metaworld | +9.5 | +3.5 to +15.5 | 200 | `joint_padded_s1_20261215-190144`, `joint_padded_s0_20261213-103518` |
| joint_sawyer80 seed 1 − seed 0 (noise floor) | franka_libero | +11.0 | +3.0 to +19.0 | 200 | `joint_sawyer80_s1_20261217-161721`, `joint_sawyer80_s0_20261217-161721` |
| joint_sawyer80 seed 1 − seed 0 (noise floor) | sawyer_metaworld | +5.5 | -3.5 to +14.5 | 200 | `joint_sawyer80_s1_20261217-161721`, `joint_sawyer80_s0_20261217-161721` |
| joint_semantic seed 1 − seed 0 (noise floor) | franka_libero | -5.5 | -13.0 to +2.5 | 200 | `joint_semantic_s1_20261213-141243`, `joint_semantic_s0_20261213-103518` |
| joint_semantic seed 1 − seed 0 (noise floor) | sawyer_metaworld | -5.0 | -10.5 to +0.0 | 200 | `joint_semantic_s1_20261213-141243`, `joint_semantic_s0_20261213-103518` |
| joint_token seed 1 − seed 0 (noise floor) | franka_libero | +1.5 | -6.5 to +9.5 | 200 | `joint_token_s1_20261217-203558`, `joint_token_s0_20261215-185813` |
| joint_token seed 1 − seed 0 (noise floor) | sawyer_metaworld | +16.5 | +11.0 to +22.5 | 200 | `joint_token_s1_20261217-203558`, `joint_token_s0_20261215-185813` |
| spec_libero seed 1 − seed 0 (noise floor) | franka_libero | -15.5 | -22.5 to -9.0 | 200 | `spec_libero_s1_20261216-131426`, `spec_libero_s0_20261212-143726` |
| spec_metaworld seed 1 − seed 0 (noise floor) | sawyer_metaworld | -14.0 | -22.0 to -5.5 | 200 | `spec_metaworld_s1_20261216-154008`, `spec_metaworld_s0_20261212-143726` |

#### Released SmolVLA checkpoints on the same tasks

| Model | Robot | Tasks | Success | 95% CI (Wilson) | Episodes | Ours − released (paired bootstrap) |
|---|---|---|---|---|---|---|
| released SmolVLA `HuggingFaceVLA/smolvla_libero` | franka_libero | 0 | 50.0% | 29.9–70.1 | 20 | — |
| joint_none s0 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (+10.0 to +45.0) |
| joint_none s1 | franka_libero | 0 | 80.0% | 58.4–91.9 | 20 | +30.0 (+0.0 to +55.0) |
| joint_padded s0 | franka_libero | 0 | 70.0% | 48.1–85.5 | 20 | +20.0 (-5.0 to +45.0) |
| joint_padded s1 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (+0.0 to +50.0) |
| joint_sawyer80 s0 | franka_libero | 0 | 50.0% | 29.9–70.1 | 20 | +0.0 (-25.0 to +25.0) |
| joint_sawyer80 s1 | franka_libero | 0 | 65.0% | 43.3–81.9 | 20 | +15.0 (-20.0 to +45.0) |
| joint_semantic_40k s0 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (-5.0 to +50.0) |
| joint_semantic s0 | franka_libero | 0 | 85.0% | 64.0–94.8 | 20 | +35.0 (+15.0 to +55.0) |
| joint_semantic s1 | franka_libero | 0 | 80.0% | 58.4–91.9 | 20 | +30.0 (+5.0 to +55.0) |
| joint_semantic s2 | franka_libero | 0 | 80.0% | 58.4–91.9 | 20 | +30.0 (+5.0 to +55.0) |
| joint_token s0 | franka_libero | 0 | 85.0% | 64.0–94.8 | 20 | +35.0 (+15.0 to +55.0) |
| joint_token s1 | franka_libero | 0 | 70.0% | 48.1–85.5 | 20 | +20.0 (+0.0 to +45.0) |
| joint_wm_aux s0 | franka_libero | 0 | 90.0% | 69.9–97.2 | 20 | +40.0 (+15.0 to +65.0) |
| spec_libero s0 | franka_libero | 0 | 90.0% | 69.9–97.2 | 20 | +40.0 (+15.0 to +65.0) |
| spec_libero s1 | franka_libero | 0 | 60.0% | 38.7–78.1 | 20 | +10.0 (-15.0 to +35.0) |
| released SmolVLA `lerobot/smolvla_metaworld` | sawyer_metaworld | 0–9 | 58.0% | 48.2–67.2 | 100 | — |
| joint_none s0 | sawyer_metaworld | 0–9 | 25.0% | 19.5–31.4 | 200 | not paired: different initial states |
| joint_none s1 | sawyer_metaworld | 0–9 | 4.5% | 2.4–8.3 | 200 | not paired: different initial states |
| joint_padded s0 | sawyer_metaworld | 0–9 | 5.5% | 3.1–9.6 | 200 | not paired: different initial states |
| joint_padded s1 | sawyer_metaworld | 0–9 | 15.0% | 10.7–20.6 | 200 | not paired: different initial states |
| joint_sawyer80 s0 | sawyer_metaworld | 0–9 | 27.0% | 21.3–33.5 | 200 | not paired: different initial states |
| joint_sawyer80 s1 | sawyer_metaworld | 0–9 | 32.5% | 26.4–39.3 | 200 | not paired: different initial states |
| joint_semantic_40k s0 | sawyer_metaworld | 0–9 | 7.0% | 4.2–11.4 | 200 | not paired: different initial states |
| joint_semantic s0 | sawyer_metaworld | 0–9 | 15.5% | 11.1–21.2 | 200 | not paired: different initial states |
| joint_semantic s1 | sawyer_metaworld | 0–9 | 10.5% | 7.0–15.5 | 200 | not paired: different initial states |
| joint_semantic s2 | sawyer_metaworld | 0–9 | 18.5% | 13.7–24.5 | 200 | not paired: different initial states |
| joint_token s0 | sawyer_metaworld | 0–9 | 3.5% | 1.7–7.0 | 200 | not paired: different initial states |
| joint_token s1 | sawyer_metaworld | 0–9 | 20.0% | 15.0–26.1 | 200 | not paired: different initial states |
| joint_wm_aux s0 | sawyer_metaworld | 0–9 | 10.5% | 7.0–15.5 | 200 | not paired: different initial states |
| spec_metaworld s0 | sawyer_metaworld | 0–9 | 60.0% | 53.1–66.5 | 200 | not paired: different initial states |
| spec_metaworld s1 | sawyer_metaworld | 0–9 | 46.0% | 39.2–52.9 | 200 | not paired: different initial states |

#### Held-out demonstrations

| Experiment | Seed | Robot | Held-out flow loss | Held-out action MSE | Run |
|---|---|---|---|---|---|
| joint_none | 0 | franka_libero | 0.1691 | 0.1210 | `joint_none_s0_20261215-161318` |
| joint_none | 0 | sawyer_metaworld | 0.3263 | 0.1457 | `joint_none_s0_20261215-161318` |
| joint_none | 1 | franka_libero | 0.1658 | 0.1203 | `joint_none_s1_20261217-203521` |
| joint_none | 1 | sawyer_metaworld | 0.4268 | 0.1667 | `joint_none_s1_20261217-203521` |
| joint_padded | 0 | franka_libero | 0.1713 | 0.1195 | `joint_padded_s0_20261213-103518` |
| joint_padded | 0 | sawyer_metaworld_padded | 0.4210 | 0.1693 | `joint_padded_s0_20261213-103518` |
| joint_padded | 1 | franka_libero | 0.1616 | 0.1196 | `joint_padded_s1_20261215-190144` |
| joint_padded | 1 | sawyer_metaworld_padded | 0.3946 | 0.1586 | `joint_padded_s1_20261215-190144` |
| joint_sawyer80 | 0 | franka_libero | 0.1466 | 0.1218 | `joint_sawyer80_s0_20261217-161721` |
| joint_sawyer80 | 0 | sawyer_metaworld | 0.2339 | 0.0997 | `joint_sawyer80_s0_20261217-161721` |
| joint_sawyer80 | 1 | franka_libero | 0.1444 | 0.1217 | `joint_sawyer80_s1_20261217-161721` |
| joint_sawyer80 | 1 | sawyer_metaworld | 0.2250 | 0.0994 | `joint_sawyer80_s1_20261217-161721` |
| joint_semantic_40k | 0 | franka_libero | 0.2510 | 0.1029 | `joint_semantic_40k_s0_20261216-091524` |
| joint_semantic_40k | 0 | sawyer_metaworld | 0.4258 | 0.1559 | `joint_semantic_40k_s0_20261216-091524` |
| joint_semantic | 0 | franka_libero | 0.1716 | 0.1148 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 0 | sawyer_metaworld | 0.3524 | 0.1648 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 1 | franka_libero | 0.1628 | 0.1172 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 1 | sawyer_metaworld | 0.4377 | 0.1756 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 2 | franka_libero | 0.1685 | 0.1200 | `joint_semantic_s2_20261215-161318` |
| joint_semantic | 2 | sawyer_metaworld | 0.2552 | 0.1444 | `joint_semantic_s2_20261215-161318` |
| joint_token | 0 | franka_libero | 0.1650 | 0.1165 | `joint_token_s0_20261215-185813` |
| joint_token | 0 | sawyer_metaworld | 0.3551 | 0.1761 | `joint_token_s0_20261215-185813` |
| joint_token | 1 | franka_libero | 0.1644 | 0.1204 | `joint_token_s1_20261217-203558` |
| joint_token | 1 | sawyer_metaworld | 0.3419 | 0.1725 | `joint_token_s1_20261217-203558` |
| joint_wm_aux | 0 | franka_libero | 0.1685 | 0.1149 | `joint_wm_aux_s0_20261216-091524` |
| joint_wm_aux | 0 | sawyer_metaworld | 0.3819 | 0.1529 | `joint_wm_aux_s0_20261216-091524` |
| spec_libero | 0 | franka_libero | 0.2474 | 0.1176 | `spec_libero_s0_20261212-143726` |
| spec_libero | 1 | franka_libero | 0.2521 | 0.1203 | `spec_libero_s1_20261216-131426` |
| spec_metaworld | 0 | sawyer_metaworld | 0.1743 | 0.0745 | `spec_metaworld_s0_20261212-143726` |
| spec_metaworld | 1 | sawyer_metaworld | 0.1730 | 0.0783 | `spec_metaworld_s1_20261216-154008` |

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
| `joint_none_s0_20261215-161318` | sawyer_metaworld | 0.669 | 484 | 0.88 | 0.0018 | 150/200 |
| `joint_none_s1_20261217-203521` | franka_libero | 0.581 | 240 | 0.89 | 0.0023 | 103/200 |
| `joint_none_s1_20261217-203521` | sawyer_metaworld | 0.813 | 476 | 1.00 | 0.0018 | 191/200 |
| `joint_padded_s0_20261213-103518` | franka_libero | 0.591 | 248 | 0.80 | 0.0023 | 108/200 |
| `joint_padded_s1_20261215-190144` | franka_libero | 0.607 | 248 | 0.85 | 0.0023 | 116/200 |
| `joint_sawyer80_s0_20261217-161721` | franka_libero | 0.581 | 240 | 0.81 | 0.0023 | 94/200 |
| `joint_sawyer80_s0_20261217-161721` | sawyer_metaworld | 0.552 | 468 | 0.78 | 0.0018 | 146/200 |
| `joint_sawyer80_s1_20261217-161721` | franka_libero | 0.589 | 240 | 0.87 | 0.0023 | 72/200 |
| `joint_sawyer80_s1_20261217-161721` | sawyer_metaworld | 0.714 | 460 | 0.68 | 0.0018 | 135/200 |
| `joint_semantic_40k_s0_20261216-091524` | franka_libero | 0.579 | 240 | 0.81 | 0.0023 | 86/200 |
| `joint_semantic_40k_s0_20261216-091524` | sawyer_metaworld | 0.503 | 484 | 0.93 | 0.0018 | 186/200 |
| `joint_semantic_s0_20261213-103518` | franka_libero | 0.601 | 240 | 0.81 | 0.0023 | 97/200 |
| `joint_semantic_s0_20261213-103518` | sawyer_metaworld | 0.426 | 476 | 0.87 | 0.0018 | 169/200 |
| `joint_semantic_s1_20261213-141243` | franka_libero | 0.582 | 240 | 0.84 | 0.0023 | 108/200 |
| `joint_semantic_s1_20261213-141243` | sawyer_metaworld | 0.405 | 476 | 0.95 | 0.0018 | 179/200 |
| `joint_semantic_s2_20261215-161318` | franka_libero | 0.599 | 240 | 0.90 | 0.0023 | 112/200 |
| `joint_semantic_s2_20261215-161318` | sawyer_metaworld | 0.486 | 476 | 0.95 | 0.0018 | 163/200 |
| `joint_token_s0_20261215-185813` | franka_libero | 0.695 | 248 | 0.85 | 0.0023 | 101/200 |
| `joint_token_s0_20261215-185813` | sawyer_metaworld | 0.382 | 476 | 1.00 | 0.0018 | 193/200 |
| `joint_token_s1_20261217-203558` | franka_libero | 0.565 | 236 | 0.92 | 0.0023 | 98/200 |
| `joint_token_s1_20261217-203558` | sawyer_metaworld | 0.807 | 484 | 0.80 | 0.0018 | 160/200 |
| `joint_wm_aux_s0_20261216-091524` | franka_libero | 0.563 | 248 | 0.83 | 0.0023 | 101/200 |
| `joint_wm_aux_s0_20261216-091524` | sawyer_metaworld | 0.593 | 484 | 1.00 | 0.0018 | 179/200 |
| `spec_libero_s0_20261212-143726` | franka_libero | 0.591 | 240 | 0.82 | 0.0023 | 139/200 |
| `spec_libero_s1_20261216-131426` | franka_libero | 0.505 | 240 | 0.83 | 0.0023 | 170/200 |
| `spec_metaworld_s0_20261212-143726` | sawyer_metaworld | 0.622 | 468 | 0.77 | 0.0018 | 80/200 |
| `spec_metaworld_s1_20261216-154008` | sawyer_metaworld | 0.596 | 452 | 0.80 | 0.0018 | 108/200 |

#### Same checkpoint, same initial states, evaluated twice

| Run | Robot | First evaluation | Repeat | Same outcome | Repeat − first (paired bootstrap) |
|---|---|---|---|---|---|
| `joint_padded_s0_20261213-103518` | sawyer_metaworld_padded | 5.5% | 8.5% | 176/200 | +3.0 (-1.5 to +8.0) |
| `joint_semantic_s0_20261213-103518` | sawyer_metaworld | 15.5% | 14.0% | 181/200 | -1.5 (-5.5 to +2.5) |
| `joint_semantic_s1_20261213-141243` | sawyer_metaworld | 10.5% | 10.0% | 175/200 | -0.5 (-5.5 to +4.5) |
| `spec_metaworld_s0_20261212-143726` | sawyer_metaworld | 60.0% | 58.0% | 144/200 | -2.0 (-9.5 to +5.5) |
<!-- results:end -->

</details>

## Planned vs built

The [specification](docs/report.md#the-plan) set seven hypotheses and nine experiments. The two-day build ran the core of them; the rest is listed, with the reason, in [docs/report.md](docs/report.md) and [DECISIONS.md](DECISIONS.md).

| Part | Status |
|---|---|
| Schema, mapper, normalizer, masked loss | Built and unit-tested (gate G1) |
| Specialist vs joint (H1), aligned vs padded (H2) | Run: 17 policies (one at 40,000 steps), 6,000 rollouts, plus 800 repeated to measure rollout noise |
| Latent world model, detached (G6) and surprise (H5) | Built; passes G6; surprise is weak |
| SmolVLA baseline (RQ1) | Released checkpoints evaluated, not fine-tuned |
| Conditioning study none / token / FiLM (H4) | Run on both robots, two seeds each of none and token |
| Mixing (RQ5) | Proportional and 80% Sawyer run, two seeds of 80%; uniform and temperature not run |
| Low-data transfer (H3) | Not run |
| World-model auxiliary loss (H7) | Run on both robots, one seed |
| Candidate selection with a scorer and an oracle (H6) | Not built |
| Three seeds per headline variant | Two per specialist, three for the joint model, two for padded, none, token and 80% Sawyer |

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

1. A mixing sweep between 47% and 80% Sawyer and beyond (RQ5): where the Sawyer stops gaining and the Franka starts losing. Each point is one config line.
2. A third seed for each specialist and each conditioning variant: seed gaps reach 15.5 points for the specialists and 20.5 for the joint models on the Sawyer.
3. Per-episode surprise calibration, fixed before looking at rollouts (H5).
4. Candidate selection against an oracle (H6).
