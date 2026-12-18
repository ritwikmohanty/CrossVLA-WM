# Build report: what was planned, what was built, what worked

This report sets the written plan against what the two-day build delivered. Every number comes from a run in [`results/runs`](../results/runs) or [`results/reference`](../results/reference); every change from the plan has a dated row in [DECISIONS.md](../DECISIONS.md).

## Summary

- **Built and tested:** the schema-driven action interface, a shared SmolVLM2 policy with a from-scratch flow-matching head and FiLM conditioning, a detached latent world model, a rollout harness for both simulators, and statistics that pair every comparison by initial state.
- **Run:** two seeds of each specialist, three seeds of the joint model aligned by meaning plus one trained for 40,000 steps, two padded joint models, two seeds each of the joint model without robot conditioning, with the robot as a token and with 80% Sawyer samples, one with the world-model loss, two world-model seeds: 6,000 rollouts in total, 800 more repeating four evaluations to measure rerun noise, plus the released SmolVLA checkpoints as a reference.
- **Worked:** sharing helped the Franka (+24.4 points), and training the joint model twice as long added 9.8 more; giving the Sawyer 80% of the samples recovered 14.9 of its points without costing the Franka; the world model uses the actions (gate G6); the Meta-World specialist reaches the released SmolVLA Meta-World checkpoint's level.
- **Did not work:** sharing cost the Sawyer 38.2 points, and twice the training made it worse (−7.8), so the cost is not under-training, and even at 80% of the samples the Sawyer stays 23.2 points below its specialist; the conditioning variants made no measurable difference (a one-seed gap of 10.2 points vanished with second seeds); aligning by meaning beat padding only slightly (+4.6 on the Sawyer, interval reaches zero); surprise is a weak failure signal (AUROC about 0.6, false alarms 68–100%); the world-model loss gave no measurable gain on either robot.
- **Not done:** a full mixing sweep (only proportional and 80% Sawyer) and the low-data study; candidate selection and its oracle; three seeds for every variant; a fine-tuned SmolVLA baseline; rollout videos and failure labels.

## The plan

The written specification asked whether a 0.5B-parameter model on free GPUs can share what two robots have in common, keep apart what differs, and know something about the consequences of its actions. It had three parts: a declared embodiment (schema, canonical slots, mapper, normalizer), one shared policy (SmolVLM2-500M, LoRA, flow-matching head, conditioning), and one latent world model used three ways (auxiliary loss, candidate selection, surprise). It set seven hypotheses, nine experiments (E0–E8), four stretch goals and six gates. The build plan ([DECISIONS.md](../DECISIONS.md), 2026-12-12) cut it to E1, E2, E6 (detached) and E8 to fit two days.

## Hypotheses

| | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | One joint checkpoint is not worse than two specialists | **Mixed: rejected for the Sawyer** | Franka +24.4 (CI +19.2 to +29.7); Sawyer −38.2 (CI −44.5 to −31.7); two seeds of each specialist. At 40,000 steps, with equal updates per robot, the joint model gains 9.8 on the Franka (CI +3.3 to +16.3) and loses 7.8 on the Sawyer (CI −12.3 to −3.3): not under-training. With 80% Sawyer samples the Sawyer gap shrinks to −23.2 (CI −29.5 to −17.0) |
| H2 | Aligning slots by meaning beats padding by index | **Weak: small gain, intervals reach zero** | Sawyer +4.6 (CI −0.0 to +9.2); Franka +3.2 (CI −1.8 to +8.2); two padded seeds. With one padded seed the Sawyer gap was +7.5 |
| H3 | Joint training helps the robot with little data | Not run | Low-data subsampling was not built |
| H4 | Conditioning matters only when the robot is ambiguous | **Supported: no measurable effect, two seeds each** | Franka: FiLM − none +0.2 (CI −4.7 to +5.2), FiLM − token −3.1 (CI −8.6 to +2.2). Sawyer: FiLM − none +0.1 (CI −3.8 to +3.8), FiLM − token +3.1 (CI −0.2 to +6.3). With one seed each the Sawyer gaps were −10.2 and +11.3; the second seeds moved by 20.5 and 16.5 points and reversed them |
| H5 | Surprise predicts failure before it happens | **Weak** | AUROC 0.55–0.70 in eighteen of twenty-eight evaluations, 0.50–0.55 in three, 0.71–0.81 in three on the Sawyer, 0.38–0.49 for four joint models on the Sawyer; false alarms 68–100% |
| H6 | Selection helps, up to an oracle ceiling | Not built | No progress scorer, no oracle |
| H7 | The world-model loss improves the policy | **No measurable effect** | Auxiliary − without: Franka +2.3 (CI −4.2 to +8.8), Sawyer −4.3 (CI −9.8 to +1.3); one auxiliary seed against three joint seeds |

## Experiments

| | Planned | What happened |
|---|---|---|
| E0 | SmolVLA fine-tuned per robot through LeRobot, 3 seeds | Replaced by the released checkpoints, evaluated with LeRobot's own evaluator. Meta-World: 58.0% over 100 episodes (unpaired). LIBERO: task 0 only, 50.0% over our 20 initial states |
| E1 | Own head, one specialist per robot, 3 seeds | Done, 2 seeds each: LIBERO 30.5% / 15.0%; Meta-World 60.0% / 46.0% |
| E2 | Joint, padded vs aligned, 3 seeds | Done: aligned 3 seeds (51.5% / 46.0% / 44.0% Franka, 15.5% / 10.5% / 18.5% Sawyer), padded 2 seeds (46.0% / 42.0% Franka, 5.5% / 15.0% Sawyer) |
| E3 | Conditioning none / token / FiLM | Done, two seeds each of none and token: none 45.5% / 48.5% Franka, 25.0% / 4.5% Sawyer; token 49.5% / 51.0% Franka, 3.5% / 20.0% Sawyer; against FiLM's three seeds |
| E4 | Meta-World at 10 demos per task, alone vs with LIBERO | Not run |
| E5 | Mixtures: proportional, uniform, temperature, 80/20 | Proportional (53% / 47%) and 80% Sawyer, two seeds: 53.0% / 64.0% Franka, 27.0% / 32.5% Sawyer. Uniform and temperature not run: proportional is already near uniform here |
| E6 | World model: none / auxiliary / detached + baselines | Detached: 2 seeds, passes G6. Auxiliary: 1 seed, 49.5% Franka and 10.5% Sawyer, inside the joint seeds' spread without it (44.0–51.5%, 10.5–18.5%) |
| E7 | Selection with K = 1, 4, 8 and the oracle | Not built; the controller samples K = 1 |
| E8 | Surprise monitor on the rollouts | Done for all twenty-eight run-robot pairs logged with the world model (padded runs cannot be: the world model refuses their schema) |
| S1–S4 | Third embodiment, few-shot onboarding, CPU export, surprise-triggered recovery | Not started |

## Gates

| Gate | Status |
|---|---|
| G1 Schema round trip, zero gradient on masked slots | Passed (unit tests) |
| G2 Replay demos in simulation | Replaced: LeRobot datasets do not store simulator state, so exact replay is impossible. The probe instead checked gripper signs and image orientation against the data (`results/probe_frames.png`) |
| G3 Overfit one batch | Passed on the real backbone: flow loss 1.793 at step 1, 0.0033 at step 300 |
| G4 Baseline first | Not met: the reference checkpoints were evaluated after our models |
| G5 Noise floor before claims | Measured for every variant with two seeds: joint aligned 5.5 (Franka) and 5.0 (Sawyer), padded 4.0 and 9.5, none 3.0 and 20.5, token 1.5 and 16.5, 80% Sawyer 11.0 and 5.5, specialists 15.5 (LIBERO) and 14.0 (Meta-World). Rerunning one evaluation moves its rate by 0.5–3.0 points |
| G6 World model beats copy-current and shuffled actions | Passed at every offset, both seeds |

## Components against the specification

| Spec section | As built |
|---|---|
| 5.1 Schema and canonical space | As specified: 7 slots in a registry, masks, per-robot p1–p99 normalizer from the training split, schema hashes recorded with every run. Meta-World demo commands are clipped to ±1 before normalizing (they reach ±11; the simulator clips at ±1) |
| 5.2 Backbone | As specified, with 16 pooled tokens per image instead of 64 to fit the T4s |
| 5.3 Conditioning | All three variants built; FiLM per head block, zero-initialised |
| 5.4 Flow-matching head | As specified: H = 16, d 512, 6 layers, 8 heads, τ weighted toward noise, 10 Euler steps, 8 executed |
| 5.5 World model | Both modes. Detached: its input is the pooled frozen latent plus canonical state, so it trains on the cache alone; it scores surprise for every run. Auxiliary: a second world model reads the mean of the backbone's context, as specified, and its loss times 10 trains the LoRA layers. The weight is not in the specification; it was set from the logged loss scales, not tuned |
| 5.6 Progress scorer | Not built |
| 5.7 Data and mixture sampler | Built, with dataset revisions pinned; low-data subsampling not built |
| 6 Training | AdamW with separate learning rates for the head and LoRA, warmup then cosine decay, clipping at 1.0, fp16 autocast with a gradient scaler, accumulation 2. No weight EMA |
| 7 Controller | K = 1 with surprise logging; no selection, no oracle |
| 8 Evaluation | Paired initial states, 20 per task, Wilson intervals, paired bootstrap, latency p50/p95 on the T4. No rollout videos or failure taxonomy for our models |
| Engineering | Plain OmegaConf instead of Hydra, run directories committed to the repo instead of W&B, decision log, every table and figure generated from runs |

## What the results mean

**Sharing helped the Franka.** The 20,000-step joint models fit held-out LIBERO actions better than the LIBERO specialist (flow loss 0.144–0.172 vs 0.247–0.252) and succeed more often in simulation, with fewer LIBERO updates. Meta-World data seems to help, but the mechanism was not tested; even a 20% LIBERO share did not hurt it. The specialist side is noisy: its two seeds fit held-out actions equally well and succeed in 30.5% and 15.0% of episodes (Meta-World: 60.0% and 46.0%).

**Sharing hurt the Sawyer; more training does not fix it, a larger share helps.** The joint models fit held-out Meta-World actions 1.3 to 2.5 times as badly as the specialist (0.225–0.438 vs 0.173–0.174) and fail `door-open` and mostly `window-open`, which both specialist seeds solve. Each 20,000-step joint run sampled 53% LIBERO and 47% Meta-World windows, so the Sawyer got about half the updates of its specialist. The 40,000-step run gave it about as many: the Franka gained 9.8 points and the Sawyer lost 7.8. Under-training does not explain the Sawyer's loss. At 80% Meta-World samples, fewer Sawyer samples in total than the 40,000-step run (about 16,000 steps' worth against 18,900) but a larger share of every batch, the Sawyer gains 14.9 points over the proportional mix (CI +10.2 to +19.7) and recovers `door-open` and `bin-picking`. So the share of each batch matters more than the total count, which points at competition between the robots inside the shared model. Even so the joint model stays 23.2 points below the specialist.

**How the robot is conditioned made no measurable difference.** With one seed each, no conditioning scored 25.0% on the Sawyer, more than every FiLM seed (10.5–18.5%), and the robot as one token 3.5%: intervals over episodes excluded zero both times. Second seeds scored 4.5% and 20.0%, reversing the order, and with two seeds each FiLM is within 3.1 points of either alternative on both robots. The lesson is about method: a paired interval over episodes says nothing about training-seed variance, which on the Sawyer reached 20.5 points. That is why every claim here is checked against the noise-floor rows.

**Single tasks are noisy.** The joint seeds differ by up to 55 points on one LIBERO task and the specialist seeds by 80, while the joint seeds' overall rates are within 7.5 points of each other. Only paired aggregates are claimed.

**The world-model loss did not help measurably.** The auxiliary run scored 49.5% on LIBERO and 10.5% on Meta-World, inside the spread of the three joint seeds without it (44.0–51.5% and 10.5–18.5%). Its held-out flow losses, 0.169 and 0.382, are also inside theirs. At the end of training the weighted world-model term was about a tenth of the total loss (0.013 of 0.110), so the backbone did feel it. One seed cannot exclude a gain of a few points.

**The world model learns dynamics, but surprise does not detect failure well.** Its prediction error stays nearly flat from +4 to +16 steps while both baselines grow, so it is using the actions. Early surprise separates failures from successes only slightly (AUROC about 0.6). A per-step threshold checked every cycle is crossed by chance in most episodes, which explains the false-alarm rate. For four joint models on the Sawyer, AUROC is below 0.5, but each rests on few successes (7 to 37 of 200, many of them on `drawer-close`); the highest values (0.71–0.81, also on the Sawyer) rest on 9 to 65 successes. Neither was investigated further.

**One evaluation is not exactly repeatable.** Four round-1 checkpoints were evaluated twice on Meta-World with the same initial states and sampling seeds. Their rates moved by 0.5–3.0 points, every interval spanning zero, while 9.5–28% of single episodes changed outcome. The code seeds the simulator and the action noise, so the cause is numerical (GPU kernels or library versions between sessions), amplified over up to 500 closed-loop steps; versions were not logged per evaluation. The first evaluation is the result of record.

## What went wrong during the build, and how it was found

| Problem | How it showed up | Fix |
|---|---|---|
| LIBERO dataset metadata points episodes at the wrong files | LeRobot downloaded files that did not hold the requested episodes | Locate each episode from the parquet footers, download those files first |
| Meta-World demo commands reach ±11 | The probe's percentiles (p99 of y: 10.9) | Clip to the simulator's ±1 before normalizing |
| Kaggle's torchao 0.10 breaks peft's LoRA | LoRA setup failed | Uninstall torchao in the setup cell |
| EGL segfaulted on Kaggle | Rendering probe | Install the NVIDIA EGL vendor file (`kaggle/setup_rendering.sh`) |
| Meta-World fails to build scenes under MuJoCo 4 | Import errors | Pin MuJoCo 3.3 |
| A smoke test's 2-episode result was kept by the full run | Resume logic | Skip a task only if it ran on the same initial states |
| A robosuite cleanup error at exit looked like a crash | Misread during the smoke test; a debug run showed `success=True` | Documented as harmless; it appears twice per LIBERO process |
| The first two world-model runs' directories were lost | Their G6 numbers were logged, the directories were gone | Reran; the reruns' evaluation matches the logged numbers to every digit |
| Kaggle GPU quota ran short | 3 hours left for the week | Evaluation moved to later sessions; reference runs capped at 80 minutes |
| Released LIBERO checkpoint ran out of memory | LeRobot builds all ten tasks' simulators at once | One task per process |
| Released Meta-World checkpoint refused its input | Camera named `observation.image` vs `observation.images.camera1` | `--rename_map` |
| Released LIBERO checkpoint finished one task in 80 minutes | It queries the policy every step: 126 s per episode | Reported as task 0 only |
| The last Meta-World session evaluated four round-1 runs again | 2,200 episodes logged instead of 1,400 | The script skips a run only when its results are attached, and the attached copies of those runs had none. Kept as a measurement of rerun noise, apart from the results of record |

## Compute

Sixteen policy runs of 20,000 steps took 2.25–2.91 hours each on one T4 and the 40,000-step run took 5.33 (0.40–0.52 s per step: the mean of the logged step times; the plan's 200-step estimate was 0.39 s), about 49.4 T4-hours in total. Two world-model runs of 10,000 steps each, and 6,800 evaluation episodes on Kaggle T4s (6,000 results of record and 800 repeats).

![Training loss](figures/training.svg)

The loss curves are not comparable across robots: a joint run's loss mixes both datasets, and the Meta-World specialist's demonstrations are easier to fit.

## What I would do next, in order

1. **A mixing sweep** (RQ5) between 47% and 80% Sawyer and beyond, to find where the Sawyer stops gaining and the Franka starts losing. One config line per point.
2. **More seeds:** a third seed for each specialist (their two seeds are 14.0 and 15.5 points apart) and each conditioning variant (20.5 and 16.5 on the Sawyer), then everywhere.
3. **Per-episode surprise calibration**, fixed before looking at rollouts (H5).
4. **Selection against an oracle** (H6).
5. **Rollout videos and failure labels** for our models, to explain why the Sawyer fails on doors and windows.
