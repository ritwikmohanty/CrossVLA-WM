# Build report: what was planned, what was built, what worked

This report sets the written plan against what the two-day build delivered. Every number comes from a run in [`results/runs`](../results/runs) or [`results/reference`](../results/reference); every change from the plan has a dated row in [DECISIONS.md](../DECISIONS.md).

## Summary

- **Built and tested:** the schema-driven action interface, a shared SmolVLM2 policy with a from-scratch flow-matching head and FiLM conditioning, a detached latent world model, a rollout harness for both simulators, and statistics that pair every comparison by initial state.
- **Run:** two seeds of each specialist, three seeds of the joint model aligned by meaning plus one trained for 40,000 steps, two padded joint models, one joint model each without robot conditioning, with the robot as a token and with the world-model loss, two world-model seeds: 3,000 rollouts in total (the seven round-2 models on LIBERO only so far), plus the released SmolVLA checkpoints as a reference.
- **Worked:** sharing helped the Franka (+24.4 points), and training the joint model twice as long added 9.8 more; aligning by meaning beat padding on the Sawyer (+7.5); the world model uses the actions (gate G6); the Meta-World specialist is level with the released SmolVLA Meta-World checkpoint.
- **Did not work:** sharing cost the Sawyer 47.0 points; surprise is a weak failure signal (AUROC about 0.6, false alarms 77–95%); the world-model loss gave no measurable gain on the Franka (+2.3, interval spans zero).
- **Not done:** the Meta-World evaluation of the round-2 models; the mixing and low-data studies; candidate selection and its oracle; three seeds for every variant; a fine-tuned SmolVLA baseline; rollout videos and failure labels.

## The plan

The written specification asked whether a 0.5B-parameter model on free GPUs can share what two robots have in common, keep apart what differs, and know something about the consequences of its actions. It had three parts: a declared embodiment (schema, canonical slots, mapper, normalizer), one shared policy (SmolVLM2-500M, LoRA, flow-matching head, conditioning), and one latent world model used three ways (auxiliary loss, candidate selection, surprise). It set seven hypotheses, nine experiments (E0–E8), four stretch goals and six gates. The build plan ([DECISIONS.md](../DECISIONS.md), 2026-12-12) cut it to E1, E2, E6 (detached) and E8 to fit two days.

## Hypotheses

| | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | One joint checkpoint is not worse than two specialists | **Mixed: rejected for the Sawyer** | Franka +24.4 (CI +19.2 to +29.7, two specialist seeds); Sawyer −47.0 (CI −54.0 to −39.8). At 40,000 steps the joint model gains a further 9.8 on the Franka (CI +3.3 to +16.3); its Sawyer result, which separates interference from under-training, is pending |
| H2 | Aligning slots by meaning beats padding by index | **Supported on the Sawyer, one padded seed** | Sawyer +7.5 (CI +2.8 to +12.2); Franka +3.2 (CI −1.8 to +8.2, two padded seeds) |
| H3 | Joint training helps the robot with little data | Not run | Low-data subsampling was not built |
| H4 | Conditioning matters only when the robot is ambiguous | **No measurable effect on the Franka; Sawyer pending** | FiLM − none +1.7 (CI −4.8 to +8.2); FiLM − token −2.3 (CI −9.2 to +4.3); one seed of each variant |
| H5 | Surprise predicts failure before it happens | **Weak** | AUROC 0.55–0.70 in ten of fourteen evaluations, 0.505 and 0.545 in two, 0.41–0.43 for the joint model on the Sawyer; false alarms 77–95% |
| H6 | Selection helps, up to an oracle ceiling | Not built | No progress scorer, no oracle |
| H7 | The world-model loss improves the policy | **No measurable effect on the Franka; Sawyer pending** | Auxiliary − without +2.3 (CI −4.2 to +8.8); one auxiliary seed against three joint seeds |

## Experiments

| | Planned | What happened |
|---|---|---|
| E0 | SmolVLA fine-tuned per robot through LeRobot, 3 seeds | Replaced by the released checkpoints, evaluated with LeRobot's own evaluator. Meta-World: 58.0% over 100 episodes (unpaired). LIBERO: task 0 only, 50.0% over our 20 initial states |
| E1 | Own head, one specialist per robot, 3 seeds | Done, 2 seeds each: LIBERO 30.5% / 15.0%; Meta-World 60.0% (seed 1 awaits Meta-World evaluation) |
| E2 | Joint, padded vs aligned, 3 seeds | Done: aligned 3 seeds (51.5% / 46.0% / 44.0% Franka, 15.5% / 10.5% Sawyer), padded 2 seeds (46.0% / 42.0% Franka, 5.5% Sawyer); round-2 seeds await Meta-World |
| E3 | Conditioning none / token / FiLM | LIBERO done, one seed each: none 45.5%, token 49.5%; Meta-World pending |
| E4 | Meta-World at 10 demos per task, alone vs with LIBERO | Not run |
| E5 | Mixtures: proportional, uniform, temperature, 80/20 | Not run; the temperature sampler exists and logs its delivered mix (proportional was used) |
| E6 | World model: none / auxiliary / detached + baselines | Detached: 2 seeds, passes G6. Auxiliary: 1 seed, 49.5% on LIBERO against 44.0–51.5% for the joint seeds without it; Meta-World pending |
| E7 | Selection with K = 1, 4, 8 and the oracle | Not built; the controller samples K = 1 |
| E8 | Surprise monitor on the rollouts | Done for all fourteen run-robot pairs logged with the world model |
| S1–S4 | Third embodiment, few-shot onboarding, CPU export, surprise-triggered recovery | Not started |

## Gates

| Gate | Status |
|---|---|
| G1 Schema round trip, zero gradient on masked slots | Passed (unit tests) |
| G2 Replay demos in simulation | Replaced: LeRobot datasets do not store simulator state, so exact replay is impossible. The probe instead checked gripper signs and image orientation against the data (`results/probe_frames.png`) |
| G3 Overfit one batch | Passed on the real backbone: flow loss 1.793 at step 1, 0.0033 at step 300 |
| G4 Baseline first | Not met: the reference checkpoints were evaluated after our models |
| G5 Noise floor before claims | Measured for every variant with two seeds: joint 5.5 points (Franka) and 5.0 (Sawyer), padded 4.0 (Franka), LIBERO specialist 15.5 |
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

**Sharing helped the Franka.** The joint models fit held-out LIBERO actions better than the LIBERO specialist (flow loss 0.162–0.172 vs 0.247–0.252) and succeed more often in simulation, with fewer LIBERO updates. Meta-World data seems to help, but the mechanism was not tested. The specialist side is noisy: its two seeds fit held-out actions equally well and succeed in 30.5% and 15.0% of episodes.

**Sharing hurt the Sawyer, and the cause is not separated.** The joint models fit held-out Meta-World actions 1.5 to 2.5 times as badly as the specialist (0.255–0.438 vs 0.174) and lose almost all door and window tasks. Each joint run sampled 53% LIBERO and 47% Meta-World windows over the same 20,000 steps, so the Sawyer got about half the updates of its specialist. Interference and under-training predict the same result here; the 40,000-step joint run separates them once it runs on Meta-World. On the Franka, doubling the steps added 9.8 points.

**Single tasks are noisy.** The joint seeds differ by up to 55 points on one LIBERO task and the specialist seeds by 80, while the joint seeds' overall rates are within 7.5 points of each other. Only paired aggregates are claimed.

**The world-model loss did not help measurably.** The auxiliary run scored 49.5% on LIBERO, inside the spread of the three joint seeds without it (44.0–51.5%). Its held-out LIBERO flow loss, 0.169, is also inside theirs. At the end of training the weighted world-model term was about a tenth of the total loss (0.013 of 0.110), so the backbone did feel it. One seed cannot exclude a gain of a few points.

**The world model learns dynamics, but surprise does not detect failure well.** Its prediction error stays nearly flat from +4 to +16 steps while both baselines grow, so it is using the actions. Early surprise separates failures from successes only slightly (AUROC about 0.6). A per-step threshold checked every cycle is crossed by chance in most episodes, which explains the false-alarm rate. For the joint model on the Sawyer, AUROC is below 0.5, but it rests on few successes (31 and 21 of 200, many of them on `drawer-close`); it was not investigated further.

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

## Compute

Twelve policy runs of 20,000 steps took 2.25–2.90 hours each on one T4 and the 40,000-step run took 5.33 (0.40–0.52 s per step: the mean of the logged step times; the plan's 200-step estimate was 0.39 s), about 38.0 T4-hours in total. Two world-model runs of 10,000 steps each, and 3,000 evaluation episodes on Kaggle T4s.

![Training loss](figures/training.svg)

The loss curves are not comparable across robots: a joint run's loss mixes both datasets, and the Meta-World specialist's demonstrations are easier to fit.

## What I would do next, in order

1. **Meta-World evaluation of the seven round-2 runs.** The 40,000-step run separates interference from under-training, the main open question in H1; the rest settle H2, H4 and H7 on the Sawyer.
2. **More seeds:** a third seed for each specialist first (the LIBERO specialist's two seeds are 15.5 points apart), then everywhere.
3. **Per-episode surprise calibration**, fixed before looking at rollouts (H5).
4. **Sawyer-weighted mixing** (RQ5). A config change.
5. **Selection against an oracle** (H6).
6. **Rollout videos and failure labels** for our models, to explain why the Sawyer fails on doors and windows.
