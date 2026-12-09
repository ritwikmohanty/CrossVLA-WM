#### Success rate

| Experiment | Seed | Robot | Success | 95% CI (Wilson) | Episodes | Latency p50 / p95 (ms) | Run |
|---|---|---|---|---|---|---|---|
| joint_none | 0 | franka_libero | 45.5% | 38.7–52.4 | 200 | 145 / 164 | `joint_none_s0_20261215-161318` |
| joint_padded | 0 | franka_libero | 46.0% | 39.2–52.9 | 200 | 152 / 168 | `joint_padded_s0_20261213-103518` |
| joint_padded | 0 | sawyer_metaworld_padded | 5.5% | 3.1–9.6 | 200 | 132 / 141 | `joint_padded_s0_20261213-103518` |
| joint_padded | 1 | franka_libero | 42.0% | 35.4–48.9 | 200 | 145 / 161 | `joint_padded_s1_20261215-190144` |
| joint_semantic_40k | 0 | franka_libero | 57.0% | 50.1–63.7 | 200 | 172 / 217 | `joint_semantic_40k_s0_20261216-091524` |
| joint_semantic | 0 | franka_libero | 51.5% | 44.6–58.3 | 200 | 153 / 169 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 0 | sawyer_metaworld | 15.5% | 11.1–21.2 | 200 | 130 / 140 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 1 | franka_libero | 46.0% | 39.2–52.9 | 200 | 160 / 181 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 1 | sawyer_metaworld | 10.5% | 7.0–15.5 | 200 | 134 / 143 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 2 | franka_libero | 44.0% | 37.3–50.9 | 200 | 153 / 170 | `joint_semantic_s2_20261215-161318` |
| joint_token | 0 | franka_libero | 49.5% | 42.6–56.4 | 200 | 147 / 162 | `joint_token_s0_20261215-185813` |
| joint_wm_aux | 0 | franka_libero | 49.5% | 42.6–56.4 | 200 | 171 / 215 | `joint_wm_aux_s0_20261216-091524` |
| spec_libero | 0 | franka_libero | 30.5% | 24.5–37.2 | 200 | 149 / 168 | `spec_libero_s0_20261212-143726` |
| spec_libero | 1 | franka_libero | 15.0% | 10.7–20.6 | 200 | 161 / 198 | `spec_libero_s1_20261216-131426` |
| spec_metaworld | 0 | sawyer_metaworld | 60.0% | 53.1–66.5 | 200 | 128 / 139 | `spec_metaworld_s0_20261212-143726` |

#### Paired differences

| Comparison | Robot | Difference (points) | 95% CI (paired bootstrap) | Paired episodes | Runs |
|---|---|---|---|---|---|
| joint_semantic − spec_libero | franka_libero | +24.4 | +19.2 to +29.7 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `spec_libero_s0_20261212-143726`, `spec_libero_s1_20261216-131426` |
| joint_semantic − spec_metaworld | sawyer_metaworld | -47.0 | -54.0 to -39.8 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `spec_metaworld_s0_20261212-143726` |
| joint_semantic − joint_padded | franka_libero | +3.2 | -1.8 to +8.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_padded_s0_20261213-103518`, `joint_padded_s1_20261215-190144` |
| joint_semantic − joint_padded | sawyer_metaworld | +7.5 | +2.8 to +12.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_padded_s0_20261213-103518` |
| joint_semantic − joint_none | franka_libero | +1.7 | -4.8 to +8.2 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_none_s0_20261215-161318` |
| joint_semantic − joint_token | franka_libero | -2.3 | -9.2 to +4.3 | 200 | `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318`, `joint_token_s0_20261215-185813` |
| joint_wm_aux − joint_semantic | franka_libero | +2.3 | -4.2 to +8.8 | 200 | `joint_wm_aux_s0_20261216-091524`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_semantic_40k − joint_semantic | franka_libero | +9.8 | +3.3 to +16.3 | 200 | `joint_semantic_40k_s0_20261216-091524`, `joint_semantic_s0_20261213-103518`, `joint_semantic_s1_20261213-141243`, `joint_semantic_s2_20261215-161318` |
| joint_padded seed 1 − seed 0 (noise floor) | franka_libero | -4.0 | -11.0 to +3.0 | 200 | `joint_padded_s1_20261215-190144`, `joint_padded_s0_20261213-103518` |
| joint_semantic seed 1 − seed 0 (noise floor) | franka_libero | -5.5 | -13.0 to +2.5 | 200 | `joint_semantic_s1_20261213-141243`, `joint_semantic_s0_20261213-103518` |
| joint_semantic seed 1 − seed 0 (noise floor) | sawyer_metaworld | -5.0 | -10.5 to +0.0 | 200 | `joint_semantic_s1_20261213-141243`, `joint_semantic_s0_20261213-103518` |
| spec_libero seed 1 − seed 0 (noise floor) | franka_libero | -15.5 | -22.5 to -9.0 | 200 | `spec_libero_s1_20261216-131426`, `spec_libero_s0_20261212-143726` |

#### Released SmolVLA checkpoints on the same tasks

| Model | Robot | Tasks | Success | 95% CI (Wilson) | Episodes | Ours − released (paired bootstrap) |
|---|---|---|---|---|---|---|
| released SmolVLA `HuggingFaceVLA/smolvla_libero` | franka_libero | 0 | 50.0% | 29.9–70.1 | 20 | — |
| joint_none s0 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (+10.0 to +45.0) |
| joint_padded s0 | franka_libero | 0 | 70.0% | 48.1–85.5 | 20 | +20.0 (-5.0 to +45.0) |
| joint_padded s1 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (+0.0 to +50.0) |
| joint_semantic_40k s0 | franka_libero | 0 | 75.0% | 53.1–88.8 | 20 | +25.0 (-5.0 to +50.0) |
| joint_semantic s0 | franka_libero | 0 | 85.0% | 64.0–94.8 | 20 | +35.0 (+15.0 to +55.0) |
| joint_semantic s1 | franka_libero | 0 | 80.0% | 58.4–91.9 | 20 | +30.0 (+5.0 to +55.0) |
| joint_semantic s2 | franka_libero | 0 | 80.0% | 58.4–91.9 | 20 | +30.0 (+5.0 to +55.0) |
| joint_token s0 | franka_libero | 0 | 85.0% | 64.0–94.8 | 20 | +35.0 (+15.0 to +55.0) |
| joint_wm_aux s0 | franka_libero | 0 | 90.0% | 69.9–97.2 | 20 | +40.0 (+15.0 to +65.0) |
| spec_libero s0 | franka_libero | 0 | 90.0% | 69.9–97.2 | 20 | +40.0 (+15.0 to +65.0) |
| spec_libero s1 | franka_libero | 0 | 60.0% | 38.7–78.1 | 20 | +10.0 (-15.0 to +35.0) |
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
| `joint_padded_s0_20261213-103518` | franka_libero | 0.591 | 248 | 0.80 | 0.0023 | 108/200 |
| `joint_padded_s1_20261215-190144` | franka_libero | 0.607 | 248 | 0.85 | 0.0023 | 116/200 |
| `joint_semantic_40k_s0_20261216-091524` | franka_libero | 0.579 | 240 | 0.81 | 0.0023 | 86/200 |
| `joint_semantic_s0_20261213-103518` | franka_libero | 0.601 | 240 | 0.81 | 0.0023 | 97/200 |
| `joint_semantic_s0_20261213-103518` | sawyer_metaworld | 0.426 | 476 | 0.87 | 0.0018 | 169/200 |
| `joint_semantic_s1_20261213-141243` | franka_libero | 0.582 | 240 | 0.84 | 0.0023 | 108/200 |
| `joint_semantic_s1_20261213-141243` | sawyer_metaworld | 0.405 | 476 | 0.95 | 0.0018 | 179/200 |
| `joint_semantic_s2_20261215-161318` | franka_libero | 0.599 | 240 | 0.90 | 0.0023 | 112/200 |
| `joint_token_s0_20261215-185813` | franka_libero | 0.695 | 248 | 0.85 | 0.0023 | 101/200 |
| `joint_wm_aux_s0_20261216-091524` | franka_libero | 0.563 | 248 | 0.83 | 0.0023 | 101/200 |
| `spec_libero_s0_20261212-143726` | franka_libero | 0.591 | 240 | 0.82 | 0.0023 | 139/200 |
| `spec_libero_s1_20261216-131426` | franka_libero | 0.505 | 240 | 0.83 | 0.0023 | 170/200 |
| `spec_metaworld_s0_20261212-143726` | sawyer_metaworld | 0.622 | 468 | 0.77 | 0.0018 | 80/200 |
