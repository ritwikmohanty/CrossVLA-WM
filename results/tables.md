#### Held-out demonstrations

| Experiment | Seed | Robot | Held-out flow loss | Held-out action MSE | Run |
|---|---|---|---|---|---|
| joint_padded | 0 | franka_libero | 0.1713 | 0.1195 | `joint_padded_s0_20261213-103518` |
| joint_padded | 0 | sawyer_metaworld_padded | 0.4210 | 0.1693 | `joint_padded_s0_20261213-103518` |
| joint_semantic | 0 | franka_libero | 0.1716 | 0.1148 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 0 | sawyer_metaworld | 0.3524 | 0.1648 | `joint_semantic_s0_20261213-103518` |
| joint_semantic | 1 | franka_libero | 0.1628 | 0.1172 | `joint_semantic_s1_20261213-141243` |
| joint_semantic | 1 | sawyer_metaworld | 0.4377 | 0.1756 | `joint_semantic_s1_20261213-141243` |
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
