# LIBERO-Pro throughput

## Hardware and protocol

Measured on 2026-11-28 to 2026-11-29 in a Linux container with one dedicated NVIDIA GeForce RTX 4090
(`49,140 MiB` VRAM, driver `580.105.08`), a 20-core cgroup CPU quota, and a `100.9 GB` host-memory limit
under the frozen `libero-pro-v1` protocol: 16 single-perturbation suites × 10 tasks × 50 initial states
(`8,000` episodes), seed 7, 10 settle steps, perturbed BDDL instructions, canonical `256 × 256` RGB
observations (`canonical_observations: true`), no video recording, Policy `OMP_NUM_THREADS=1`, and
unchanged StarVLA [`examples/starvla/libero_pro/demo.yaml`](../../examples/starvla/libero_pro/demo.yaml)
(`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1@a60fff4`, StarVLA `7e4a473`, `bf16`, `max_batch_size=1`).

Formal evaluation throughput is `8000 / sum(evaluation_s)` across the 16 suite runs (`evaluation_s` is
`result.json` `phase_timings.evaluation_s`, from first episode dispatch to last terminal record in each
suite), reported alongside `sum(total_steps) / sum(evaluation_s)` and end-to-end CLI wall time.

## Baseline and candidate configuration selection (`libero_goal_object`, 500 episodes)

Both `origin/main` (`8d12cf4`, Kit `0.8.0b93`) and this change (`534f746`, Kit `0.8.0b94`) were built into
fresh directories with `build-runtime.sh` and tuned on `libero_goal_object` across `diagonal` Autotune and
a 14-point fixed `(K, g)` probe sweep (`K ∈ {8, 12, 16, 20}`, `g ∈ {2, 3, 4}`, each with and without
`--cuda-mps`), followed by full 500-episode confirmations:

| Arm & mode | `CUDA MPS` | Selected `K/g` | `autotune_s` | Formal `evaluation_s` | Successes / 500 |
| --- | --- | --- | ---: | ---: | ---: |
| `main` (`8d12cf4`), default `diagonal` Autotune | Off | `12 / 3` | 416.05 | 424.42 | 344 (68.8%) |
| `main` (`8d12cf4`), fastest MPS-off fixed `K/g` | Off | `16 / 4` | 0.00 | 412.38 | 338 (67.6%) |
| `main` (`8d12cf4`), `diagonal` Autotune | On | `16 / 4` | 393.32 | 297.79 | 341 (68.2%) |
| `main` (`8d12cf4`), fastest valid fixed `K/g` (baseline) | On | `16 / 4` | 0.00 | **295.68** | 345 (69.0%) |
| This change (`534f746`), `diagonal` Autotune | On | `16 / 4` | 333.44 | **265.03** | 337 (67.4%) |
| This change (`534f746`), matched fixed `K/g` | On | `16 / 4` | 0.00 | **269.53** | 333 (66.6%) |

Both `diagonal` Autotune under `--cuda-mps` and the fixed `(K, g)` sweep select **`K=16, g=4` with
`--cuda-mps`** on both sides.

## Full 16-suite (`8,000`-episode) comparison (`K=16, g=4`, `--cuda-mps`, `--run-cache off`)

Every suite completed all `500` expected `(task_id, episode_index)` pairs (`8,000 / 8,000` per side) with
`0` gaps, `0` duplicates, `0` OOM events, and `0` Worker failures or retries:

| Metric (summed or aggregated over 16 suites) | `main` (`8d12cf4`, `K16/g4` MPS) | This change (`534f746`, `K16/g4` MPS) | Ratio / delta |
| --- | ---: | ---: | ---: |
| Formal `evaluation_s` | 6,956.45 s | **6,307.11 s** | **1.103× faster** (−649.34 s) |
| Formal throughput (`episodes/s`) | 1.1500 | **1.2684** | **+10.30%** |
| Formal step rate (`steps/s`) | 287.70 | **317.33** | **+10.30%** |
| `runtime_prepare_s` | 22.73 s | 27.72 s | +4.99 s |
| `policy_load_s` (4 replicas × 16 suites) | 793.66 s | 871.58 s | +77.92 s |
| Teardown & result write (`s`) | 91.79 s | 95.90 s | +4.11 s |
| End-to-end CLI wall time (`cli_wall_s`) | 7,864.63 s | **7,302.31 s** | **1.077× faster** (−562.32 s) |
| Worker Policy-wait sum (`inference_wait_s`) | 56,595.79 s | 56,306.09 s | −0.51% |
| Worker non-Policy simulator/IPC sum (`s`) | 42,497.30 s | **35,129.89 s** | **−17.34%** |
| RGB camera renders executed / skipped | 4,162,400 / 0 | 511,358 / **3,651,472** | **87.72% skipped** |
| Mean GPU utilization / Peak VRAM | 95.4% / 45,977 MiB | 94.6% / 48,163 MiB | — |
| Mean CPU cores / Peak host RAM | 12.14 / 44.27 GiB | 10.74 / 43.50 GiB | −1.40 cores |
| Total successes (`/ 8,000`) | **3,778 (47.23%)** | **3,778 (47.23%)** | **0 net difference** |

### Per-suite breakdown (`K=16, g=4`, `--cuda-mps`)

| Suite | `main` SR (`/500`) | Candidate SR (`/500`) | `main` `evaluation_s` | Candidate `evaluation_s` | `main` `steps/s` | Candidate `steps/s` | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `libero_goal_object` | 339 (67.8%) | 339 (67.8%) | 297.46 | 268.44 | 277.60 | 307.46 | 1.108× |
| `libero_goal_swap` | 5 (1.0%) | 5 (1.0%) | 512.93 | 453.07 | 291.77 | 330.32 | 1.132× |
| `libero_goal_lan` | 449 (89.8%) | 450 (90.0%) | 237.06 | 209.81 | 260.18 | 293.02 | 1.130× |
| `libero_goal_task` | 47 (9.4%) | 45 (9.0%) | 478.62 | 427.15 | 289.90 | 324.90 | 1.120× |
| `libero_spatial_object` | 477 (95.4%) | 472 (94.4%) | 207.79 | 184.77 | 258.56 | 294.15 | 1.125× |
| `libero_spatial_swap` | 0 (0.0%) | 0 (0.0%) | 409.39 | 361.62 | 268.69 | 304.19 | 1.132× |
| `libero_spatial_lan` | 461 (92.2%) | 469 (93.8%) | 224.69 | 197.44 | 242.43 | 271.87 | 1.138× |
| `libero_spatial_task` | 276 (55.2%) | 274 (54.8%) | 302.10 | 272.80 | 260.02 | 289.46 | 1.107× |
| `libero_10_object` | 230 (46.0%) | 233 (46.6%) | 683.81 | 614.44 | 301.02 | 333.90 | 1.113× |
| `libero_10_swap` | 0 (0.0%) | 0 (0.0%) | 850.90 | 767.10 | 305.56 | 338.94 | 1.109× |
| `libero_10_lan` | 456 (91.2%) | 452 (90.4%) | 464.30 | 449.12 | 293.10 | 305.32 | 1.034× |
| `libero_10_task` | 51 (10.2%) | 52 (10.4%) | 833.81 | 752.34 | 304.68 | 337.33 | 1.108× |
| `libero_object_object` | 452 (90.4%) | 451 (90.2%) | 265.21 | 254.95 | 279.45 | 291.02 | 1.040× |
| `libero_object_swap` | 0 (0.0%) | 0 (0.0%) | 477.53 | 441.16 | 293.17 | 317.35 | 1.082× |
| `libero_object_lan` | 487 (97.4%) | 488 (97.6%) | 253.65 | 229.39 | 270.25 | 298.02 | 1.106× |
| `libero_object_task` | 48 (9.6%) | 48 (9.6%) | 457.19 | 423.51 | 291.66 | 314.84 | 1.080× |

## Three-repeat comparison on four representative suites

Three interleaved runs per arm (`K=16, g=4`, `--cuda-mps`) across one suite per perturbation dimension:

| Suite | `main` `evaluation_s` (`mean ± SD`) | Candidate `evaluation_s` (`mean ± SD`) | Mean speedup | `main` successes (runs; `mean ± SD`) | Candidate successes (runs; `mean ± SD`) | Any-run flips (`/500`) | 3-vs-3 opposite |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `libero_10_object` | 688.04 ± 3.83 s | 627.96 ± 11.98 s | 1.096× | `230, 232, 228` (230.0 ± 2.0) | `233, 231, 234` (232.7 ± 1.5) | 35 (`30` within `main`, `22` within cand) | 0 |
| `libero_goal_task` | 484.16 ± 4.85 s | 431.27 ± 5.20 s | 1.123× | `47, 47, 48` (47.3 ± 0.6) | `45, 47, 46` (46.0 ± 1.0) | 3 (`1` within `main`, `2` within cand) | 1 (`t3/e48`) |
| `libero_spatial_lan` | 228.01 ± 2.94 s | 201.08 ± 3.69 s | 1.134× | `461, 466, 466` (464.3 ± 2.9) | `469, 468, 466` (467.7 ± 1.5) | 27 (`17` within `main`, `17` within cand) | 1 (`t9/e28`) |
| `libero_object_swap` | 480.73 ± 2.94 s | 436.56 ± 4.06 s | 1.101× | `0, 0, 0` (0.0 ± 0.0) | `0, 0, 0` (0.0 ± 0.0) | 0 | 0 |

Across all `2,000` episodes in the four suites, per-task success means match within repeat standard
deviation, and only two episodes (`0.10%`, one in each direction, net `0`) split 3-vs-3 across the two
sides — consistent with dynamic Worker queue ordering and CUDA MPS scheduling jitter on LIBERO's
reused-environment resets. Complete per-task tables and per-episode disagreement records are in
`final_report.json` in the evidence release below.

## Limitations

- Against `main` at `K=16, g=4 --cuda-mps`, the formal Kit-side gain across the 16 suites is **1.103×**, so
  `#21` stays open.
- `chunk_camera_rendering` applies only to `robosuite==1.4.0` standard two-camera environments without
  sensor corruptors, filters, or delays, and disables itself when `save_videos=True`.
- `compiled_model_cache` and `egl_context_reuse` require a runtime built with `build-runtime.sh`.

## Reproduction

Build a clean simulator runtime (`benchmarks/libero_pro/build-runtime.sh /sim/libero-pro`), prepare the
StarVLA snapshot (`examples/starvla/prepare_snapshot.py libero_pro /models/starvla-libero-pro`), and set
`OMP_NUM_THREADS=1`:

```bash
# Default diagonal Autotune (selects K=16, g=4 under --cuda-mps on a 48 GiB RTX 4090)
roboscope eval libero_pro libero_goal_object \
  --checkpoint-source /models/starvla-libero-pro \
  --benchmark-manifest /sim/libero-pro/benchmark-manifest.json \
  --policy-config /configs/starvla-policy.json \
  --cuda-mps --run-cache off \
  --output-dir /runs/libero-pro-autotune/libero_goal_object

# Matched fixed K=16, g=4 reproduction under CUDA MPS
roboscope eval libero_pro libero_goal_object \
  --checkpoint-source /models/starvla-libero-pro \
  --benchmark-manifest /sim/libero-pro/benchmark-manifest.json \
  --policy-config /configs/starvla-policy.json \
  --concurrency 16 --replicas 4 --cuda-mps --run-cache off \
  --output-dir /runs/libero-pro-k16g4/libero_goal_object
```

## Raw evidence

The [evidence release](https://github.com/Tab-ibito/RoboScope-Kit/releases/tag/pr214-libero-pro-evidence-2026-11-29)
holds every `result.json`, `metrics.json`, `autotune/selection.json`, clean-build `--self-test` log, CLI
log, `stage1_selection.json`, `final_report.json` (including per-task tables and per-episode disagreements),
and `SHA256SUMS`.
