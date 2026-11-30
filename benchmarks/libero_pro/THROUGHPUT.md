# LIBERO-Pro throughput

## Hardware and protocol

Measured in a Linux container with one dedicated NVIDIA GeForce RTX 4090 (`49,140 MiB` VRAM, driver
`580.105.08`), a 20-core cgroup CPU quota, and a `100.9 GB` host-memory limit under the frozen
`libero-pro-v1` protocol: 16 single-perturbation suites × 10 tasks × 50 initial states (`8,000` episodes),
seed 7, 10 settle steps, perturbed BDDL instructions, canonical `256 × 256` RGB observations
(`canonical_observations: true`), no video recording, Policy `OMP_NUM_THREADS=1`, and unchanged StarVLA
[`examples/starvla/libero_pro/demo.yaml`](../../examples/starvla/libero_pro/demo.yaml)
(`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1@a60fff4`, StarVLA `7e4a473`, `bf16`, `max_batch_size=1`).

Formal evaluation throughput is `episodes / sum(evaluation_s)` (`evaluation_s` is `result.json`
`phase_timings.evaluation_s`, from first episode dispatch to last terminal record), reported alongside
`sum(total_steps) / sum(evaluation_s)` and end-to-end CLI wall time.

## Per-optimization ablation (`libero_goal_object`, 500 episodes × 3 runs/arm, 2026-11-30)

Three interleaved 500-episode passes per arm (`K=16, g=4`, `--cuda-mps`, `--run-cache off`) starting from
`origin/main` (`7734935`, Kit `0.9.0b1`):

| Cumulative arm | `evaluation_s` (`r1, r2, r3`) | `evaluation_s` (`mean ± SD`) | `steps/s` (`mean ± SD`) | Step delta | Successes (`mean ± SD`) | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 0. `main` (`7734935`, JSON, unpatched) | `299.17, 296.11, 299.63` | 298.30 ± 1.91 s | 276.50 ± 1.37 | — | 341.0 ± 3.6 | Baseline |
| 1. `+ MessagePack + compiled_model_cache` | `296.24, 294.72, 296.54` | 295.84 ± 0.97 s | 278.38 ± 1.14 | −2.47 s (+1.88 steps/s) | 341.0 ± 3.5 | **Kept** (faster in all 3 rounds; `94.2%` model-cache hits; `+6.9%` `act/s` at `K=4` below) |
| **2. `+ chunk_camera_rendering` (merged)** | **`268.95, 268.91, 267.88`** | **268.58 ± 0.61 s** | **306.44 ± 1.27** | **−27.26 s (+28.06 steps/s)** | **342.7 ± 0.6** | **Kept (`1.111×` vs `main`, `87.9%` RGB renders skipped)** |
| 3. `+ egl_context_reuse` | `267.13, 268.15, 265.95` | 267.07 ± 1.10 s | 309.23 ± 0.53 | −1.51 s | 340.3 ± 1.2 | **Dropped** (`[265.95, 268.15]` overlaps `[267.88, 268.95]`; `task_runtime_create_s` saves `2.64 s` across 16 Workers = `0.17 s` wall) |
| 4. `+ SDK socket/validation/health` (`c3a0262`) | `267.31, 262.91, 265.97` | 265.40 ± 2.26 s | 309.06 ± 1.62 | −1.68 s (−0.17 steps/s) | 343.7 ± 2.5 | **Dropped** (`r1` +0.18 s, `r3` +0.02 s, `steps/s` −0.17; within spread) |

A clean `build-runtime.sh` + `roboscope check` + 500-episode `libero_goal_object` confirmation run on the
trimmed code (arm 2: `MessagePack` + `compiled_model_cache` + `chunk_camera_rendering` only) is included in
the 2026-11-30 evidence release below.

## Zero-simulator Policy ceiling (`measure_policy_ceiling.py`, 2026-11-30)

Four `StarVLAPolicy` replicas under `--cuda-mps` (`OMP_NUM_THREADS=1`, real
`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1` checkpoint) driven by `4` and `16` concurrent `PolicyClient` worker
processes replaying `190` recorded canonical `256 × 256` LIBERO-Pro chunk observations across all 10 tasks
of `libero_goal_object` with **no simulator** (`3` synchronized windows × `200` `act` RPCs/client = `3,200`
`act` RPCs/window at `16` clients):

| SDK & framing | Clients / replicas (`--cuda-mps`) | Sustained `act/s` (`mean ± SD`) | Equivalent `steps/s` (`8 × act/s`) | Mean `act` latency | `p95` `act` latency | Mean GPU util |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `main` (`7734935`), `json` | `4 / 4` (1 client/replica) | 43.37 ± 0.28 | 346.97 ± 2.28 | 89.5 ms | 95.2 ms | 96.0% |
| `main` (`7734935`), `msgpack` | `4 / 4` (1 client/replica) | **46.36 ± 0.24** | **370.91 ± 1.93** | **83.8 ms** | **90.1 ms** | 98.8% |
| `main` (`7734935`), `json` | `16 / 4` (4 clients/replica) | 45.48 ± 0.14 | 363.81 ± 1.12 | 329.0 ms | 370.2 ms | 97.9% |
| **`main` (`7734935`), `msgpack`** | **`16 / 4` (4 clients/replica)** | **45.71 ± 0.14** | **365.69 ± 1.10** | **327.1 ms** | **367.5 ms** | **98.6%** |
| Dropped `c3a0262`, `msgpack` | `16 / 4` (4 clients/replica) | 45.80 ± 0.14 | 366.39 ± 1.12 | 325.8 ms | 365.2 ms | 98.5% |

Removing simulator step time between requests fills each replica's lock queue (`4` clients/replica), raising
mean per-request wait from `83.8 ms` (`4` clients) and `221.4 ms` (16-suite `main` with simulator spacing) to
`327.1 ms` while capping sustained 4-replica throughput at **`45.71 ± 0.14 act/s`**. Across the 16 suites
(`255,679` `act` calls), `main` (`6,956.45 s`) runs at **`36.75 act/s`** and the candidate (`6,307.11 s`)
reaches **`40.54 act/s` (`88.7%` of the zero-simulator `act/s` ceiling)**, bounding any lossless
`batch_size=1` Kit-side optimization at **`45.71 / 36.75 = 1.244×`** (`5,593.5 s` minimum Policy time).

## Configuration selection and full 16-suite (`8,000`-episode) comparison (2026-11-28 to 2026-11-29)

Paired same-session comparison between `origin/main` (`8d12cf4`, Kit `0.8.0b93`) and `534f746` (`0.8.0b94`,
which additionally had the two dropped within-spread items `egl_context_reuse` and `c3a0262` enabled):

### Configuration selection (`libero_goal_object`, 500 episodes)

| Arm & mode | `CUDA MPS` | Selected `K/g` | `autotune_s` | Formal `evaluation_s` | Successes / 500 |
| --- | --- | --- | ---: | ---: | ---: |
| `main` (`8d12cf4`), default `diagonal` Autotune | Off | `12 / 3` | 416.05 | 424.42 | 344 (68.8%) |
| `main` (`8d12cf4`), fastest MPS-off fixed `K/g` | Off | `16 / 4` | 0.00 | 412.38 | 338 (67.6%) |
| `main` (`8d12cf4`), `diagonal` Autotune | On | `16 / 4` | 393.32 | 297.79 | 341 (68.2%) |
| `main` (`8d12cf4`), fastest valid fixed `K/g` (baseline) | On | `16 / 4` | 0.00 | **295.68** | 345 (69.0%) |
| Candidate (`534f746`), `diagonal` Autotune | On | `16 / 4` | 333.44 | **265.03** | 337 (67.4%) |
| Candidate (`534f746`), matched fixed `K/g` | On | `16 / 4` | 0.00 | **269.53** | 333 (66.6%) |

### Full 16-suite (`8,000`-episode) comparison (`K=16, g=4`, `--cuda-mps`, `--run-cache off`)

Every suite completed all `500` expected `(task_id, episode_index)` pairs (`8,000 / 8,000` per side) with
`0` gaps, `0` duplicates, `0` OOM events, and `0` Worker failures or retries:

| Metric (summed or aggregated over 16 suites) | `main` (`8d12cf4`, `K16/g4` MPS) | Candidate (`534f746`, `K16/g4` MPS) | Ratio / delta |
| --- | ---: | ---: | ---: |
| Formal `evaluation_s` | 6,956.45 s | **6,307.11 s** | **1.103× faster** (−649.34 s) |
| Formal throughput (`episodes/s`) | 1.1500 | **1.2684** | **+10.30%** |
| Formal step rate (`steps/s`) | 287.70 | **317.33** | **+10.30%** |
| Policy `act` rate (`act/s`) | 36.75 | **40.54** | **88.7% of 45.71 ceiling** |
| `runtime_prepare_s` / `policy_load_s` / teardown (`s`) | 22.73 / 793.66 / 91.79 | 27.72 / 871.58 / 95.90 | — |
| End-to-end CLI wall time (`cli_wall_s`) | 7,864.63 s | **7,302.31 s** | **1.077× faster** (−562.32 s) |
| Worker Policy-wait sum (`inference_wait_s`) | 56,595.79 s | 56,306.09 s | −0.51% |
| Worker non-Policy episode sum (`s`) | 42,497.30 s | **35,129.89 s** | **−17.34%** |
| RGB camera renders executed / skipped | 4,162,400 / 0 | 511,358 / **3,651,472** | **87.72% skipped** |
| Mean GPU utilization / Peak VRAM | 95.4% / 45,977 MiB | 94.6% / 48,163 MiB | — |
| Mean CPU cores / Peak host RAM | 12.14 / 44.27 GiB | 10.74 / 43.50 GiB | −1.40 cores |
| Total successes (`/ 8,000`) | **3,778 (47.23%)** | **3,778 (47.23%)** | **0 net difference** |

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

### Three-repeat comparison on four representative suites (`K=16, g=4`, `--cuda-mps`)

| Suite | `main` `evaluation_s` (`mean ± SD`) | Candidate `evaluation_s` (`mean ± SD`) | Mean speedup | `main` successes (runs; `mean ± SD`) | Candidate successes (runs; `mean ± SD`) | Any-run flips (`/500`) | 3-vs-3 opposite |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `libero_10_object` | 688.04 ± 3.83 s | 627.96 ± 11.98 s | 1.096× | `230, 232, 228` (230.0 ± 2.0) | `233, 231, 234` (232.7 ± 1.5) | 35 (`30` within `main`, `22` within cand) | 0 |
| `libero_goal_task` | 484.16 ± 4.85 s | 431.27 ± 5.20 s | 1.123× | `47, 47, 48` (47.3 ± 0.6) | `45, 47, 46` (46.0 ± 1.0) | 3 (`1` within `main`, `2` within cand) | 1 (`t3/e48`) |
| `libero_spatial_lan` | 228.01 ± 2.94 s | 201.08 ± 3.69 s | 1.134× | `461, 466, 466` (464.3 ± 2.9) | `469, 468, 466` (467.7 ± 1.5) | 27 (`17` within `main`, `17` within cand) | 1 (`t9/e28`) |
| `libero_object_swap` | 480.73 ± 2.94 s | 436.56 ± 4.06 s | 1.101× | `0, 0, 0` (0.0 ± 0.0) | `0, 0, 0` (0.0 ± 0.0) | 0 | 0 |

## Limitations

- Kit-side lossless optimizations measure **1.103×** across all 16 suites (**1.111×** on `libero_goal_object`
  for the merged subset), bounded by the measured **`45.71 act/s` (`1.244×`)** zero-simulator 4-replica
  `StarVLAPolicy` ceiling under `batch_size=1` inference; `#21` stays open.
- `chunk_camera_rendering` applies only to `robosuite==1.4.0` standard two-camera environments without
  sensor corruptors, filters, or delays, and disables itself when `save_videos=True`.
- `compiled_model_cache` requires a runtime built with `build-runtime.sh`.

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

# Zero-simulator 4-replica CUDA MPS PolicyClient replay ceiling
python benchmarks/libero_pro/measure_policy_ceiling.py \
  --benchmark-manifest /sim/libero-pro/benchmark-manifest.json \
  --policy-config /configs/starvla-policy.json \
  --checkpoint-source /models/starvla-libero-pro \
  --recordings /tmp/recorded_libero_goal_object.npz \
  --output /runs/libero-pro-ceiling.json \
  --replicas 4 --client-counts 4,16 --encodings json,msgpack --cuda-mps
```

## Raw evidence

- [2026-11-30 ablation, zero-simulator ceiling, and clean-build confirmation release](https://github.com/Tab-ibito/RoboScope-Kit/releases/tag/pr214-libero-pro-evidence-2026-11-30)
  (`pr214-round2-evidence.tar.gz`, `round2_report.json`, `clean-build-final.log`, `confirm-final-result.json`, `SHA256SUMS`)
- [2026-11-29 full 16-suite and 4-suite 3-repeat release](https://github.com/Tab-ibito/RoboScope-Kit/releases/tag/pr214-libero-pro-evidence-2026-11-29)
  (`pr214-evidence.tar.gz`, `final_report.json`, `stage1_selection.json`, `SHA256SUMS`)
