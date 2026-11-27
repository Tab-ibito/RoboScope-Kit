# LIBERO-Pro throughput

## Hardware and protocol

Target configuration on one dedicated NVIDIA RTX 4090 (49,140 MiB VRAM, 20-core cgroup CPU quota, 72 GiB
RAM) under the frozen `libero-pro-v1` protocol: 16 single-perturbation suites × 10 tasks × 50 initial
states (`8,000` episodes), seed 7, 10 settle steps, perturbed BDDL instructions, canonical `256 × 256` RGB
observations (`canonical_observations: true`), no video recording, Policy `OMP_NUM_THREADS=1`, and
unchanged StarVLA [`examples/starvla/libero_pro/demo.yaml`](../../examples/starvla/libero_pro/demo.yaml)
(`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1@a60fff4`, StarVLA `7e4a473`, `bf16`, `max_batch_size=1`).

Formal evaluation throughput is `8000 / sum(evaluation_s)` across all 16 suites (`evaluation_s` is
`result.json` `phase_timings.evaluation_s`, from first episode dispatch to last terminal record in each
suite), reported alongside `sum(steps) / sum(evaluation_s)` and end-to-end CLI wall time.

## Baseline vs candidate setup

- **Baseline (`main` best valid configuration):** Current `main` evaluated across `diagonal` Autotune and a
  fixed `(K, g)` sweep, each measured with and without `--cuda-mps`, selecting the fastest valid setting on
  `main` (JSON framing, full RGB rendering on every settle and action step, no simulator model or EGL
  context caches).
- **Candidate (this change):** Kit-side changes only — in-place `recv_into` socket framing and split header
  sends, cached `BenchmarkSpec` feature tables, lock-free `PolicyServer` `"health"` probes, negotiated
  MessagePack framing (`policy_encoding: "msgpack"`), `ChunkCameraGate` (`chunk_camera_rendering: true`,
  skipping unconsumed RGB renders across the first `settle_steps - 1` settle steps and intermediate
  action-chunk steps), the 2-entry pristine MuJoCo XML `compiled_model_cache`, and per-thread/device
  `egl_context_reuse`, with identical canonical `256 × 256` observations and unchanged StarVLA Policy code.

[`benchmark-manifest.json`](benchmark-manifest.json) keeps `diagonal` Autotune as the default so runs on
smaller or shared GPUs select `(K, g)` automatically; fixed `(K, g)` and `--cuda-mps` are passed explicitly
on the CLI when reproducing matched configurations.

## Reproduction

Build a clean simulator runtime (`benchmarks/libero_pro/build-runtime.sh /sim/libero-pro`), prepare the
StarVLA snapshot (`examples/starvla/prepare_snapshot.py libero_pro /models/starvla-libero-pro`), and set
`OMP_NUM_THREADS=1`:

```bash
# Default diagonal Autotune (with --cuda-mps on a dedicated GPU)
python -m roboscope_kit.runtime.benchmark \
  --benchmark libero_pro --suite libero_goal_object \
  --checkpoint-source /models/starvla-libero-pro \
  --benchmark-manifest /sim/libero-pro/benchmark-manifest.json \
  --policy-config /configs/starvla-policy.json \
  --cuda-mps --run-cache off \
  --output-dir /runs/libero-pro-autotune/libero_goal_object

# Explicit fixed K/g reproduction (for example K=16, g=4 under CUDA MPS on a 48 GiB RTX 4090)
python -m roboscope_kit.runtime.benchmark \
  --benchmark libero_pro --suite libero_goal_object \
  --checkpoint-source /models/starvla-libero-pro \
  --benchmark-manifest /sim/libero-pro/benchmark-manifest.json \
  --policy-config /configs/starvla-policy.json \
  --concurrency 16 --replicas 4 --cuda-mps --run-cache off \
  --output-dir /runs/libero-pro-fixed/libero_goal_object
```

On 24 GiB GPUs or shared hosts where an external MPS daemon is active, omit `--cuda-mps` or let default
Autotune choose `(K, g)`.
