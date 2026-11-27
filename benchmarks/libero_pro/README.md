# LIBERO-Pro runtime

Build the pinned Linux x86_64 simulator runtime with `build-runtime.sh <install-dir>`. The builder
verifies the `Zxy-MLlab/LIBERO-PRO` commit, all 320 perturbed BDDL and initial-state SHA-256 digests,
the CPython 3.11.18 conda lock, the checksum-pinned `robosuite==1.4.0` patches in
[`runtime-patches.json`](runtime-patches.json), and the Kit `--self-test`.

See the [LIBERO evaluation protocol](../../packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#11-libero-pro)
for the frozen 16-suite `libero-pro-v1` scope, [`examples/starvla`](../../examples/starvla/README.md)
for the Qwen2.5-VL OFT Policy setup, and [`THROUGHPUT.md`](THROUGHPUT.md) for the `main` baseline versus
candidate throughput comparison and reproduction commands.

## Runtime defaults

[`benchmark-manifest.json`](benchmark-manifest.json) keeps `diagonal` Autotune as the default so the
runtime selects `(K, g)` for the host GPU, CPU quota, and RAM (`--concurrency K --replicas G` overrides;
`--cuda-mps` runs Policy replicas under a private CUDA MPS daemon). Lossless, observation-preserving
simulator and transport options are enabled in `defaults` and can be toggled in
`<install-dir>/benchmark-manifest.json`:

| Manifest key | Default | Behavior |
| --- | --- | --- |
| `policy_encoding` | `"msgpack"` | Negotiates MessagePack framing per Worker with automatic JSON fallback |
| `chunk_camera_rendering` | `true` | Skips unconsumed RGB sensor calls during the first `settle_steps - 1` settle steps and intermediate action-chunk steps, verified against `robosuite 1.4.0` without corruptors, filters, or delays; disabled when `save_videos: true` |
| `compiled_model_cache` | `true` | Keeps two pristine compiled MuJoCo XML models per Worker (`ROBOSCOPE_LIBERO_MODEL_CACHE=0` disables) |
| `egl_context_reuse` | `true` | Parks one idle EGL context per Worker thread/device across task switches (`ROBOSCOPE_LIBERO_EGL_CONTEXT_REUSE=0` disables) |
| `task_order` | `null` | Optional permutation of task IDs `0..9` |

All camera observations remain canonical `256 × 256` (`canonical_observations: true`). Set
`ROBOSCOPE_TIMING_DIR=/abs/path` to collect nested Worker and Policy Server JSONL stage spans via
`roboscope_kit.profiling`, and summarize them with `python benchmarks/libero_pro/analyze_timings.py <dir>`.

## Profiling

On 2026-11-16 to 2026-11-18, `libero_goal_object` was profiled on one dedicated RTX 4090 (49,140 MiB
VRAM, 20-core CPU quota, 72 GiB RAM) with StarVLA `Qwen2.5-VL-OFT-LIBERO-4in1` (`bf16`, SDPA, chunk 8,
`OMP_NUM_THREADS=1`) using Nsight Systems 2026.5.1 (`cuda-sw,nvtx,opengl`) and `ROBOSCOPE_TIMING_DIR`
stage spans (Kit `0.8.0b70`–`0.8.0b72`):

- **Policy socket framing:** Base64 JSON encoding/decoding of two `256 × 256 × 3` RGB arrays per chunk
  copied payloads across socket chunk joins and base64 buffers; receiving frames in place via `recv_into`,
  sending 4-byte headers separately, and negotiating MessagePack removes base64 expansion and extra copies.
- **Unconsumed RGB camera renders:** With an 8-action chunk horizon and 10 settle steps, 7 of every 8
  action steps and the first 9 settle steps discard rendered RGB arrays. `ChunkCameraGate` skips those
  unconsumed `sim.render` calls while preserving `robosuite 1.4.0` `Observable` sampling substeps.
- **Task-switch simulator resets:** Worker task switches spent host and OpenGL time in repeated MuJoCo XML
  compilation (`MjSim.from_xml_string`) and EGL context teardown/creation (`glGenerateMipmap`,
  `glReadPixels`, `eglMakeCurrent`), motivating the checksum-pinned 2-entry pristine compiled-model cache
  and per-thread/device idle EGL context reuse (31,536 replay arrays verified byte-for-byte).
