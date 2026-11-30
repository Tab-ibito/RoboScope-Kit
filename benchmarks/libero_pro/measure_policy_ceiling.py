# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Measure the zero-simulator PolicyServer act/s ceiling with recorded LIBERO-Pro observations."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit import EpisodeContext, Observation, PolicyClient
from roboscope_kit.benchmark_specs import BenchmarkName, get_benchmark_spec
from roboscope_kit.policy_config import load_policy_runtime_config
from roboscope_kit.runtime.benchmark.cuda_mps import CudaMpsSession
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmark.policy_process import PolicyProcessAdapter
from roboscope_kit.runtime.benchmark.processes import InferencePool
from roboscope_kit.runtime.benchmark.resources import GpuSampler, gpu_window

CHUNK_SIZE = 8
RAW_KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
)

_RECORD_SNIPPET = """
import json, sys
from pathlib import Path
import numpy as np

from libero.libero import benchmark
from roboscope_kit import EpisodeContext
from roboscope_kit.runtime.benchmarks.libero.worker import (
    LIBERO_DUMMY_ACTION,
    MAX_STEPS,
    PolicyActionQueue,
    create_task_runtime,
)

suite_name = sys.argv[1]
socket_path = Path(sys.argv[2])
out_npz = Path(sys.argv[3])
max_chunks_per_task = int(sys.argv[4])

bench_dict = benchmark.get_benchmark_dict()
task_suite = bench_dict[suite_name]()
base_key = next(key for key in MAX_STEPS if suite_name.startswith(key))
max_steps = min(MAX_STEPS[base_key], max_chunks_per_task * 8)

policy = PolicyActionQueue(socket_path)
episodes = []
arrays = {}
keys = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
)

for task_id in range(task_suite.n_tasks):
    rt = create_task_runtime(task_suite, task_id, seed=7, instruction_source="bddl")
    try:
        ep_id = f"record-task-{task_id:04d}-episode-0000"
        ctx = EpisodeContext(
            episode_id=ep_id,
            task_id=str(task_id),
            metadata={"episode_index": 0, "instruction": rt.task_description},
        )
        policy.reset(ctx)
        try:
            rt.env.reset()
            obs = rt.env.set_init_state(rt.initial_states[0])
            for _ in range(10):
                obs, _, done, _ = rt.env.step(LIBERO_DUMMY_ACTION)
                if done or rt.env.env.done:
                    break
            steps_recorded = []
            for step in range(max_steps):
                if policy.actions.size == 0:
                    idx = len(steps_recorded)
                    prefix = f"t{task_id}_c{idx}_"
                    for key in keys:
                        arrays[prefix + key] = np.ascontiguousarray(obs[key])
                    steps_recorded.append(step)
                action = policy.step(obs, rt.task_description, step)
                obs, _, done, _ = rt.env.step(action)
                if done or rt.env.env.done:
                    break
            episodes.append(
                {"task_id": task_id, "instruction": rt.task_description, "steps": steps_recorded}
            )
        finally:
            policy.end_episode()
    finally:
        rt.env.close()

out_npz.parent.mkdir(parents=True, exist_ok=True)
arrays["episodes_json"] = np.frombuffer(json.dumps(episodes).encode("utf-8"), dtype=np.uint8)
np.savez(out_npz, **arrays)
summary = {
    "recorded_tasks": len(episodes),
    "recorded_chunks": sum(len(ep["steps"]) for ep in episodes),
}
print(json.dumps(summary), flush=True)
"""


def _load_recordings(npz_path: Path) -> list[dict[str, Any]]:
    with np.load(npz_path, allow_pickle=False) as archive:
        episodes_meta = json.loads(bytes(archive["episodes_json"]).decode("utf-8"))
        episodes: list[dict[str, Any]] = []
        for ep in episodes_meta:
            task_id = int(ep["task_id"])
            chunks: list[tuple[int, dict[str, np.ndarray]]] = []
            for idx, step in enumerate(ep["steps"]):
                prefix = f"t{task_id}_c{idx}_"
                raw = {key: np.array(archive[prefix + key], copy=True) for key in RAW_KEYS}
                chunks.append((int(step), raw))
            if chunks:
                episodes.append(
                    {
                        "task_id": task_id,
                        "instruction": str(ep["instruction"]),
                        "chunks": chunks,
                    }
                )
    if not episodes:
        raise RuntimeError(f"no recorded chunks found in {npz_path}")
    return episodes


def _build_libero_observation(
    episode_id: str,
    step: int,
    observation: dict[str, np.ndarray],
    task_description: str,
) -> Observation:
    """Match ``roboscope_kit.runtime.benchmarks.libero.worker.build_observation`` without simulator deps."""
    primary = np.ascontiguousarray(observation["agentview_image"][::-1, ::-1], dtype=np.uint8)
    wrist = np.ascontiguousarray(
        observation["robot0_eye_in_hand_image"][::-1, ::-1],
        dtype=np.uint8,
    )
    state = np.empty(16, dtype=np.float32)
    state[0:3] = np.ravel(observation["robot0_eef_pos"])
    state[3:7] = np.ravel(observation["robot0_eef_quat"])
    state[7:9] = np.ravel(observation["robot0_gripper_qpos"])
    state[9:16] = np.ravel(observation["robot0_joint_pos"])
    return Observation(
        episode_id=episode_id,
        step=step,
        timestamp_s=time.time(),
        features={
            "images.primary": primary,
            "images.wrist": wrist,
            "state.proprioception": state,
            "language.instruction": task_description,
        },
    )


def _record_observations(
    *,
    manifest_path: Path,
    suite: str,
    socket_path: Path,
    recordings_path: Path,
    max_chunks_per_task: int,
    gpu_device: str,
) -> dict[str, Any]:
    manifest = load_benchmark_manifest(manifest_path)
    sim_python = manifest.runtime_path("python")
    bench_root = manifest.runtime_path("benchmark_root")
    config_path = manifest.runtime_path("config_path")
    assert sim_python is not None and bench_root is not None and config_path is not None
    kit_root = str(kit_import_root())
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "CUDA_VISIBLE_DEVICES": gpu_device,
            "MUJOCO_EGL_DEVICE_ID": gpu_device,
            "LIBERO_HOME": str(bench_root),
            "LIBERO_CONFIG_PATH": str(config_path.parent),
            "PYTHONPATH": f"{bench_root}:{kit_root}",
            "ROBOSCOPE_POLICY_ENCODING": "json",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    out = subprocess.check_output(
        [
            str(sim_python),
            "-c",
            _RECORD_SNIPPET,
            suite,
            str(socket_path),
            str(recordings_path),
            str(max_chunks_per_task),
        ],
        env=env,
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def _replay_client_worker(
    client_id: int,
    socket_path: str,
    recordings_path: str,
    encoding: str,
    warmup_acts: int,
    acts_per_client: int,
    barrier: Any,
    result_queue: Any,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    episodes = _load_recordings(Path(recordings_path))
    ep_count = len(episodes)
    ep_cursor = client_id % ep_count
    chunk_cursor = 0
    active_episode_id = ""

    def next_act(tag: str, seq: int) -> float:
        nonlocal ep_cursor, chunk_cursor, active_episode_id
        ep = episodes[ep_cursor]
        if chunk_cursor == 0:
            active_episode_id = f"c{client_id:02d}-{tag}-ep{seq:05d}-t{ep['task_id']:02d}"
            with PolicyClient(socket_path, encoding=encoding) as client:  # type: ignore[arg-type]
                client.reset(
                    EpisodeContext(
                        episode_id=active_episode_id,
                        task_id=str(ep["task_id"]),
                        metadata={"episode_index": 0, "instruction": ep["instruction"]},
                    )
                )
        step, raw = ep["chunks"][chunk_cursor]
        request = _build_libero_observation(active_episode_id, step, raw, ep["instruction"])
        started = time.perf_counter()
        with PolicyClient(socket_path, encoding=encoding) as client:  # type: ignore[arg-type]
            _ = client.act(request).actions
        elapsed = time.perf_counter() - started
        chunk_cursor += 1
        if chunk_cursor >= len(ep["chunks"]):
            with PolicyClient(socket_path, encoding=encoding) as client:  # type: ignore[arg-type]
                client.end_episode(active_episode_id)
            active_episode_id = ""
            chunk_cursor = 0
            ep_cursor = (ep_cursor + 1) % ep_count
        return elapsed

    try:
        for idx in range(warmup_acts):
            next_act("warm", idx)
        if active_episode_id:
            with PolicyClient(socket_path, encoding=encoding) as client:  # type: ignore[arg-type]
                client.end_episode(active_episode_id)
            active_episode_id = ""
            chunk_cursor = 0

        barrier.wait()
        win_start = time.perf_counter()
        latencies = [next_act("meas", idx) for idx in range(acts_per_client)]
        win_end = time.perf_counter()
        if active_episode_id:
            with PolicyClient(socket_path, encoding=encoding) as client:  # type: ignore[arg-type]
                client.end_episode(active_episode_id)
        result_queue.put(
            {
                "ok": True,
                "client_id": client_id,
                "win_start": win_start,
                "win_end": win_end,
                "acts": len(latencies),
                "latencies_s": latencies,
            }
        )
    except BaseException as exc:
        result_queue.put({"ok": False, "client_id": client_id, "error": repr(exc)})
        raise


def _run_window(
    *,
    sockets: list[Path],
    recordings_path: Path,
    clients: int,
    encoding: str,
    warmup_acts: int,
    acts_per_client: int,
    gpu_device: str,
) -> dict[str, Any]:
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(clients + 1)
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_replay_client_worker,
            args=(
                cid,
                str(sockets[cid % len(sockets)]),
                str(recordings_path),
                encoding,
                warmup_acts,
                acts_per_client,
                barrier,
                result_queue,
            ),
        )
        for cid in range(clients)
    ]
    for proc in procs:
        proc.start()

    barrier.wait()
    sampler = GpuSampler(interval_s=0.5, gpu_devices=(gpu_device,))
    sampler.start()
    perf_t0 = time.perf_counter()
    try:
        items = [result_queue.get(timeout=900) for _ in range(clients)]
    finally:
        samples = sampler.stop()
    perf_t1 = time.perf_counter()
    for proc in procs:
        proc.join(timeout=30)
        if proc.exitcode != 0:
            raise RuntimeError(f"replay client {proc.pid} exited with code {proc.exitcode}")

    failures = [item for item in items if not item.get("ok")]
    if failures:
        raise RuntimeError(f"replay clients failed: {failures}")

    span_s = max(item["win_end"] for item in items) - min(item["win_start"] for item in items)
    total_acts = sum(int(item["acts"]) for item in items)
    all_lat_ms = [lat * 1000.0 for item in items for lat in item["latencies_s"]]
    gpu_stats = gpu_window(samples, len(sockets))
    return {
        "clients": clients,
        "replicas": len(sockets),
        "encoding": encoding,
        "total_acts": total_acts,
        "window_s": span_s,
        "host_wall_s": perf_t1 - perf_t0,
        "sustained_acts_per_s": total_acts / span_s,
        "equivalent_steps_per_s": (total_acts * CHUNK_SIZE) / span_s,
        "latency_mean_ms": statistics.mean(all_lat_ms),
        "latency_median_ms": statistics.median(all_lat_ms),
        "latency_p95_ms": float(np.percentile(all_lat_ms, 95)),
        "gpu": gpu_stats,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-manifest",
        type=Path,
        required=True,
        help="installed LIBERO-Pro benchmark-manifest.json",
    )
    parser.add_argument(
        "--policy-config",
        type=Path,
        required=True,
        help="Policy process JSON config",
    )
    parser.add_argument(
        "--checkpoint-source",
        type=Path,
        required=True,
        help="StarVLA checkpoint snapshot directory",
    )
    parser.add_argument(
        "--suite",
        default="libero_goal_object",
        help="suite used to record real observations",
    )
    parser.add_argument(
        "--recordings",
        type=Path,
        required=True,
        help="path to recorded observations .npz archive",
    )
    parser.add_argument("--output", type=Path, required=True, help="output JSON report path")
    parser.add_argument("--gpu", default="0", help="GPU device identifier")
    parser.add_argument("--replicas", type=int, default=4, help="PolicyServer replica count")
    parser.add_argument(
        "--client-counts",
        default="4,16",
        help="comma-separated client concurrencies to measure against the replica pool",
    )
    parser.add_argument(
        "--encodings",
        default="json,msgpack",
        help="comma-separated PolicyClient frame encodings to measure",
    )
    parser.add_argument(
        "--warmup-acts",
        type=int,
        default=16,
        help="warmup act RPCs per client before the barrier",
    )
    parser.add_argument(
        "--acts-per-client",
        type=int,
        default=200,
        help="measured act RPCs per client per repeat",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="measured windows per (clients, encoding) setting",
    )
    parser.add_argument(
        "--max-record-chunks",
        type=int,
        default=32,
        help="maximum chunks recorded per task",
    )
    parser.add_argument(
        "--cuda-mps",
        action="store_true",
        help="serve replicas under a private CUDA MPS daemon",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client_counts = [int(part.strip()) for part in args.client_counts.split(",") if part.strip()]
    encodings = [part.strip() for part in args.encodings.split(",") if part.strip()]
    policy_cfg = load_policy_runtime_config(args.policy_config.resolve())
    kit_root = str(kit_import_root())
    inherited_py = os.environ.get("PYTHONPATH", "").strip()
    policy_env = {
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": f"{kit_root}:{inherited_py}" if inherited_py else kit_root,
    }
    spec = get_benchmark_spec(BenchmarkName.LIBERO_PRO, args.suite)

    with tempfile.TemporaryDirectory(prefix="libero-ceiling-") as work_str:
        work_dir = Path(work_str)
        adapter = PolicyProcessAdapter(
            command=policy_cfg.command,
            checkpoint_path=args.checkpoint_source.resolve(),
            benchmark=BenchmarkName.LIBERO_PRO,
            suite=args.suite,
            benchmark_spec=spec,
            cwd=policy_cfg.cwd,
            env=policy_env,
            load_timeout_s=900.0,
        )
        mps = (
            CudaMpsSession(gpu_devices=(args.gpu,), log_dir=work_dir / "cuda-mps")
            if args.cuda_mps
            else None
        )
        if mps is not None:
            mps.start()
        try:
            with InferencePool(
                adapter=adapter,
                gpu_devices=(args.gpu,),
                base_port=16890,
                output_dir=work_dir / "replicas",
                ready_timeout_s=900.0,
                cuda_mps=mps,
            ) as pool:
                pool.scale(args.replicas)
                sockets = [pool.contexts[idx].socket_path for idx in range(args.replicas)]
                record_meta: dict[str, Any] | None = None
                if not args.recordings.is_file():
                    record_meta = _record_observations(
                        manifest_path=args.benchmark_manifest.resolve(),
                        suite=args.suite,
                        socket_path=sockets[0],
                        recordings_path=args.recordings.resolve(),
                        max_chunks_per_task=args.max_record_chunks,
                        gpu_device=args.gpu,
                    )
                episodes = _load_recordings(args.recordings)
                runs: list[dict[str, Any]] = []
                for repeat in range(1, args.repeats + 1):
                    for clients in client_counts:
                        for encoding in encodings:
                            row = {
                                "repeat": repeat,
                                **_run_window(
                                    sockets=sockets,
                                    recordings_path=args.recordings,
                                    clients=clients,
                                    encoding=encoding,
                                    warmup_acts=args.warmup_acts,
                                    acts_per_client=args.acts_per_client,
                                    gpu_device=args.gpu,
                                ),
                            }
                            runs.append(row)
                            print(json.dumps(row), flush=True)
        finally:
            if mps is not None:
                mps.stop()

    summaries: list[dict[str, Any]] = []
    for clients in client_counts:
        for encoding in encodings:
            matching = [
                row for row in runs if row["clients"] == clients and row["encoding"] == encoding
            ]
            rates = [row["sustained_acts_per_s"] for row in matching]
            step_rates = [row["equivalent_steps_per_s"] for row in matching]
            lats = [row["latency_mean_ms"] for row in matching]
            p95s = [row["latency_p95_ms"] for row in matching]
            summaries.append(
                {
                    "clients": clients,
                    "replicas": args.replicas,
                    "cuda_mps": args.cuda_mps,
                    "encoding": encoding,
                    "repeats": len(matching),
                    "acts_per_s_mean": statistics.mean(rates),
                    "acts_per_s_stdev": statistics.stdev(rates) if len(rates) > 1 else 0.0,
                    "steps_per_s_mean": statistics.mean(step_rates),
                    "steps_per_s_stdev": (
                        statistics.stdev(step_rates) if len(step_rates) > 1 else 0.0
                    ),
                    "latency_mean_ms": statistics.mean(lats),
                    "latency_p95_ms": statistics.mean(p95s),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "kind": "zero_simulator_policy_ceiling",
        "timestamp": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "kit_version": version("roboscope-kit"),
        "suite": args.suite,
        "cuda_mps": args.cuda_mps,
        "replicas": args.replicas,
        "recorded_tasks": len(episodes),
        "recorded_chunks": sum(len(ep["chunks"]) for ep in episodes),
        "record_metadata": record_meta,
        "summaries": summaries,
        "runs": runs,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
