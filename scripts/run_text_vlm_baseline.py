#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import importlib.util
from pathlib import Path

from minikv.benchmark.aggregate import summarize_trace, write_report
from minikv.benchmark.client import run_workload


DEFAULT_MODEL = "/share/home/wangzixu/liudinghao/gushuo/models/Qwen2.5-VL-7B-Instruct"
DEFAULT_VLLM_REPO = "/share/home/wangzixu/liudinghao/gushuo/proj/vllm"


def now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def wait_for_server(base_url: str, timeout: float) -> None:
    deadline = time.time() + timeout
    url = base_url.rstrip("/") + "/v1/models"
    last_error = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_error = exc
        time.sleep(2)
    raise RuntimeError(f"server did not become ready: {last_error}")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def write_matrix_report(path: Path, run_summaries: list[dict]) -> None:
    lines = [
        "# Text-only vs VLM Baseline",
        "",
        "| run | concurrency | requests | success | throughput rps | text TTFT p95 | vlm TTFT p95 | text E2E p95 | vlm E2E p95 | text queue p95 | vlm queue p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in run_summaries:
        by_type = run.get("by_request_type") or {}
        server_by_type = run.get("server_by_request_type") or {}
        overall = run.get("overall") or {}
        lines.append(
            "| {run} | {conc} | {count} | {success:.3f} | {rps} | {text_ttft} | {vlm_ttft} | {text_e2e} | {vlm_e2e} | {text_q} | {vlm_q} |".format(
                run=run.get("run_name"),
                conc=run.get("concurrency"),
                count=overall.get("count"),
                success=overall.get("success_rate", 0.0),
                rps=fmt(overall.get("request_throughput_rps")),
                text_ttft=metric(by_type, "text", "ttft", "p95"),
                vlm_ttft=metric(by_type, "vlm", "ttft", "p95"),
                text_e2e=metric(by_type, "text", "e2e_latency", "p95"),
                vlm_e2e=metric(by_type, "vlm", "e2e_latency", "p95"),
                text_q=metric(server_by_type, "text", "queued_time", "p95"),
                vlm_q=metric(server_by_type, "vlm", "queued_time", "p95"),
            )
        )
    lines += [
        "",
        "## Reading Guide",
        "",
        "- Compare isolated text vs isolated VLM to answer which request type is intrinsically faster.",
        "- Compare mixed rows against isolated rows at the same concurrency to measure slowdown.",
        "- TTFT growth with stable ITL points to queueing/prefill pressure.",
        "- ITL growth points to decode contention.",
        "- p95/p99 growth with higher throughput indicates tail-latency tradeoff.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metric(summary_by_type: dict, request_type: str, section: str, key: str) -> str:
    value = ((summary_by_type.get(request_type) or {}).get(section) or {}).get(key)
    return fmt(value)


def fmt(value: object) -> str:
    if value is None:
        return "null"
    try:
        return f"{float(value):.4f}"
    except Exception:
        return str(value)


def launch_server(args: argparse.Namespace, run_root: Path, server_trace: Path) -> subprocess.Popen:
    if args.prepare_source_extensions:
        prepare_source_extensions(Path(args.vllm_repo))

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{args.vllm_repo}:{env.get('PYTHONPATH', '')}"
    env["MINIKV_VLLM_SERVER_TRACE_PATH"] = str(server_trace)
    for key in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"]:
        env.pop(key, None)

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--generation-config",
        "vllm",
        "--trust-remote-code",
    ]
    if args.enforce_eager:
        cmd.append("--enforce-eager")

    (run_root / "run_command.sh").write_text(
        "#!/usr/bin/env bash\n" + " ".join(cmd) + "\n",
        encoding="utf-8",
    )
    server_log = (run_root / "server.log").open("w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, env=env)


def prepare_source_extensions(vllm_repo: Path) -> None:
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RuntimeError("Cannot locate installed vLLM package for compiled extensions")
    installed_pkg = Path(spec.origin).parent
    source_pkg = vllm_repo / "vllm"
    source_pkg.mkdir(parents=True, exist_ok=True)
    for src in sorted(installed_pkg.rglob("*"), key=lambda p: len(p.parts)):
        if "__pycache__" in src.parts:
            continue
        rel = src.relative_to(installed_pkg)
        dst = source_pkg / rel
        if dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src, target_is_directory=src.is_dir())


def workload_matrix(workload_dir: Path, smoke: bool) -> list[dict]:
    if smoke:
        return [
            {"name": "smoke_text", "path": workload_dir / "text_capped_8k.jsonl", "concurrency": 1, "limit": 8},
            {"name": "smoke_vlm", "path": workload_dir / "vlm_capped_8k.jsonl", "concurrency": 1, "limit": 8},
        ]
    workloads = [
        ("text", "text_capped_8k.jsonl"),
        ("vlm", "vlm_capped_8k.jsonl"),
        ("mixed_1000t_200v", "mixed_1000t_200v_capped_8k.jsonl"),
        ("mixed_80t_20v", "mixed_80t_20v_capped_8k.jsonl"),
        ("mixed_50t_50v", "mixed_50t_50v_capped_8k.jsonl"),
    ]
    rows = []
    for label, filename in workloads:
        for concurrency in [1, 2, 4, 8]:
            rows.append({
                "name": f"{label}_c{concurrency}",
                "path": workload_dir / filename,
                "concurrency": concurrency,
                "limit": None,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, default=Path("output/experiments"))
    parser.add_argument("--workload-dir", type=Path, default=Path("data/workloads_capped_8k"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--vllm-repo", default=DEFAULT_VLLM_REPO)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--server-wait-timeout", type=float, default=600.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reuse-server", action="store_true")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--no-prepare-source-extensions",
        dest="prepare_source_extensions",
        action="store_false",
        help="Do not symlink installed vLLM compiled extensions into the source tree.",
    )
    parser.set_defaults(prepare_source_extensions=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    run_root = project_root / args.output_root / now_tag() / "text_vlm_baseline"
    traces = run_root / "traces"
    metrics = run_root / "metrics"
    traces.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)

    base_url = args.base_url or f"http://127.0.0.1:{args.port}"
    server_trace = traces / "server_requests.jsonl"
    config = vars(args).copy()
    config.update({
        "run_root": str(run_root),
        "base_url": base_url,
        "server_trace": str(server_trace),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    write_json(run_root / "experiment_config.json", config)

    server_proc = None
    try:
        if not args.reuse_server:
            server_proc = launch_server(args, run_root, server_trace)
            wait_for_server(base_url, args.server_wait_timeout)
        else:
            wait_for_server(base_url, 30)

        run_summaries = []
        for item in workload_matrix(project_root / args.workload_dir, args.smoke):
            run_name = item["name"]
            client_trace = traces / f"{run_name}.client.jsonl"
            gpu_trace = metrics / f"{run_name}.gpu.jsonl"
            started = time.time()
            run_workload(
                workload=item["path"],
                output=client_trace,
                base_url=base_url,
                model=args.model,
                concurrency=item["concurrency"],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                limit=item["limit"],
                gpu_metrics=gpu_trace,
            )
            summary = summarize_trace(client_trace, server_trace)
            summary["run_name"] = run_name
            summary["workload"] = str(item["path"])
            summary["concurrency"] = item["concurrency"]
            summary["limit"] = item["limit"]
            summary["wall_time_sec_runner"] = time.time() - started
            write_json(run_root / f"{run_name}.summary.json", summary)
            write_report(run_root / f"{run_name}.report.md", run_name, summary)
            run_summaries.append(summary)

        final_summary = {
            "run_root": str(run_root),
            "runs": run_summaries,
        }
        write_json(run_root / "summary.json", final_summary)
        write_matrix_report(run_root / "report.md", run_summaries)
        latest = project_root / "output" / "latest_text_vlm_baseline_dir.txt"
        latest.parent.mkdir(parents=True, exist_ok=True)
        latest.write_text(str(run_root) + "\n", encoding="utf-8")
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    main()
