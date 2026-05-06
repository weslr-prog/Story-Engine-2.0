#!/usr/bin/env python3
"""Main entrypoint for Story Engine 2.0 operations."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from story_engine_v2.pipeline_runner import run_chapter_range, run_one_chapter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Story Engine 2.0 main entrypoint")
    sub = parser.add_subparsers(dest="command", required=True)

    ui_parser = sub.add_parser("ui", help="Launch Gradio dashboard")
    ui_parser.add_argument("--host", default="127.0.0.1")
    ui_parser.add_argument("--port", type=int, default=7860)

    run_parser = sub.add_parser("run", help="Run one chapter end-to-end")
    run_parser.add_argument("--chapter", type=int, default=1)
    run_parser.add_argument("--model-path", default=str(REPO_ROOT / ".models" / "tinier-llama-1b"))
    run_parser.add_argument("--narrate", action="store_true")
    run_parser.add_argument("--max-tokens", type=int, default=900)
    run_parser.add_argument("--temperature", type=float, default=0.7)
    run_parser.add_argument("--top-p", type=float, default=0.92)
    run_parser.add_argument("--outputs-dir", default="")
    run_parser.add_argument("--audio-dir", default="")
    run_parser.add_argument("--project-name", default="")
    run_parser.add_argument("--narration-pace", type=float, default=1.0)
    run_parser.add_argument(
        "--backend", default="auto", choices=["auto", "swiftlm", "mlx"],
        help="Inference backend: auto (SwiftLM→MLX), swiftlm, or mlx",
    )
    run_parser.add_argument("--scenes-per-chapter", type=int, default=7,
                            help="Number of scenes to generate per chapter (default: 7)")

    range_parser = sub.add_parser("run-range", help="Run a chapter range end-to-end")
    range_parser.add_argument("--chapter-start", type=int, required=True)
    range_parser.add_argument("--chapter-end", type=int, required=True)
    range_parser.add_argument("--model-path", default=str(REPO_ROOT / ".models" / "tinier-llama-1b"))
    range_parser.add_argument("--narrate", action="store_true")
    range_parser.add_argument("--max-tokens", type=int, default=900)
    range_parser.add_argument("--temperature", type=float, default=0.7)
    range_parser.add_argument("--top-p", type=float, default=0.92)
    range_parser.add_argument("--outputs-dir", default="")
    range_parser.add_argument("--audio-dir", default="")
    range_parser.add_argument("--project-name", default="")
    range_parser.add_argument("--state-file", default="")
    range_parser.add_argument("--checkpoint-file", default="")
    range_parser.add_argument("--word-count", type=int, default=2200)
    range_parser.add_argument("--narration-pace", type=float, default=1.0)
    range_parser.add_argument("--operator-model", default="", help="Path to operator model for LLM quality + consistency checks")
    range_parser.add_argument(
        "--backend", default="auto", choices=["auto", "swiftlm", "mlx"],
        help="Inference backend: auto (SwiftLM→MLX), swiftlm, or mlx",
    )
    range_parser.add_argument("--scenes-per-chapter", type=int, default=7,
                              help="Number of scenes to generate per chapter (default: 7)")

    mlx_parser = sub.add_parser("start-mlx-server", help="Start mlx_lm.server (blocking)")
    mlx_parser.add_argument("--model", required=True)
    mlx_parser.add_argument("--port", type=int, default=8080)

    swiftlm_parser = sub.add_parser(
        "start-swiftlm-server",
        help="Start SwiftLM inference server with --turbo-kv KV compression",
    )
    swiftlm_parser.add_argument("--model", required=True, help="Path to MLX model directory")
    swiftlm_parser.add_argument("--port", type=int, default=5413, help="Port to listen on (default: 5413)")
    swiftlm_parser.add_argument("--no-turbo-kv", action="store_true",
                                help="Disable --turbo-kv Metal KV compression (not recommended)")
    swiftlm_parser.add_argument("--stream-experts", action="store_true",
                                help="Enable SSD MoE expert streaming (for 100B+ models)")

    return parser


def run_ui(host: str, port: int) -> int:
    from ui.gradio_dashboard_v2 import build_app

    app = build_app()
    app.launch(server_name=host, server_port=port)
    return 0


def run_chapter(args: argparse.Namespace) -> int:
    outputs_dir = Path(args.outputs_dir) if args.outputs_dir else None
    result = run_one_chapter(
        repo_root=REPO_ROOT,
        chapter_number=args.chapter,
        model_path=Path(args.model_path),
        outputs_dir=outputs_dir,
        narrate=bool(args.narrate),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        narration_pace=args.narration_pace,
        backend=args.backend,
        scenes_per_chapter=args.scenes_per_chapter,
        audio_dir=Path(args.audio_dir) if args.audio_dir else None,
        project_name=(args.project_name or "").strip() or None,
    )
    print(f"chapter={result.chapter_number}")
    print(f"text={result.text_path}")
    print(f"meta={result.metadata_path}")
    print(f"audio={result.audio_path if result.audio_path else 'not-generated'}")
    print(f"quality_passed={result.quality_passed}")
    print("quality_failures=" + ",".join(result.quality_failures))
    return 0


def run_range(args: argparse.Namespace) -> int:
    results = run_chapter_range(
        repo_root=REPO_ROOT,
        chapter_start=args.chapter_start,
        chapter_end=args.chapter_end,
        model_path=Path(args.model_path),
        outputs_dir=Path(args.outputs_dir) if args.outputs_dir else None,
        narrate=bool(args.narrate),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        state_file=Path(args.state_file) if args.state_file else None,
        checkpoint_file=Path(args.checkpoint_file) if args.checkpoint_file else None,
        narration_pace=args.narration_pace,
        operator_model_path=Path(args.operator_model) if args.operator_model else None,
        backend=args.backend,
        scenes_per_chapter=args.scenes_per_chapter,
        audio_dir=Path(args.audio_dir) if args.audio_dir else None,
        project_name=(args.project_name or "").strip() or None,
    )
    print(f"chapters={args.chapter_start}-{args.chapter_end}")
    print(f"count={len(results.results)}")
    for result in results.results:
        print(f"chapter={result.chapter_number}")
        print(f"text={result.text_path}")
        print(f"meta={result.metadata_path}")
        print(f"audio={result.audio_path if result.audio_path else 'not-generated'}")
        print(f"quality_passed={result.quality_passed}")
        print("quality_failures=" + ",".join(result.quality_failures))
    return 0


def start_mlx_server(model: str, port: int) -> int:
    cmd = [sys.executable, "-m", "mlx_lm.server", "--model", model, "--port", str(port)]
    return subprocess.call(cmd)


def start_swiftlm_server_cli(args: argparse.Namespace) -> int:
    """Launch SwiftLM as a blocking foreground server via its binary."""
    import shutil as _shutil
    from pathlib import Path as _Path

    # Locate binary
    binary: _Path | None = None
    candidate = _Path.home() / ".story-engine" / "bin" / "SwiftLM"
    if candidate.exists():
        binary = candidate
    else:
        found = _shutil.which("SwiftLM")
        if found:
            binary = _Path(found)

    if binary is None:
        print(
            "ERROR: SwiftLM binary not found.\n"
            "Build it first:  bash scripts/setup_dependencies.sh",
            file=sys.stderr,
        )
        return 1

    cmd: list[str] = [
        str(binary),
        "--model", args.model,
        "--port", str(args.port),
    ]
    if not args.no_turbo_kv:
        cmd.append("--turbo-kv")
    if args.stream_experts:
        cmd.append("--stream-experts")

    print(f"Starting SwiftLM: {' '.join(cmd)}")
    return subprocess.call(cmd)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ui":
        return run_ui(args.host, args.port)
    if args.command == "run":
        return run_chapter(args)
    if args.command == "run-range":
        return run_range(args)
    if args.command == "start-mlx-server":
        return start_mlx_server(args.model, args.port)
    if args.command == "start-swiftlm-server":
        return start_swiftlm_server_cli(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
