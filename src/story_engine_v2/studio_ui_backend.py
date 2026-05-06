from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from story_engine_v2.contracts import ValidationReport
from story_engine_v2.model_manager import ModelManager
from story_engine_v2.runtime_state import EngineRunState, RunStateStore
from story_engine_v2.validator import validate_phase_document
from ui.session_manager import (
    INPUT_FILES,
    ROOT,
    get_active_project,
    initialize_project,
    input_path,
    list_projects,
    project_paths,
    set_active_project,
    update_session,
)


STATE_DIR = ROOT / ".state" / "ui"
STATE_DIR.mkdir(parents=True, exist_ok=True)
MLX_STATE_FILE = STATE_DIR / "mlx_server.json"
CHATTERBOX_STATE_FILE = STATE_DIR / "chatterbox_server.json"
PIPELINE_PROCESS_FILE = STATE_DIR / "pipeline_runner.json"
SWIFTLM_STATE_FILE = STATE_DIR / "swiftlm_server.json"
SWIFTLM_DEFAULT_PORT = 5413

PHASE_VALIDATION = {
    "dna": 1,
    "bible": 2,
    "blueprint": 3,
}

ARTIFACT_LABELS = {
    "dna": "Story DNA",
    "bible": "Story Bible",
    "blueprint": "Chapter Blueprint",
    "style_guide": "Style Guide",
    "consistency": "Consistency Checklist",
}

DEFAULT_CHATTERBOX = {
    "base_url": "http://127.0.0.1:7861",
    "port": 7861,
    "command": "python app.py --port 7861",
    "voice_name": "",
    "model_variant": "500m",
    "exaggeration": 0.4,
    "cfg_weight": 0.65,
    "temperature": 0.72,
    "pace": 1.0,
}

LEGACY_CHATTERBOX_COMMANDS = {
    "python app.py --port 7861",
    f"{sys.executable} app.py --port 7861",
    f'python "{ROOT / "app.py"}" --port 7861',
    f'{sys.executable} "{ROOT / "app.py"}" --port 7861',
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _pid_running(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        probe = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except OSError:
        return True
    if probe.returncode != 0:
        return False
    command_text = (probe.stdout or "").strip().lower()
    if "<defunct>" in command_text:
        return False
    return True


def _check_port(host: str, port: int, timeout: float = 0.6) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _tail(path: Path, lines: int = 80) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


_LOG_TIMESTAMP_PATTERN = re.compile(r"^\[(?:\d{2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})\]")


def _timestamp_log_lines(block: str) -> str:
    """Ensure dashboard-rendered log lines include visible timestamps."""
    stamp = datetime.now().strftime("%H:%M:%S")
    out: list[str] = []
    for line in block.splitlines():
        text = line.rstrip()
        if not text:
            out.append("")
            continue
        if text.startswith("====") or _LOG_TIMESTAMP_PATTERN.match(text):
            out.append(text)
            continue
        out.append(f"[{stamp}] {text}")
    return "\n".join(out)


def pipeline_elapsed_text(project_name: str) -> str:
    """Return HH:MM:SS elapsed time while pipeline process is active."""
    del project_name
    pipeline = _read_json(PIPELINE_PROCESS_FILE, {})
    pid = pipeline.get("pid")
    if not _pid_running(pid):
        return "00:00:00"

    started_at_raw = str(pipeline.get("started_at") or "")
    started_ts = time.time()
    if started_at_raw:
        try:
            started_ts = datetime.fromisoformat(started_at_raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            started_ts = time.time()

    elapsed = max(0, int(time.time() - started_ts))
    hours = elapsed // 3600
    minutes = (elapsed % 3600) // 60
    seconds = elapsed % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def clear_dashboard_logs(project_name: str) -> str:
    """Clear UI-tracked service and pipeline log files for the active dashboard."""
    project_name = ensure_active_project(project_name)
    removed = 0
    for state_file in (MLX_STATE_FILE, CHATTERBOX_STATE_FILE, PIPELINE_PROCESS_FILE):
        state = _read_json(state_file, {})
        log_path = str(state.get("log_path") or "").strip()
        if not log_path:
            continue
        path = Path(log_path)
        if path.exists() and path.is_file():
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return f"Cleared {removed} dashboard log file(s) for project '{project_name}'."


def _chatterbox_launcher_candidates(port: int) -> list[str]:
    desktop_root = ROOT.parent
    candidates: list[str] = []

    story_engine_script = desktop_root / "Story-Engine" / "scripts" / "start_chatterbox_tts_ui.sh"
    if story_engine_script.exists():
        candidates.append(f"bash {shlex.quote(str(story_engine_script))} {int(port)} 127.0.0.1")

    story_time_script = desktop_root / "Story_Time" / "scripts" / "start_chatterbox_webui.sh"
    if story_time_script.exists():
        candidates.append(f"bash {shlex.quote(str(story_time_script))}")

    return candidates


def _is_legacy_chatterbox_command(command: str) -> bool:
    clean = (command or "").strip()
    if not clean:
        return True
    if clean in LEGACY_CHATTERBOX_COMMANDS:
        return True
    return str(ROOT / "app.py") in clean or clean.endswith("app.py --port 7861")


def _resolve_chatterbox_command(command: str, port: int) -> tuple[str, str | None]:
    clean = (command or "").strip()
    if not _is_legacy_chatterbox_command(clean):
        return clean, None

    candidates = _chatterbox_launcher_candidates(port)
    if candidates:
        return candidates[0], None

    return "", (
        "No usable Chatterbox launcher was found. "
        "The saved/default command still points at a missing workspace app.py. "
        "Expected a sibling launcher like '/Users/wes/Desktop/Story-Engine/scripts/start_chatterbox_tts_ui.sh'."
    )


def _state_file_for_project(project_name: str) -> Path:
    return project_paths(project_name).state_dir / "pipeline_status.json"


def _checkpoint_file_for_project(project_name: str) -> Path:
    return project_paths(project_name).state_dir / "pipeline_checkpoints.json"


def ensure_active_project(project_name: str | None = None) -> str:
    chosen = (project_name or "").strip() or get_active_project()
    if not chosen:
        chosen = set_active_project("default-project")
    initialize_project(chosen)
    return chosen


def project_choices() -> list[str]:
    names = list_projects()
    return names or [ensure_active_project("default-project")]


def create_or_select_project(project_name: str) -> str:
    return set_active_project(project_name.strip())


def reset_project(project_name: str) -> str:
    project_name = ensure_active_project(project_name)
    paths = project_paths(project_name)
    if paths.root.exists():
        shutil.rmtree(paths.root)
    set_active_project(project_name)
    return project_name


def project_summary(project_name: str) -> str:
    project_name = ensure_active_project(project_name)
    paths = initialize_project(project_name)
    session = _read_json(paths.session_file, {})
    active_voice = session.get("active_voice", "")
    lines = [
        f"Project: {paths.name}",
        f"Root: {paths.root}",
        f"Inputs: {paths.inputs_dir}",
        f"JSON: {paths.json_dir}",
        f"Outputs: {paths.output_dir}",
        f"Voice: {active_voice or 'not selected'}",
        f"Stage: {session.get('active_stage', 'idle')}",
    ]
    return "\n".join(lines)


def artifact_rows(project_name: str) -> list[list[str]]:
    project_name = ensure_active_project(project_name)
    rows: list[list[str]] = []
    for key, file_name in INPUT_FILES.items():
        path = input_path(project_name, key)
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        modified = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds") if exists else ""
        text = path.read_text(encoding="utf-8", errors="replace").strip() if exists else ""
        validation = "not checked"
        if text and key in PHASE_VALIDATION:
            report = validate_phase_document(PHASE_VALIDATION[key], text, strict=False)
            validation = "valid" if report.valid else f"issues:{len(report.issues)}"
        elif text:
            validation = "present"
        rows.append([
            key,
            ARTIFACT_LABELS[key],
            path.name,
            "yes" if exists else "no",
            "yes" if bool(text) else "no",
            str(size),
            modified,
            validation,
        ])
    return rows


def readiness_report(project_name: str) -> str:
    project_name = ensure_active_project(project_name)
    rows = artifact_rows(project_name)
    missing = [row[1] for row in rows if row[3] == "no" or row[4] == "no"]
    issues = [f"{row[1]} ({row[7]})" for row in rows if row[7].startswith("issues:")]
    json_dir = project_paths(project_name).json_dir
    generated = sorted(p.name for p in json_dir.glob("*.json"))
    lines = ["Readiness Report"]
    if missing:
        lines.append("Missing or empty artifacts:")
        lines.extend(f"- {item}" for item in missing)
    if issues:
        lines.append("Validation concerns:")
        lines.extend(f"- {item}" for item in issues)
    if generated:
        lines.append("Converted JSON present:")
        lines.extend(f"- {name}" for name in generated)
    if not missing and not issues:
        lines.append("Core source artifacts are present. Conversion and launch can proceed to the next checks.")
    return "\n".join(lines)


def load_artifact_text(project_name: str, artifact_key: str) -> str:
    project_name = ensure_active_project(project_name)
    return input_path(project_name, artifact_key).read_text(encoding="utf-8", errors="replace") if input_path(project_name, artifact_key).exists() else ""


def save_artifact_text(project_name: str, artifact_key: str, text: str) -> str:
    project_name = ensure_active_project(project_name)
    path = input_path(project_name, artifact_key)
    path.write_text(text or "", encoding="utf-8")
    return f"Saved {path.name}"


def import_artifact_file(project_name: str, artifact_key: str, uploaded_path: str | None) -> str:
    if not uploaded_path:
        return "Choose a file to upload."
    project_name = ensure_active_project(project_name)
    target = input_path(project_name, artifact_key)
    shutil.copyfile(uploaded_path, target)
    return f"Imported {Path(uploaded_path).name} -> {target.name}"


def _validation_dict(report: ValidationReport) -> dict[str, Any]:
    return report.to_dict() if hasattr(report, "to_dict") else {"valid": True, "issues": []}


def convert_project_inputs(project_name: str) -> tuple[str, str]:
    project_name = ensure_active_project(project_name)
    paths = initialize_project(project_name)
    payload: dict[str, Any] = {
        "project": project_name,
        "generated_at": _now_iso(),
        "inputs": {},
    }
    generated_files: list[str] = []

    for key, file_name in INPUT_FILES.items():
        path = paths.inputs_dir / file_name
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        entry: dict[str, Any] = {
            "artifact_key": key,
            "label": ARTIFACT_LABELS[key],
            "source_file": file_name,
            "present": path.exists(),
            "content": text,
        }
        if text and key in PHASE_VALIDATION:
            entry["validation"] = _validation_dict(validate_phase_document(PHASE_VALIDATION[key], text, strict=False))
        payload["inputs"][key] = entry

        out_path = paths.json_dir / f"{key}.json"
        out_path.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        generated_files.append(out_path.name)

    bundle_path = paths.json_dir / "project_bundle.json"
    bundle_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    generated_files.append(bundle_path.name)

    preview = json.dumps(payload, indent=2)
    return f"Generated {len(generated_files)} JSON files in {paths.json_dir}", preview[:6000]


def voice_choices(project_name: str) -> list[str]:
    project_name = ensure_active_project(project_name)
    paths = initialize_project(project_name)
    names = [p.name for p in sorted(paths.voices_dir.iterdir()) if p.is_file()]
    return names


def import_voice_file(project_name: str, uploaded_path: str | None) -> str:
    if not uploaded_path:
        return "Choose a voice file to upload."
    project_name = ensure_active_project(project_name)
    paths = initialize_project(project_name)
    source = Path(uploaded_path)
    target = paths.voices_dir / source.name
    shutil.copyfile(source, target)
    return f"Imported voice: {target.name}"


def validate_voice_file(project_name: str, voice_name: str) -> str:
    project_name = ensure_active_project(project_name)
    if not voice_name:
        return "Choose a voice file first."
    path = project_paths(project_name).voices_dir / voice_name
    if not path.exists():
        return "Voice file not found."
    details = [f"Voice file: {path.name}", f"Size: {path.stat().st_size} bytes"]
    if path.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff"}:
        details.append("Extension: unsupported")
    else:
        details.append(f"Extension: {path.suffix.lower()}")
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as handle:
                frames = handle.getnframes()
                rate = handle.getframerate() or 1
                details.append(f"Duration: {frames / rate:.2f}s")
                details.append(f"Channels: {handle.getnchannels()}")
                details.append(f"Sample Rate: {rate}")
        except wave.Error as exc:
            details.append(f"Wave parse error: {exc}")
    return "\n".join(details)


def select_active_voice(project_name: str, voice_name: str) -> str:
    project_name = ensure_active_project(project_name)
    update_session(project_name, active_voice=voice_name)
    return f"Active voice set to {voice_name}" if voice_name else "Active voice cleared."


def available_model_paths() -> list[str]:
    """Return paths for locally available models (legacy helper)."""
    manager = ModelManager()
    choices: list[str] = []
    for key in manager.RECOMMENDED_MODELS:
        model_path = manager.get_model_path(key)
        if model_path.exists():
            choices.append(str(model_path))
    return list(dict.fromkeys(choices))


def _is_ternary_meta(meta: dict[str, Any]) -> bool:
    quant = str(meta.get("quantization", "")).lower()
    rec = [str(item).lower() for item in meta.get("recommended_for", [])]
    return "1.58" in quant or "ternary" in rec or "1.58-bit" in rec


def all_model_entries() -> list[dict[str, Any]]:
    """Return metadata catalog for all known models with download status."""
    manager = ModelManager()
    entries: list[dict[str, Any]] = []
    for key, meta in manager.RECOMMENDED_MODELS.items():
        path = manager.get_model_path(key)
        is_ternary = _is_ternary_meta(meta)
        entries.append({
            "key": key,
            "label": meta["description"],
            "quant": meta["quantization"],
            "backend": meta["inference_backend"],
            "repo": meta["repo"],
            "is_gguf": False,
            "is_ternary": is_ternary,
            "mlx_compatible": True,
            "is_downloaded": path.exists(),
            "path": str(path),
        })
    for key, meta in manager.GGUF_MODELS.items():
        gguf_path = manager.get_gguf_path(key)
        entries.append({
            "key": key,
            "label": meta["description"],
            "quant": "GGUF",
            "backend": meta["inference_backend"],
            "repo": meta["repo"],
            "is_gguf": True,
            "is_ternary": True,
            "mlx_compatible": False,
            "is_downloaded": gguf_path.exists(),
            "path": str(gguf_path),
        })
    return entries


def labeled_model_choices(include_dense: bool = False, include_gguf: bool = True) -> list[tuple[str, str]]:
    """Return (display_label, value) tuples for Gradio model dropdowns.

    Downloaded MLX models show '[ready]'.
    Undownloaded MLX models show '[not downloaded]' with value 'key:<key>'.
    GGUF models show '[GGUF — needs llama.cpp]' with value 'gguf:<key>'.
    """
    choices: list[tuple[str, str]] = []
    seen_values: set[str] = set()

    for entry in all_model_entries():
        if not include_dense and (not entry["is_ternary"]) and (not entry["is_gguf"]):
            continue
        if entry["is_gguf"]:
            if not include_gguf:
                continue
            val = f"gguf:{entry['key']}"
            if val not in seen_values:
                choices.append((f"{entry['label']} [GGUF — needs llama.cpp]", val))
                seen_values.add(val)
        elif entry["is_downloaded"] and entry["path"] not in seen_values:
            choices.append((f"{entry['label']} [ready]", entry["path"]))
            seen_values.add(entry["path"])
        else:
            val = f"key:{entry['key']}"
            if val not in seen_values:
                choices.append((f"{entry['label']} [not downloaded]", val))
                seen_values.add(val)

    return choices


def _find_model_entry_by_key(model_key: str) -> dict[str, Any] | None:
    for entry in all_model_entries():
        if entry["key"] == model_key:
            return entry
    return None


def _resolve_mlx_model_value(model_value: str, role_label: str) -> tuple[Path | None, str | None]:
    """Resolve dropdown model values to a valid MLX model path.

    Returns (path, error_message). If error_message is not None, path will be None.
    """
    clean = (model_value or "").strip()
    if not clean:
        return None, f"No {role_label} model selected."

    if clean.startswith("gguf:"):
        key = clean.split(":", 1)[1]
        return None, (
            f"{role_label} model '{key}' is GGUF and not compatible with MLX-LM. "
            "Use an MLX ternary model (1.58-bit/safetensors) for this pipeline."
        )

    if clean.startswith("key:"):
        key = clean.split(":", 1)[1]
        entry = _find_model_entry_by_key(key)
        if entry is None:
            return None, f"Unknown {role_label} model key '{key}'."
        if entry["is_gguf"] or not entry["mlx_compatible"]:
            return None, f"{role_label} model '{key}' is not MLX-compatible."
        if not entry["is_ternary"]:
            return None, f"{role_label} model '{key}' is dense; this pipeline is configured for ternary-first models."
        return None, f"{role_label} model '{key}' is not downloaded yet. Use Download Selected Model first."

    path = Path(clean)
    if not path.exists():
        return None, f"{role_label} model path does not exist: {path}"
    return path, None


def _download_model_by_key(key: str, gguf: bool) -> str:
    """Download a model by catalog key. Returns a status string."""
    manager = ModelManager()
    try:
        if gguf:
            path = manager.download_gguf_model(key)
            return (
                f"Downloaded GGUF '{key}' to {path}.\n"
                "Note: GGUF models require llama.cpp/llama-server — "
                "they cannot be used with the MLX server."
            )
        else:
            path = manager.download_model(key)
            return f"Downloaded '{key}' to {path}. Refresh model dropdown to see it."
    except KeyError:
        return f"Unknown model key: {key}"
    except ImportError:
        return "huggingface_hub not installed. Run: pip install huggingface-hub"
    except Exception as exc:
        return f"Download failed for '{key}': {exc}"


def trigger_model_download(model_value: str) -> str:
    """Trigger download for a model given its dropdown value string."""
    clean = (model_value or "").strip()
    if not clean:
        return "No model selected."
    if clean.startswith("key:"):
        return _download_model_by_key(clean[4:], gguf=False)
    if clean.startswith("gguf:"):
        return _download_model_by_key(clean[5:], gguf=True)
    return f"Model is already available at:\n{clean}"


def _start_service(state_file: Path, command: str | list[str], port: int, label: str, host: str = "127.0.0.1") -> str:
    state = _read_json(state_file, {})
    if _pid_running(state.get("pid")):
        return f"{label} already running (pid={state['pid']})"
    if isinstance(command, str):
        argv = shlex.split(command) if command.strip() else []
        command_display = command
    else:
        argv = [str(part) for part in command if str(part).strip()]
        command_display = " ".join(shlex.quote(part) for part in argv)
    if not argv:
        return f"No {label} command configured."
    log_path = STATE_DIR / f"{label.lower().replace(' ', '_')}_{int(time.time())}.log"
    base_state = {
        "pid": None,
        "last_pid": None,
        "port": int(port),
        "host": host,
        "command": command_display,
        "log_path": str(log_path),
        "started_at": _now_iso(),
        "startup_status": "starting",
        "startup_detail": f"launching process for port {int(port)}",
    }
    try:
        with log_path.open("w", encoding="utf-8") as handle:
            proc = subprocess.Popen(
                argv,
                cwd=str(ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except Exception as exc:
        failure_state = dict(base_state)
        failure_state.update(
            {
                "startup_status": "launch_failed",
                "startup_detail": str(exc),
            }
        )
        _write_json(state_file, failure_state)
        return f"{label} failed to launch: {exc}"

    running_state = dict(base_state)
    running_state.update(
        {
            "pid": proc.pid,
            "last_pid": proc.pid,
            "startup_detail": f"process launched; waiting for port {int(port)}",
        }
    )
    _write_json(state_file, running_state)

    deadline = time.time() + 8.0
    while time.time() < deadline:
        if _check_port(host, int(port)):
            success_state = dict(running_state)
            success_state.update(
                {
                    "startup_status": "running",
                    "startup_detail": f"listening on {host}:{int(port)}",
                }
            )
            _write_json(state_file, success_state)
            return f"{label} launched (pid={proc.pid}, listening=True)"
        if not _pid_running(proc.pid):
            log_tail = _tail(log_path, 20).strip()
            detail = f"process exited before port {int(port)} opened"
            failed_state = dict(running_state)
            failed_state.update(
                {
                    "pid": None,
                    "startup_status": "exited_early",
                    "startup_detail": detail,
                    "last_log_tail": log_tail,
                }
            )
            _write_json(state_file, failed_state)
            if log_tail:
                return f"{label} exited early before opening port {int(port)}. Recent log tail:\n{log_tail}"
            return f"{label} exited early before opening port {int(port)}. No log output captured."
        time.sleep(0.25)

    warmup_tail = _tail(log_path, 20).strip()
    warmup_state = dict(running_state)
    warmup_state.update(
        {
            "startup_status": "warming",
            "startup_detail": f"process is still running but port {int(port)} is not listening yet",
            "last_log_tail": warmup_tail,
        }
    )
    _write_json(state_file, warmup_state)
    if warmup_tail:
        return (
            f"{label} launched (pid={proc.pid}, listening=False, status=warming). Recent log tail:\n"
            f"{warmup_tail}"
        )
    return f"{label} launched (pid={proc.pid}, listening=False, status=warming)."


def _stop_service(state_file: Path, label: str) -> str:
    state = _read_json(state_file, {})
    pid = state.get("pid")
    if not _pid_running(pid):
        return f"{label} is not running."
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    stopped_state = dict(state)
    stopped_state.update(
        {
            "pid": None,
            "last_pid": pid,
            "startup_status": "stopped",
            "startup_detail": f"stop signal sent to pid={pid}",
        }
    )
    _write_json(state_file, stopped_state)
    return f"Stop signal sent to {label} pid={pid}."


def start_mlx_server(model_path: str, port: int) -> str:
    resolved_path, error = _resolve_mlx_model_value(model_path, "Writer")
    if error:
        return error
    command = [
        sys.executable,
        "-m",
        "mlx_lm.server",
        "--model",
        str(resolved_path),
        "--port",
        str(int(port)),
    ]
    return _start_service(MLX_STATE_FILE, command, port, "MLX Server")


def stop_mlx_server() -> str:
    return _stop_service(MLX_STATE_FILE, "MLX Server")


def _find_swiftlm_binary() -> Path | None:
    """Locate the SwiftLM binary.

    Search order:
    1. ~/.story-engine/bin/SwiftLM  (installed by setup_dependencies.sh)
    2. PATH via shutil.which
    """
    candidate = Path.home() / ".story-engine" / "bin" / "SwiftLM"
    if candidate.exists():
        return candidate
    found = shutil.which("SwiftLM")
    if found:
        return Path(found)
    return None


def start_swiftlm_server(
    model_path: str,
    port: int = SWIFTLM_DEFAULT_PORT,
    turbo_kv: bool = True,
    stream_experts: bool = False,
) -> str:
    """Start a SwiftLM inference server with optional --turbo-kv KV compression.

    --turbo-kv activates Metal-native 3-bit PolarQuant+QJL KV-cache compression
    (~3.5× vs FP16). It is enabled by default and is recommended for all
    1-bit / 1.58-bit BitNet models on this hardware.

    --stream-experts enables SSD-streaming of MoE expert weights and is only
    meaningful for 100B+ MoE models.
    """
    binary = _find_swiftlm_binary()
    if binary is None:
        return (
            "SwiftLM binary not found. Build it first:\n"
            "  bash scripts/setup_dependencies.sh"
        )
    resolved_path, error = _resolve_mlx_model_value(model_path, "SwiftLM")
    if error:
        return error
    command: list[str | Path] = [
        binary,
        "--model", str(resolved_path),
        "--port", str(int(port)),
    ]
    if turbo_kv:
        command.append("--turbo-kv")
    if stream_experts:
        command.append("--stream-experts")
    return _start_service(SWIFTLM_STATE_FILE, command, int(port), "SwiftLM Server")


def stop_swiftlm_server() -> str:
    """Stop the running SwiftLM server (if any)."""
    return _stop_service(SWIFTLM_STATE_FILE, "SwiftLM Server")


def save_chatterbox_settings(
    project_name: str,
    base_url: str,
    port: int,
    command: str,
    model_variant: str,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    pace: float,
) -> str:
    project_name = ensure_active_project(project_name)
    resolved_command, resolution_error = _resolve_chatterbox_command(command, int(port))
    if resolution_error:
        return resolution_error
    settings = {
        "base_url": base_url.strip(),
        "port": int(port),
        "command": resolved_command,
        "model_variant": str(model_variant or "500m").strip() or "500m",
        "exaggeration": float(exaggeration),
        "cfg_weight": float(cfg_weight),
        "temperature": float(temperature),
        "pace": float(pace),
    }
    update_session(project_name, chatterbox=settings)
    return "Chatterbox settings saved."


def load_chatterbox_settings(project_name: str) -> dict[str, Any]:
    project_name = ensure_active_project(project_name)
    session = _read_json(project_paths(project_name).session_file, {})
    data = session.get("chatterbox", {})
    if not isinstance(data, dict):
        data = {}
    merged = dict(DEFAULT_CHATTERBOX)
    merged.update(data)
    resolved_command, _ = _resolve_chatterbox_command(merged.get("command", ""), int(merged.get("port", DEFAULT_CHATTERBOX["port"])))
    if resolved_command:
        merged["command"] = resolved_command
    return merged


def start_chatterbox_service(project_name: str, command: str, port: int) -> str:
    project_name = ensure_active_project(project_name)
    current_settings = load_chatterbox_settings(project_name)
    resolved_command, resolution_error = _resolve_chatterbox_command(
        (command or "").strip() or current_settings.get("command", ""),
        int(port or current_settings.get("port", DEFAULT_CHATTERBOX["port"])),
    )
    if resolution_error:
        return resolution_error
    save_chatterbox_settings(
        project_name,
        current_settings.get("base_url", DEFAULT_CHATTERBOX["base_url"]),
        port,
        resolved_command,
        current_settings.get("model_variant", DEFAULT_CHATTERBOX["model_variant"]),
        current_settings.get("exaggeration", DEFAULT_CHATTERBOX["exaggeration"]),
        current_settings.get("cfg_weight", DEFAULT_CHATTERBOX["cfg_weight"]),
        current_settings.get("temperature", DEFAULT_CHATTERBOX["temperature"]),
        current_settings.get("pace", DEFAULT_CHATTERBOX["pace"]),
    )
    return _start_service(CHATTERBOX_STATE_FILE, resolved_command, port, "Chatterbox")


def stop_chatterbox_service() -> str:
    return _stop_service(CHATTERBOX_STATE_FILE, "Chatterbox")


def generate_consistency_checklist(
    project_name: str,
    model_path: str,
) -> tuple[str, list[list[str]], str]:
    """Generate a consistency checklist using the active writer model.

    Reads converted dna/bible/blueprint JSON artifacts, constructs a prompt,
    generates via MLXInferenceClient, and saves result to both
    inputs/consistency_checklist.txt and json/consistency.json.

    Returns (status_message, updated_artifact_rows, updated_readiness_report).
    """
    project_name = ensure_active_project(project_name)
    paths = initialize_project(project_name)

    # Collect story context from converted JSON artifacts
    context_parts: list[str] = []
    for key in ("dna", "bible", "blueprint"):
        json_file = paths.json_dir / f"{key}.json"
        if json_file.exists():
            data = _read_json(json_file, {})
            content = data.get("content", "")
            if content:
                context_parts.append(f"### {ARTIFACT_LABELS.get(key, key)}\n{content[:1200]}")

    if not context_parts:
        status = (
            "No converted artifacts found. "
            "Add DNA, Bible, and Blueprint in the Artifacts tab, then run Conversion."
        )
        return status, artifact_rows(project_name), readiness_report(project_name)

    model, error = _resolve_mlx_model_value(model_path, "Writer")
    if error:
        status = error
        return status, artifact_rows(project_name), readiness_report(project_name)

    try:
        from story_engine_v2.inference import GenerationConfig, MLXInferenceClient
    except ImportError:
        status = "mlx-lm is not installed. Install it to use model-based generation."
        return status, artifact_rows(project_name), readiness_report(project_name)

    context = "\n\n".join(context_parts)
    prompt = (
        "You are a professional story editor. Based on the story documents below, "
        "generate a numbered consistency checklist of 12-15 specific rules that MUST "
        "be maintained across every chapter.\n\n"
        "Cover: character names and traits, world-building rules, timeline constraints, "
        "plot logic, cause-and-effect consequences, and narrative voice.\n\n"
        "Format: one numbered rule per line. Be concrete and specific.\n\n"
        f"STORY DOCUMENTS:\n{context[:3000]}\n\n"
        "CONSISTENCY CHECKLIST:\n1."
    )
    try:
        client = MLXInferenceClient(model)
        raw = client.generate(prompt, GenerationConfig(max_tokens=600, temperature=0.4, top_p=0.9))
        result = f"1.{raw}".strip()

        target = paths.inputs_dir / "consistency_checklist.txt"
        target.write_text(result, encoding="utf-8")
        _write_json(
            paths.json_dir / "consistency.json",
            {
                "artifact_key": "consistency",
                "label": "Consistency Checklist",
                "content": result,
                "source": "generated",
            },
        )
        line_count = len([ln for ln in result.splitlines() if ln.strip()])
        status = f"Generated {line_count}-line consistency checklist saved to consistency_checklist.txt."
        return status, artifact_rows(project_name), readiness_report(project_name)
    except Exception as exc:
        status = f"Generation failed: {exc}"
        return status, artifact_rows(project_name), readiness_report(project_name)


def _latest_output_rows(project_name: str) -> list[list[str]]:
    project_name = ensure_active_project(project_name)
    outputs_dir = project_paths(project_name).output_dir
    files = sorted(outputs_dir.glob("*"), key=lambda item: item.stat().st_mtime, reverse=True)[:20]
    rows: list[list[str]] = []
    for path in files:
        rows.append([
            path.name,
            path.suffix,
            str(path.stat().st_size),
            datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        ])
    return rows


def _validate_mlx_model_preflight(model_path: Path) -> str | None:
    """Fail fast if the selected model cannot be loaded by mlx_lm."""
    try:
        from story_engine_v2.inference import MLXInferenceClient

        _ = MLXInferenceClient(model_path)
        return None
    except Exception as exc:
        return (
            "Writer model preflight failed for local MLX runtime. "
            "Choose a compatible MLX model path and retry. "
            f"Details: {exc}"
        )


def start_pipeline_run(
    project_name: str,
    model_path: str,
    operator_model_path: str,
    chapter_start: int,
    chapter_end: int,
    narrate: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    word_count: int,
    narration_pace: float,
) -> str:
    project_name = ensure_active_project(project_name)
    state = _read_json(PIPELINE_PROCESS_FILE, {})
    if _pid_running(state.get("pid")):
        return f"Pipeline already running (pid={state['pid']})"

    writer_model, writer_error = _resolve_mlx_model_value(model_path, "Writer")
    if writer_error:
        return writer_error
    model_preflight_error = _validate_mlx_model_preflight(writer_model)
    if model_preflight_error:
        return model_preflight_error

    operator_model: Path | None = None
    clean_op = (operator_model_path or "").strip()
    if clean_op:
        operator_model, op_error = _resolve_mlx_model_value(clean_op, "Operator")
        if op_error:
            return op_error

    paths = initialize_project(project_name)
    status_file = _state_file_for_project(project_name)
    log_path = STATE_DIR / f"pipeline_{int(time.time())}.log"
    command = [
        sys.executable,
        "scripts/story_engine.py",
        "run-range",
        "--chapter-start",
        str(int(chapter_start)),
        "--chapter-end",
        str(int(chapter_end)),
        "--model-path",
        str(writer_model),
        "--outputs-dir",
        str(paths.output_dir),
        "--audio-dir",
        str(paths.audio_dir),
        "--project-name",
        str(project_name),
        "--state-file",
        str(status_file),
        "--checkpoint-file",
        str(_checkpoint_file_for_project(project_name)),
        "--max-tokens",
        str(int(max_tokens)),
        "--temperature",
        str(float(temperature)),
        "--top-p",
        str(float(top_p)),
        "--word-count",
        str(int(word_count)),
        "--narration-pace",
        str(float(narration_pace)),
    ]
    if narrate:
        command.append("--narrate")
    if operator_model is not None:
        command.extend(["--operator-model", str(operator_model)])

    mlx_stop_note = ""
    mlx_state = _read_json(MLX_STATE_FILE, {})
    mlx_pid = mlx_state.get("pid")
    if _pid_running(mlx_pid):
        mlx_stop_note = _stop_service(MLX_STATE_FILE, "MLX Server")

    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _write_json(
        PIPELINE_PROCESS_FILE,
        {
            "pid": proc.pid,
            "project": project_name,
            "chapter_start": int(chapter_start),
            "chapter_end": int(chapter_end),
            "log_path": str(log_path),
            "status_file": str(status_file),
            "runner_mode": "inprocess-mlx",
            "mlx_stop_note": mlx_stop_note,
            "started_at": _now_iso(),
        },
    )
    update_session(project_name, active_stage="queued", last_run_started_at=_now_iso())
    base = f"Pipeline run started for chapters {chapter_start}-{chapter_end} (pid={proc.pid})"
    if mlx_stop_note:
        return (
            base
            + "\n"
            + "Pipeline uses in-process MLX generation and does not require mlx_lm.server. "
            + "MLX server was stopped before run to prevent memory contention.\n"
            + mlx_stop_note
        )
    return base


def stop_pipeline_run(project_name: str) -> str:
    project_name = ensure_active_project(project_name)
    state = _read_json(PIPELINE_PROCESS_FILE, {})
    pid = state.get("pid")
    if not _pid_running(pid):
        return "Pipeline is not running."
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    update_session(project_name, active_stage="stopped", pause_reason="Stopped from UI")
    return f"Stop signal sent to pipeline pid={pid}."


def reset_run_outputs(project_name: str, mode: str, chapter_start: int, chapter_end: int) -> str:
    project_name = ensure_active_project(project_name)
    paths = initialize_project(project_name)
    removed: list[str] = []
    targets = list(range(int(chapter_start), int(chapter_end) + 1)) if mode == "range" else [int(chapter_start)]
    if mode == "all":
        targets = []
    for path in paths.output_dir.glob("*"):
        name = path.name.lower()
        if mode == "all":
            path.unlink()
            removed.append(path.name)
            continue
        for chapter_number in targets:
            if name.startswith(f"chapter{chapter_number}_"):
                path.unlink()
                removed.append(path.name)
                break
    checkpoint = _checkpoint_file_for_project(project_name)
    if checkpoint.exists():
        if mode == "all":
            checkpoint.unlink()
        else:
            store = RunStateStore(checkpoint)
            state = store.load()
            if mode == "single":
                state.completed_chapters.pop(int(chapter_start), None)
            elif mode == "range":
                for chapter_number in targets:
                    state.completed_chapters.pop(int(chapter_number), None)
            store.save(state)
    return f"Removed {len(removed)} output files."


def monitor_snapshot(project_name: str) -> tuple[str, str, list[list[str]]]:
    project_name = ensure_active_project(project_name)
    mlx = _read_json(MLX_STATE_FILE, {})
    chatterbox = _read_json(CHATTERBOX_STATE_FILE, {})
    pipeline = _read_json(PIPELINE_PROCESS_FILE, {})
    pipeline_status = _read_json(_state_file_for_project(project_name), {})

    lines = ["Services"]
    for label, state in (("MLX", mlx), ("Chatterbox", chatterbox)):
        pid = state.get("pid")
        port = int(state.get("port", 0)) if state else 0
        running = _pid_running(pid)
        listening = _check_port(state.get("host", "127.0.0.1"), port) if running and port else False
        lines.append(f"- {label}: {'RUNNING' if running else 'STOPPED'} pid={pid or ''} port={port or ''} listening={listening}")
        if state.get("startup_status"):
            lines.append(f"  startup status: {state.get('startup_status')}")
        if state.get("startup_detail"):
            lines.append(f"  startup detail: {state.get('startup_detail')}")
        if state.get("log_path"):
            lines.append(f"  log: {state.get('log_path')}")

    pipeline_pid = pipeline.get("pid")
    pipeline_running = _pid_running(pipeline_pid)
    lines.append(f"- Pipeline: {'RUNNING' if pipeline_running else 'IDLE'} pid={pipeline_pid or ''}")
    if pipeline.get("runner_mode"):
        lines.append(f"- Pipeline mode: {pipeline.get('runner_mode')}")
    if pipeline.get("mlx_stop_note"):
        lines.append(f"- Pipeline startup note: {pipeline.get('mlx_stop_note')}")
    if pipeline_running and pipeline.get("runner_mode") == "inprocess-mlx":
        lines.append("- Pipeline MLX runtime: in-process (mlx_lm.server is optional)")
    if pipeline_status:
        lines.append(f"- Current chapter: {pipeline_status.get('current_chapter', '')}")
        lines.append(f"- Current stage: {pipeline_status.get('current_stage', '')}")
        lines.append(f"- Progress: {pipeline_status.get('completed_count', 0)}/{pipeline_status.get('total_chapters', 0)}")
        lines.append(f"- Last message: {pipeline_status.get('message', '')}")

    log_parts = []
    if mlx.get("log_path"):
        log_parts.append("==== MLX LOG ====")
        log_parts.append(_timestamp_log_lines(_tail(Path(mlx["log_path"]), 30)))
    if chatterbox.get("log_path"):
        log_parts.append("==== CHATTERBOX LOG ====")
        log_parts.append(_timestamp_log_lines(_tail(Path(chatterbox["log_path"]), 30)))
    if pipeline.get("log_path"):
        log_parts.append("==== PIPELINE LOG ====")
        log_parts.append(_timestamp_log_lines(_tail(Path(pipeline["log_path"]), 60)))

    return "\n".join(lines), "\n".join(part for part in log_parts if part).strip(), _latest_output_rows(project_name)
