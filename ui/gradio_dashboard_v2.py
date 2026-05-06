#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from story_engine_v2.studio_ui_backend import (
    ARTIFACT_LABELS,
    labeled_model_choices,
    trigger_model_download,
    generate_consistency_checklist,
    artifact_rows,
    clear_dashboard_logs,
    convert_project_inputs,
    create_or_select_project,
    ensure_active_project,
    import_artifact_file,
    import_voice_file,
    load_artifact_text,
    load_chatterbox_settings,
    monitor_snapshot,
    pipeline_elapsed_text,
    project_choices,
    project_summary,
    readiness_report,
    reset_project,
    reset_run_outputs,
    save_artifact_text,
    save_chatterbox_settings,
    select_active_voice,
    start_chatterbox_service,
    start_mlx_server,
    start_pipeline_run,
    stop_chatterbox_service,
    stop_mlx_server,
    stop_pipeline_run,
    validate_voice_file,
    voice_choices,
)


ARTIFACT_KEYS = list(ARTIFACT_LABELS.keys())


def _project_bundle(project_name: str) -> tuple[str, list[list[str]], str, gr.Dropdown, gr.Dropdown]:
    active = ensure_active_project(project_name)
    return (
        project_summary(active),
        artifact_rows(active),
        readiness_report(active),
        gr.Dropdown(choices=project_choices(), value=active),
        gr.Dropdown(choices=voice_choices(active), value=None),
    )


def _create_project_action(project_name: str) -> tuple[str, str, list[list[str]], str, gr.Dropdown, gr.Dropdown]:
    active = create_or_select_project(project_name)
    summary, rows, readiness, project_dropdown, voice_dropdown = _project_bundle(active)
    return f"Active project set to {active}", summary, rows, readiness, project_dropdown, voice_dropdown


def _reset_project_action(project_name: str) -> tuple[str, str, list[list[str]], str, gr.Dropdown, gr.Dropdown]:
    active = reset_project(project_name)
    summary, rows, readiness, project_dropdown, voice_dropdown = _project_bundle(active)
    return f"Reset project {active}", summary, rows, readiness, project_dropdown, voice_dropdown


def _load_artifact_action(project_name: str, artifact_key: str) -> str:
    return load_artifact_text(project_name, artifact_key)


def _save_artifact_action(project_name: str, artifact_key: str, text: str) -> tuple[str, list[list[str]], str]:
    status = save_artifact_text(project_name, artifact_key, text)
    active = ensure_active_project(project_name)
    return status, artifact_rows(active), readiness_report(active)


def _import_artifact_action(project_name: str, artifact_key: str, uploaded_path: str | None) -> tuple[str, list[list[str]], str, str]:
    status = import_artifact_file(project_name, artifact_key, uploaded_path)
    active = ensure_active_project(project_name)
    return status, artifact_rows(active), readiness_report(active), load_artifact_text(active, artifact_key)


def _convert_action(project_name: str) -> tuple[str, str, str]:
    status, preview = convert_project_inputs(project_name)
    return status, preview, readiness_report(project_name)


def _voice_import_action(project_name: str, uploaded_path: str | None) -> tuple[str, gr.Dropdown]:
    status = import_voice_file(project_name, uploaded_path)
    active = ensure_active_project(project_name)
    return status, gr.Dropdown(choices=voice_choices(active), value=None)


def _voice_select_action(project_name: str, voice_name: str) -> str:
    return select_active_voice(project_name, voice_name)


def _refresh_voice_choices(project_name: str) -> gr.Dropdown:
    active = ensure_active_project(project_name)
    return gr.Dropdown(choices=voice_choices(active), value=None)


def _load_chatterbox_action(project_name: str) -> tuple[str, float, float, float, float, int, str, str]:
    data = load_chatterbox_settings(project_name)
    return (
        data["base_url"],
        float(data["exaggeration"]),
        float(data["cfg_weight"]),
        float(data["temperature"]),
        float(data["pace"]),
        int(data["port"]),
        data["command"],
        data.get("model_variant", "500m"),
    )


def _save_chatterbox_action(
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
    return save_chatterbox_settings(project_name, base_url, int(port or 7861), command, model_variant, exaggeration, cfg_weight, temperature, pace)


def _start_mlx_action(model_path: str, port: int, project_name: str) -> tuple[str, str, str, list[list[str]]]:
    status = start_mlx_server(model_path, int(port or 8080))
    monitor, logs, outputs = monitor_snapshot(project_name)
    return status, monitor, logs, outputs


def _start_chatterbox_action(project_name: str, command: str, port: int) -> tuple[str, str, str, list[list[str]]]:
    status = start_chatterbox_service(project_name, command, int(port or 7861))
    monitor, logs, outputs = monitor_snapshot(project_name)
    return status, monitor, logs, outputs


def _stop_mlx_action(project_name: str) -> tuple[str, str, str, list[list[str]]]:
    status = stop_mlx_server()
    monitor, logs, outputs = monitor_snapshot(project_name)
    return status, monitor, logs, outputs


def _stop_chatterbox_action(project_name: str) -> tuple[str, str, str, list[list[str]]]:
    status = stop_chatterbox_service()
    monitor, logs, outputs = monitor_snapshot(project_name)
    return status, monitor, logs, outputs


def _start_pipeline_action(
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
) -> tuple[str, str, str, list[list[str]]]:
    status = start_pipeline_run(
        project_name,
        model_path,
        operator_model_path,
        int(chapter_start or 1),
        int(chapter_end or 1),
        bool(narrate),
        int(max_tokens or 900),
        float(temperature),
        float(top_p),
        int(word_count or 2200),
        float(narration_pace),
    )
    monitor, logs, outputs = monitor_snapshot(project_name)
    return status, monitor, logs, outputs


def _stop_pipeline_action(project_name: str) -> tuple[str, str, str, list[list[str]]]:
    status = stop_pipeline_run(project_name)
    monitor, logs, outputs = monitor_snapshot(project_name)
    return status, monitor, logs, outputs


def _reset_outputs_action(project_name: str, mode: str, chapter_start: int, chapter_end: int) -> tuple[str, str, str, list[list[str]]]:
    status = reset_run_outputs(project_name, mode, int(chapter_start or 1), int(chapter_end or 1))
    monitor, logs, outputs = monitor_snapshot(project_name)
    return status, monitor, logs, outputs


def _refresh_monitor_action(project_name: str) -> tuple[str, str, list[list[str]], str, list[list[str]], str, gr.Dropdown]:
    active = ensure_active_project(project_name)
    monitor, logs, outputs = monitor_snapshot(active)
    return monitor, logs, outputs, project_summary(active), artifact_rows(active), readiness_report(active), gr.Dropdown(choices=voice_choices(active), value=None)


def _refresh_runtime_panels(project_name: str) -> tuple[str, str, list[list[str]], str, list[list[str]], str, gr.Dropdown, str, str]:
    active = ensure_active_project(project_name)
    monitor, logs, outputs = monitor_snapshot(active)
    stamp = time.strftime("%H:%M:%S")
    return (
        monitor,
        logs,
        outputs,
        project_summary(active),
        artifact_rows(active),
        readiness_report(active),
        gr.Dropdown(choices=voice_choices(active), value=None),
        pipeline_elapsed_text(active),
        f"Last refresh: {stamp}",
    )


def _clear_logs_action(project_name: str) -> tuple[str, str, str, list[list[str]], str, list[list[str]], str, gr.Dropdown, str, str]:
    active = ensure_active_project(project_name)
    status = clear_dashboard_logs(active)
    monitor, logs, outputs, summary, artifacts, readiness, voices, elapsed, refresh_status = _refresh_runtime_panels(active)
    return status, monitor, logs, outputs, summary, artifacts, readiness, voices, elapsed, refresh_status


def _refresh_model_choices_action(
    current_writer_model: str,
    current_operator_model: str,
) -> tuple[gr.Dropdown, gr.Dropdown, str]:
    choices = labeled_model_choices(include_dense=False, include_gguf=True)
    values = [value for _, value in choices]

    writer_value = current_writer_model if current_writer_model in values else (values[0] if values else "")
    operator_values = [""] + values
    operator_value = current_operator_model if current_operator_model in operator_values else ""

    operator_choices = [("— None (regex-only gate) —", "")] + choices
    status = f"Refreshed model list: {len(choices)} entries"
    return (
        gr.Dropdown(choices=choices, value=writer_value),
        gr.Dropdown(choices=operator_choices, value=operator_value),
        status,
    )


def build_app() -> gr.Blocks:
    model_choices = labeled_model_choices(include_dense=False, include_gguf=True)
    default_model_value = model_choices[0][1] if model_choices else ""
    default_project = ensure_active_project(None)
    default_voice_choices = voice_choices(default_project)

    with gr.Blocks(title="Story Engine Studio") as demo:
        gr.Markdown("# Story Engine Studio")
        gr.Markdown(
            "UI-first orchestration shell for project setup, artifact readiness, conversion, voice and Chatterbox control, and pipeline launch monitoring."
        )

        active_project = gr.Dropdown(label="Active Project", choices=project_choices(), value=default_project, interactive=True)
        global_status = gr.Textbox(label="Action Status", interactive=False)

        with gr.Tabs():
            with gr.Tab("Project"):
                with gr.Row():
                    project_name = gr.Textbox(label="Project Name", value=default_project)
                    create_project_btn = gr.Button("Create Or Select Project")
                    reset_project_btn = gr.Button("Reset Project")
                project_summary_box = gr.Textbox(label="Project Summary", lines=8, interactive=False, value=project_summary(default_project))
                artifact_table = gr.Dataframe(
                    headers=["Key", "Artifact", "File", "Exists", "Non-Empty", "Bytes", "Modified", "Validation"],
                    value=artifact_rows(default_project),
                    interactive=False,
                    wrap=True,
                )
                readiness_box = gr.Textbox(label="Readiness", lines=10, interactive=False, value=readiness_report(default_project))

            with gr.Tab("Artifacts"):
                with gr.Row():
                    artifact_key = gr.Dropdown(
                        label="Artifact Slot",
                        choices=[(ARTIFACT_LABELS[key], key) for key in ARTIFACT_KEYS],
                        value="dna",
                    )
                    load_artifact_btn = gr.Button("Load Artifact")
                    save_artifact_btn = gr.Button("Save Artifact")
                artifact_upload = gr.File(label="Upload Artifact File", type="filepath")
                import_artifact_btn = gr.Button("Import Uploaded File")
                artifact_text = gr.Textbox(label="Artifact Text", lines=22)
                gr.Markdown("---")
                gr.Markdown(
                    "### Generate Consistency Checklist\n"
                    "Uses the **Writer model** selected in the Launch tab. "
                    "Requires DNA, Bible, and Blueprint to be converted first (Conversion tab)."
                )
                gen_consistency_btn = gr.Button("Generate Consistency Checklist", variant="secondary")

            with gr.Tab("Conversion"):
                convert_btn = gr.Button("Convert Project Inputs To JSON")
                conversion_status = gr.Textbox(label="Conversion Status", interactive=False)
                conversion_preview = gr.Textbox(label="Generated JSON Preview", lines=22, interactive=False)

            with gr.Tab("Voice And Chatterbox"):
                with gr.Row():
                    voice_upload = gr.File(label="Upload Voice", type="filepath")
                    import_voice_btn = gr.Button("Import Voice")
                with gr.Row():
                    voice_dropdown = gr.Dropdown(label="Project Voices", choices=default_voice_choices, value=None)
                    refresh_voices_btn = gr.Button("Refresh Voices")
                    select_voice_btn = gr.Button("Set Active Voice")
                    validate_voice_btn = gr.Button("Validate Voice")
                voice_status = gr.Textbox(label="Voice Status", lines=8, interactive=False)
                gr.Markdown("## Chatterbox")
                with gr.Row():
                    chatterbox_base_url = gr.Textbox(label="Base URL", value=load_chatterbox_settings(default_project)["base_url"])
                    chatterbox_port = gr.Number(label="Port", value=load_chatterbox_settings(default_project)["port"], precision=0)
                    chatterbox_model_variant = gr.Dropdown(
                        label="Chatterbox Model Variant",
                        choices=["500m", "turbo"],
                        value=load_chatterbox_settings(default_project).get("model_variant", "500m"),
                        allow_custom_value=False,
                    )
                chatterbox_command = gr.Textbox(
                    label="Start Command",
                    placeholder="e.g. python /path/to/chatterbox/app.py --port 7861",
                    info="Shell command to launch your Chatterbox Gradio app. Runs from the repo root. "
                         "Tip: clone the Chatterbox repo and run its app.py.",
                    value=load_chatterbox_settings(default_project).get("command", "python app.py --port 7861"),
                )
                with gr.Row():
                    chatterbox_exaggeration = gr.Slider(label="Exaggeration", minimum=0.0, maximum=1.5, value=load_chatterbox_settings(default_project)["exaggeration"], step=0.01)
                    chatterbox_cfg = gr.Slider(label="CFG Weight", minimum=0.0, maximum=2.0, value=load_chatterbox_settings(default_project)["cfg_weight"], step=0.01)
                    chatterbox_temperature = gr.Slider(label="Temperature", minimum=0.0, maximum=1.5, value=load_chatterbox_settings(default_project)["temperature"], step=0.01)
                    chatterbox_pace = gr.Slider(label="Narration Pace", minimum=0.5, maximum=2.0, value=load_chatterbox_settings(default_project)["pace"], step=0.05)
                with gr.Row():
                    save_chatterbox_btn = gr.Button("Save Chatterbox Settings")
                    start_chatterbox_btn = gr.Button("Start Chatterbox")
                    stop_chatterbox_btn = gr.Button("Stop Chatterbox")
                chatterbox_status = gr.Textbox(label="Chatterbox Status", interactive=False)

            with gr.Tab("Launch"):
                gr.Markdown("### Models")
                gr.Markdown(
                    "Ternary-first model lane: choose 1.58-bit candidates for this pipeline. "
                    "GGUF options stay visible for planning but are blocked from MLX execution."
                )
                with gr.Row():
                    mlx_model = gr.Dropdown(
                        label="Writer Model",
                        choices=model_choices,
                        value=default_model_value,
                        allow_custom_value=False,
                    )
                    mlx_port = gr.Number(label="MLX Port", value=8080, precision=0)
                with gr.Row():
                    operator_model = gr.Dropdown(
                        label="Operator Model (quality + consistency)",
                        choices=[("— None (regex-only gate) —", "")] + model_choices,
                        value="",
                        allow_custom_value=False,
                        info="Smaller/faster model for LLM-based quality and consistency checks. Leave unset to use regex-only evaluation.",
                    )
                    download_model_btn = gr.Button("Download Selected Model", variant="secondary")
                    refresh_models_btn = gr.Button("Refresh Model List", variant="secondary")
                download_status = gr.Textbox(label="Download Status", interactive=False, lines=3)
                with gr.Row():
                    start_mlx_btn = gr.Button("Start MLX Server")
                    stop_mlx_btn = gr.Button("Stop MLX Server")
                gr.Markdown("### Run")
                with gr.Row():
                    chapter_start = gr.Number(label="Chapter Start", value=1, precision=0)
                    chapter_end = gr.Number(label="Chapter End", value=1, precision=0)
                    narrate = gr.Checkbox(label="Narrate", value=True)
                with gr.Row():
                    max_tokens = gr.Number(label="Max Tokens", value=900, precision=0)
                    word_count = gr.Number(label="Target Word Count", value=2200, precision=0)
                    runtime_temperature = gr.Slider(label="Generation Temperature", minimum=0.0, maximum=1.5, value=0.7, step=0.01)
                    runtime_top_p = gr.Slider(label="Top P", minimum=0.1, maximum=1.0, value=0.92, step=0.01)
                with gr.Row():
                    start_pipeline_btn = gr.Button("Start Pipeline")
                    stop_pipeline_btn = gr.Button("Stop Pipeline")
                with gr.Row():
                    reset_single_btn = gr.Button("Reset Single Chapter")
                    reset_range_btn = gr.Button("Reset Chapter Range")
                    reset_all_btn = gr.Button("Reset Whole Run")
                with gr.Row():
                    refresh_monitor_btn = gr.Button("Refresh Monitor")
                    clear_logs_btn = gr.Button("Clear Logs", variant="secondary")
                with gr.Row():
                    auto_refresh_enabled = gr.Checkbox(label="Auto Refresh", value=True)
                    auto_refresh_seconds = gr.Slider(label="Refresh Every (sec)", minimum=2, maximum=10, value=3, step=1)
                    elapsed_timer = gr.Textbox(label="Pipeline Elapsed", value=pipeline_elapsed_text(default_project), interactive=False)
                refresh_status = gr.Textbox(label="Refresh Status", value="Auto refresh enabled", interactive=False)
                monitor_status = gr.Textbox(label="Monitor", lines=10, interactive=False)
                log_box = gr.Textbox(label="Live Logs", lines=18, interactive=False)
                outputs_table = gr.Dataframe(
                    headers=["File", "Type", "Bytes", "Modified"],
                    value=monitor_snapshot(default_project)[2],
                    interactive=False,
                    wrap=True,
                )
                refresh_timer = gr.Timer(value=3, active=True)

        create_project_btn.click(
            _create_project_action,
            inputs=[project_name],
            outputs=[global_status, project_summary_box, artifact_table, readiness_box, active_project, voice_dropdown],
        )
        reset_project_btn.click(
            _reset_project_action,
            inputs=[active_project],
            outputs=[global_status, project_summary_box, artifact_table, readiness_box, active_project, voice_dropdown],
        )

        load_artifact_btn.click(_load_artifact_action, inputs=[active_project, artifact_key], outputs=[artifact_text])
        save_artifact_btn.click(
            _save_artifact_action,
            inputs=[active_project, artifact_key, artifact_text],
            outputs=[global_status, artifact_table, readiness_box],
        )
        import_artifact_btn.click(
            _import_artifact_action,
            inputs=[active_project, artifact_key, artifact_upload],
            outputs=[global_status, artifact_table, readiness_box, artifact_text],
        )

        gen_consistency_btn.click(
            generate_consistency_checklist,
            inputs=[active_project, mlx_model],
            outputs=[global_status, artifact_table, readiness_box],
        )

        convert_btn.click(
            _convert_action,
            inputs=[active_project],
            outputs=[conversion_status, conversion_preview, readiness_box],
        )

        import_voice_btn.click(_voice_import_action, inputs=[active_project, voice_upload], outputs=[voice_status, voice_dropdown])
        refresh_voices_btn.click(_refresh_voice_choices, inputs=[active_project], outputs=[voice_dropdown])
        select_voice_btn.click(_voice_select_action, inputs=[active_project, voice_dropdown], outputs=[voice_status])
        validate_voice_btn.click(validate_voice_file, inputs=[active_project, voice_dropdown], outputs=[voice_status])
        save_chatterbox_btn.click(
            _save_chatterbox_action,
            inputs=[active_project, chatterbox_base_url, chatterbox_port, chatterbox_command, chatterbox_model_variant, chatterbox_exaggeration, chatterbox_cfg, chatterbox_temperature, chatterbox_pace],
            outputs=[chatterbox_status],
        )
        start_chatterbox_btn.click(
            _start_chatterbox_action,
            inputs=[active_project, chatterbox_command, chatterbox_port],
            outputs=[chatterbox_status, monitor_status, log_box, outputs_table],
        )
        stop_chatterbox_btn.click(
            _stop_chatterbox_action,
            inputs=[active_project],
            outputs=[chatterbox_status, monitor_status, log_box, outputs_table],
        )

        start_mlx_btn.click(
            _start_mlx_action,
            inputs=[mlx_model, mlx_port, active_project],
            outputs=[global_status, monitor_status, log_box, outputs_table],
        )
        stop_mlx_btn.click(
            _stop_mlx_action,
            inputs=[active_project],
            outputs=[global_status, monitor_status, log_box, outputs_table],
        )
        start_pipeline_btn.click(
            _start_pipeline_action,
            inputs=[active_project, mlx_model, operator_model, chapter_start, chapter_end, narrate, max_tokens, runtime_temperature, runtime_top_p, word_count, chatterbox_pace],
            outputs=[global_status, monitor_status, log_box, outputs_table],
        )
        start_pipeline_btn.click(
            _refresh_runtime_panels,
            inputs=[active_project],
            outputs=[monitor_status, log_box, outputs_table, project_summary_box, artifact_table, readiness_box, voice_dropdown, elapsed_timer, refresh_status],
        )
        stop_pipeline_btn.click(
            _stop_pipeline_action,
            inputs=[active_project],
            outputs=[global_status, monitor_status, log_box, outputs_table],
        )
        stop_pipeline_btn.click(
            _refresh_runtime_panels,
            inputs=[active_project],
            outputs=[monitor_status, log_box, outputs_table, project_summary_box, artifact_table, readiness_box, voice_dropdown, elapsed_timer, refresh_status],
        )
        reset_single_btn.click(
            lambda project_name, chapter: _reset_outputs_action(project_name, "single", chapter, chapter),
            inputs=[active_project, chapter_start],
            outputs=[global_status, monitor_status, log_box, outputs_table],
        )
        reset_range_btn.click(
            lambda project_name, start, end: _reset_outputs_action(project_name, "range", start, end),
            inputs=[active_project, chapter_start, chapter_end],
            outputs=[global_status, monitor_status, log_box, outputs_table],
        )
        reset_all_btn.click(
            lambda project_name: _reset_outputs_action(project_name, "all", 1, 1),
            inputs=[active_project],
            outputs=[global_status, monitor_status, log_box, outputs_table],
        )
        refresh_monitor_btn.click(
            _refresh_runtime_panels,
            inputs=[active_project],
            outputs=[monitor_status, log_box, outputs_table, project_summary_box, artifact_table, readiness_box, voice_dropdown, elapsed_timer, refresh_status],
        )

        clear_logs_btn.click(
            _clear_logs_action,
            inputs=[active_project],
            outputs=[global_status, monitor_status, log_box, outputs_table, project_summary_box, artifact_table, readiness_box, voice_dropdown, elapsed_timer, refresh_status],
        )

        auto_refresh_enabled.change(
            lambda enabled, interval: (gr.Timer(value=int(interval), active=bool(enabled)), f"Auto refresh {'enabled' if enabled else 'disabled'}"),
            inputs=[auto_refresh_enabled, auto_refresh_seconds],
            outputs=[refresh_timer, refresh_status],
        )

        auto_refresh_seconds.change(
            lambda enabled, interval: (gr.Timer(value=int(interval), active=bool(enabled)), f"Refresh interval set to {int(interval)}s"),
            inputs=[auto_refresh_enabled, auto_refresh_seconds],
            outputs=[refresh_timer, refresh_status],
        )

        refresh_timer.tick(
            _refresh_runtime_panels,
            inputs=[active_project],
            outputs=[monitor_status, log_box, outputs_table, project_summary_box, artifact_table, readiness_box, voice_dropdown, elapsed_timer, refresh_status],
        )

        download_model_btn.click(
            trigger_model_download,
            inputs=[mlx_model],
            outputs=[download_status],
        )

        refresh_models_btn.click(
            _refresh_model_choices_action,
            inputs=[mlx_model, operator_model],
            outputs=[mlx_model, operator_model, download_status],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    host = os.getenv("STUDIO_HOST", "127.0.0.1")
    port = int(os.getenv("STUDIO_PORT", "7860"))
    app.launch(server_name=host, server_port=port)
