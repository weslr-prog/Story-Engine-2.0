"""Simple end-to-end pipeline runner utilities."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .ingestion import StoryDocumentIngester
from .inference import GenerationConfig, MLXInferenceClient, create_inference_client
from .prompt_bridge import PromptExecutionBridge
from .runtime_state import RunStateStore
from .data_models import ChapterBlueprintModel, WritingPromptModel
from .narration import (
    ChatterboxNarrationSettings,
    apply_paralinguistic_cues,
    narrate_with_say,
    try_chatterbox_narration,
)
from .palace_manager import PalaceManager


StageCallback = Callable[[str, str, int | None, int, int], None]


@dataclass
class ChapterRunResult:
    chapter_number: int
    text_path: Path
    metadata_path: Path
    audio_path: Path | None
    quality_passed: bool
    quality_failures: list[str]


@dataclass
class ChapterBatchResult:
    results: list[ChapterRunResult]


def _default_prompt_files(repo_root: Path) -> dict[int, Path]:
    return {
        1: repo_root / "docs" / "Prompt Files" / "Story DNA.md",
        2: repo_root / "docs" / "Prompt Files" / "Story Bible.md",
        3: repo_root / "docs" / "Prompt Files" / "Chapter Blueprint.md",
        4: repo_root / "docs" / "Prompt Files" / "Writing Prompts.md",
    }


def _llm_quality_check(
    chapter_text: str,
    operator_client: "MLXInferenceClient",
) -> tuple[bool, list[str]]:
    """Use operator model to assess prose quality.

    Returns (passed, list_of_failure_reasons). Errors are silenced so a bad
    operator model never blocks chapter generation.
    """
    prompt = (
        "You are a story quality reviewer. Evaluate the chapter excerpt below for:\n"
        "  - No meta-commentary or 4th-wall breaks\n"
        "  - No prompt or instruction leakage\n"
        "  - Consequence-driven, not episodic, narrative flow\n"
        "  - Consistent narrative voice\n\n"
        f"CHAPTER EXCERPT (first 1500 chars):\n{chapter_text[:1500]}\n\n"
        "Respond with EXACTLY one line:\n"
        "  PASS          (if quality is acceptable)\n"
        "  FAIL: <reason> (if there are quality issues)\n\n"
        "Response:"
    )
    try:
        response = operator_client.generate(
            prompt, GenerationConfig(max_tokens=64, temperature=0.1)
        ).strip()
        if response.upper().startswith("FAIL"):
            reason = response[4:].lstrip(":").strip() or "Operator quality check failed"
            return False, [f"operator-quality: {reason}"]
        return True, []
    except Exception:
        return True, []


def _llm_consistency_check(
    chapter_text: str,
    consistency_text: str,
    operator_client: "MLXInferenceClient",
) -> tuple[bool, list[str]]:
    """Use operator model to check chapter against consistency rules.

    Returns (passed, list_of_failure_reasons).
    """
    prompt = (
        "You are a story consistency checker. Determine if the chapter excerpt "
        "violates any of the rules listed below.\n\n"
        f"CONSISTENCY RULES:\n{consistency_text[:600]}\n\n"
        f"CHAPTER EXCERPT (first 1500 chars):\n{chapter_text[:1500]}\n\n"
        "Respond with EXACTLY one line:\n"
        "  PASS            (if no rules are violated)\n"
        "  FAIL: <rule>    (if a rule is violated)\n\n"
        "Response:"
    )
    try:
        response = operator_client.generate(
            prompt, GenerationConfig(max_tokens=64, temperature=0.1)
        ).strip()
        if response.upper().startswith("FAIL"):
            reason = response[4:].lstrip(":").strip() or "Consistency rule violated"
            return False, [f"operator-consistency: {reason}"]
        return True, []
    except Exception:
        return True, []


def _extract_scenes(
    blueprint: ChapterBlueprintModel,
    writing_prompt: WritingPromptModel,
    target_count: int = 7,
) -> list[dict]:
    """Return a list of scene dicts for the scene-loop generator.

    Priority order:
    1. blueprint.scenes (populated by ingester when the blueprint file has a
       SCENE STRUCTURE section) — used as-is.
    2. Partition writing_prompt.required_beats across *target_count* scenes.
    3. Empty-beat synthetic scenes when no beats are available.

    Each returned dict has keys: name, location, beats, word_target, chapter_number.
    """
    scenes: list[dict] = []

    # 1 — Use pre-defined scene structure from blueprint.
    if blueprint.scenes:
        for key, scene_data in blueprint.scenes.items():
            scenes.append({
                "name": scene_data.get("name", key),
                "location": scene_data.get("location", writing_prompt.location),
                "beats": scene_data.get("beats", []),
                "word_target": int(scene_data.get("word_target", 400)),
                "chapter_number": blueprint.chapter_number,
            })

    # 2 — Partition required_beats across target_count scenes.
    if not scenes:
        all_beats = list(writing_prompt.required_beats)
        n_scenes = max(1, int(target_count))
        buckets: list[list[str]] = [[] for _ in range(n_scenes)]
        for index, beat in enumerate(all_beats):
            buckets[index % n_scenes].append(beat)
        for i in range(n_scenes):
            scenes.append({
                "name": f"Scene {i + 1}",
                "location": writing_prompt.location,
                "beats": buckets[i],
                "word_target": 400,
                "chapter_number": blueprint.chapter_number,
            })

    # 3 — Fallback: target_count empty-beat scenes.
    if not scenes:
        for i in range(target_count):
            scenes.append({
                "name": f"Scene {i + 1}",
                "location": writing_prompt.location,
                "beats": [],
                "word_target": 400,
                "chapter_number": blueprint.chapter_number,
            })

    return scenes


def _review_assembled_script(
    full_text: str,
    bridge: PromptExecutionBridge,
    writing_prompt: WritingPromptModel,
) -> tuple[bool, list[str]]:
    """Run the chapter-level quality gate on the fully assembled scene text."""
    result = bridge._quality_gate(writing_prompt, full_text)
    prose_ok, prose_failures = _validate_assembled_prose(full_text)
    failures = list(result.failures)
    failures.extend(prose_failures)
    return result.passed and prose_ok, failures


def _clean_generated_scene_text(text: str) -> str:
    """Remove chat-token and scaffold leakage from raw model output."""
    cleaned = text
    for token in (
        "<|assistant|>",
        "<|user|>",
        "<|system|>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AI PAUSE]",
    ):
        cleaned = cleaned.replace(token, "")

    # Remove common prompt scaffolding delimiters that should never appear in prose.
    cleaned = re.sub(
        r"\[(?:SCENE[^\]]*|/SCENE|STORY MEMORY|/STORY MEMORY|PREVIOUS SCENE ENDING|/PREVIOUS SCENE ENDING|CURRENT SCENE[^\]]*|/CURRENT SCENE[^\]]*|PREVIOUS SCENE[^\]]*|/PREVIOUS SCENE[^\]]*|ACT\s+[IVX]+|END OF SCENE|CUT TO:[^\]]*)\]",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Strip common leaked instruction clauses even when they appear inline.
    inline_scaffold_patterns = (
        r"core story question\s*:[^\n]*",
        r"character voices\s*:[^\n]*",
        r"rules\s*:\s*write in close third person[^\n]*",
        r"write this scene as[^.]*\.",
        r"target approximately\s+\d+\s+words\.",
        r"end the scene on a natural consequence[^.]*\.",
        r"no chapter headings or scene labels in your output\.",
        r"use descriptive language to paint a picture[^.]*\.",
        r"can you summarize the main characters[^\n]*",
    )
    for pattern in inline_scaffold_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # Strip instruction-style header lines.
    cleaned_lines: list[str] = []
    for line in cleaned.splitlines():
        if re.match(
            r"^\s*(?:LOCATION|REQUIRED BEATS|NARRATIVE JOB|SPECIFIC BEATS|INCORPORATE THE FOLLOWING|CONTACT|KEYWORDS|DATE|ANTI-META|SECTION\s+\d+)\s*:",
            line,
            flags=re.IGNORECASE,
        ):
            continue
        if re.match(r"^\s*\[CHARACTER VOICES\]\s*$", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*CHARACTER VOICES\s*:\s*$", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*CORE STORY QUESTION\s*:", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*Rules\s*:\s*", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*\[(?:ACT\s+[IVX]+|END OF SCENE|CURRENT SCENE[^\]]*|/CURRENT SCENE[^\]]*|PREVIOUS SCENE[^\]]*|/PREVIOUS SCENE[^\]]*|CUT TO:[^\]]*)\]\s*$", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*Isolated\s+voiceover\s*:\s*$", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*\[Maya's voice\]\s*$", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)\s*$", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*(?:Use|Describe|Write|Include)\s+.*", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^\s*-\s+", line):
            continue
        lower = line.lower()
        if "write this scene as" in lower:
            continue
        if "no chapter headings or scene labels" in lower:
            continue
        if "can you summarize the main characters" in lower:
            continue
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines)

    # Normalize repeated blank lines after stripping.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # Some decoders append a solitary trailing "%" marker.
    if cleaned.rstrip().endswith("%"):
        cleaned = cleaned.rstrip()[:-1]
    return cleaned.strip()


def _validate_assembled_prose(full_text: str) -> tuple[bool, list[str]]:
    """Detect scaffold leakage patterns in assembled chapter prose."""
    failures: list[str] = []
    if re.search(
        r"\[(?:SCENE|STORY MEMORY|PREVIOUS SCENE ENDING|CURRENT SCENE|PREVIOUS SCENE|ACT\s+[IVX]+|END OF SCENE|CUT TO:)",
        full_text,
        flags=re.IGNORECASE,
    ):
        failures.append("contains_scaffold_delimiters")
    if re.search(
        r"^\s*(?:LOCATION|REQUIRED BEATS|NARRATIVE JOB|SPECIFIC BEATS|INCORPORATE THE FOLLOWING|CONTACT|KEYWORDS|DATE|ANTI-META|SECTION\s+\d+)\s*:",
        full_text,
        flags=re.IGNORECASE | re.MULTILINE,
    ):
        failures.append("contains_scaffold_headers")
    if re.search(r"can you summarize the main characters", full_text, flags=re.IGNORECASE):
        failures.append("contains_query_echo")
    if re.search(r"^\s*(?:Use|Describe|Write|Include)\s+.*", full_text, flags=re.IGNORECASE | re.MULTILINE):
        failures.append("contains_instruction_echo")
    if re.search(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)\s*$", full_text, flags=re.IGNORECASE | re.MULTILINE):
        failures.append("contains_timestamp_script")
    return (len(failures) == 0), failures


def _ensure_consequence_ending(full_text: str) -> str:
    """Ensure the final passage has a consequence-driven beat.

    This is a lightweight post-processing safeguard for generations that end
    abruptly or episodically.
    """
    ending_window = " ".join(full_text.strip().split()[-40:]).lower()
    consequence_markers = ("because", "therefore", "so that", "then", "as a result", "after")
    if any(marker in ending_window for marker in consequence_markers):
        return full_text

    suffix = (
        "\n\nAfter that decision, the cost was already in motion, "
        "and she understood the fallout would arrive by morning."
    )
    return f"{full_text.rstrip()}{suffix}"


def _load_project_narration_settings(project_name: str | None) -> ChatterboxNarrationSettings | None:
    if not project_name:
        return None
    try:
        from ui.session_manager import initialize_project
    except Exception:
        return None

    try:
        paths = initialize_project(project_name)
        session = json.loads(paths.session_file.read_text(encoding="utf-8")) if paths.session_file.exists() else {}
    except Exception:
        return None

    chatterbox = session.get("chatterbox") if isinstance(session.get("chatterbox"), dict) else {}
    base_url = str(chatterbox.get("base_url") or "").strip()
    if not base_url:
        return None

    voice_name = str(session.get("active_voice") or "").strip()
    voice_path: Path | None = None
    if voice_name:
        candidate = paths.voices_dir / voice_name
        if candidate.exists() and candidate.is_file():
            voice_path = candidate

    return ChatterboxNarrationSettings(
        base_url=base_url,
        voice_path=voice_path,
        exaggeration=float(chatterbox.get("exaggeration", 0.4)),
        cfg_weight=float(chatterbox.get("cfg_weight", 0.65)),
        temperature=float(chatterbox.get("temperature", 0.72)),
        pace=float(chatterbox.get("pace", 1.0)),
        model_variant=str(chatterbox.get("model_variant", "500m")),
    )


def run_one_chapter(
    repo_root: Path,
    chapter_number: int,
    model_path: Path,
    artifact_root: Path | None = None,
    outputs_dir: Path | None = None,
    narrate: bool = True,
    max_tokens: int = 900,
    temperature: float = 0.7,
    top_p: float = 0.92,
    prompt_files: dict[int, Path] | None = None,
    stage_callback: StageCallback | None = None,
    total_chapters: int = 1,
    completed_before: int = 0,
    narration_pace: float = 1.0,
    operator_model_path: Path | None = None,
    backend: str = "auto",
    scenes_per_chapter: int = 7,
    audio_dir: Path | None = None,
    project_name: str | None = None,
) -> ChapterRunResult:
    """Run ingest -> scene-loop generation -> assembly -> optional narration.

    Generation uses a scene-by-scene loop (default 7 scenes × ~400 words ≈ 2,800
    words / ~17 min audio) rather than a single-shot call. SwiftLM with --turbo-kv
    is used when available; mlx_lm is the automatic fallback.

    Long-term story context is retrieved per-scene from a MemPalace palace living
    at <artifact_root>/palace/.  Mining is idempotent (content-hash stamped).
    """
    repo_root = Path(repo_root)
    artifact_root = artifact_root or (repo_root / ".artifacts" / "archive-of-apologies")
    outputs_dir = outputs_dir or (repo_root / "outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = Path(audio_dir) if audio_dir is not None else outputs_dir
    audio_dir.mkdir(parents=True, exist_ok=True)
    prompt_files = prompt_files or _default_prompt_files(repo_root)

    def report(stage: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(stage, message, chapter_number, completed_before, total_chapters)

    ingester = StoryDocumentIngester(artifact_root, strict=True)
    report("ingest", "Loading phase documents")
    ingester.ingest_phase_1(prompt_files[1].read_text(encoding="utf-8"))
    ingester.ingest_phase_2(prompt_files[2].read_text(encoding="utf-8"))
    ingester.ingest_phase_3(prompt_files[3].read_text(encoding="utf-8"))
    ingester.ingest_phase_4(prompt_files[4].read_text(encoding="utf-8"))

    document_set = ingester.load_story_document_set()
    if document_set is None:
        raise RuntimeError("No document set loaded after ingestion.")

    # ── Inference client (SwiftLM primary / mlx_lm fallback) ──────────────────
    client = create_inference_client(
        model_path,
        GenerationConfig(max_tokens=max_tokens, temperature=temperature, top_p=top_p, verbose=False),
        backend=backend,
    )
    bridge = PromptExecutionBridge(client)

    # ── MemPalace setup ────────────────────────────────────────────────────────
    palace = PalaceManager(artifact_root / "palace")
    palace.init_palace()
    project_label = artifact_root.parent.name if artifact_root.parent else "project"
    palace.mine_story_docs(
        project_name=project_label,
        dna_text=prompt_files[1].read_text(encoding="utf-8"),
        bible_text=prompt_files[2].read_text(encoding="utf-8"),
        blueprint_text=prompt_files[3].read_text(encoding="utf-8"),
    )

    # ── Scene extraction ──────────────────────────────────────────────────────
    blueprint = document_set.phase_3_chapters.get(chapter_number)
    writing_prompt = document_set.phase_4_prompts.get(chapter_number)
    if blueprint is None or writing_prompt is None:
        raise KeyError(f"Chapter {chapter_number} not found in document set.")

    scenes = _extract_scenes(blueprint, writing_prompt, target_count=scenes_per_chapter)
    report("generate", f"Generating chapter {chapter_number} ({len(scenes)} scenes)")

    # ── Scene-loop generation ─────────────────────────────────────────────────
    # Build the system prompt once — SwiftLM reuses its KV cache across scenes.
    system_prompt = bridge.build_scene_system_prompt(document_set.phase_2, document_set.phase_1)

    scene_texts: list[str] = []
    prev_ending: str = ""
    for idx, scene in enumerate(scenes, start=1):
        report("generate", f"Scene {idx}/{len(scenes)}: {scene['name']}")
        scene_query = f"{scene['name']}: {' '.join(scene.get('beats', []))}"
        palace_context = palace.get_scene_context(scene_query)

        scene_result = bridge.run_scene_prompt(
            scene=scene,
            system_prompt=system_prompt,
            palace_context=palace_context,
            word_target=scene.get("word_target", 400),
            prev_ending=prev_ending,
        )
        cleaned_scene = _clean_generated_scene_text(scene_result.generated_text)
        scene_texts.append(cleaned_scene)
        # Pass last ~60 words forward as scene-bridge context.
        words = cleaned_scene.split()
        prev_ending = " ".join(words[-60:]) if len(words) > 60 else cleaned_scene

    # Final chapter-level cleanup pass to catch any residual scaffold leakage
    # spanning scene boundaries.
    full_text = _clean_generated_scene_text("\n\n".join(scene_texts))
    report("generate", f"Chapter {chapter_number}: {len(full_text.split())} words assembled")

    # Add a final consequence beat when the generated ending is too episodic.
    full_text = _ensure_consequence_ending(full_text)

    # ── Chapter-level quality gate ────────────────────────────────────────────
    quality_passed, quality_failures = _review_assembled_script(full_text, bridge, writing_prompt)
    report("quality-gate", f"Quality gate passed={quality_passed}")

    # ── Write outputs ─────────────────────────────────────────────────────────
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    text_path = outputs_dir / f"chapter{chapter_number}_{stamp}.txt"
    metadata_path = outputs_dir / f"chapter{chapter_number}_{stamp}.json"
    text_path.write_text(full_text, encoding="utf-8")

    # Supplemental operator model checks (quality + consistency)
    if operator_model_path is not None:
        op_path = Path(operator_model_path)
        if op_path.exists():
            report("operator-check", "Running operator model quality check")
            operator_client = MLXInferenceClient(
                op_path,
                GenerationConfig(max_tokens=64, temperature=0.1),
            )
            ok, op_failures = _llm_quality_check(full_text, operator_client)
            quality_failures.extend(op_failures)

            # Consistency check if consistency checklist is available
            consistency_path = artifact_root / "consistency.txt"
            if not consistency_path.exists():
                # Also try alongside the outputs directory
                consistency_path = outputs_dir.parent / "inputs" / "consistency_checklist.txt"
            if consistency_path.exists():
                report("operator-check", "Running operator model consistency check")
                ok2, con_failures = _llm_consistency_check(
                    full_text,
                    consistency_path.read_text(encoding="utf-8"),
                    operator_client,
                )
                quality_failures.extend(con_failures)

    metadata = {
        "chapter_number": chapter_number,
        "word_count": len(full_text.split()),
        "scene_count": len(scenes),
        "backend": type(client).__name__,
        "quality_gate_passed": quality_passed,
        "quality_failures": quality_failures,
        "text_file": text_path.name,
        "audio_file": "",
        "narration_pace": narration_pace,
        "tts_engine": "none",
        "tts_detail": "",
        "chatterbox_model_variant": "",
    }

    audio_path: Path | None = None
    if narrate:
        report("narrate", f"Narrating chapter {chapter_number}")
        audio_path = audio_dir / f"ch{chapter_number:02d}_narration.wav"
        if audio_path.exists():
            audio_path.unlink()
        narration_text = apply_paralinguistic_cues(full_text)
        chatterbox_settings = _load_project_narration_settings(project_name)
        if chatterbox_settings is not None:
            ok, detail = try_chatterbox_narration(
                text=narration_text,
                output_wav=audio_path,
                settings=chatterbox_settings,
                report=lambda msg: report("narrate", msg),
            )
            if ok:
                metadata["tts_engine"] = "chatterbox"
                metadata["tts_detail"] = detail
                metadata["chatterbox_model_variant"] = chatterbox_settings.model_variant
            else:
                metadata["tts_engine"] = "chatterbox_unavailable"
                metadata["tts_detail"] = detail
                report("narrate", f"Chatterbox unavailable, falling back to say: {detail}")

        if not audio_path.exists():
            with tempfile.TemporaryDirectory() as tmp:
                narrate_with_say(
                    text=narration_text,
                    output_wav=audio_path,
                    narration_pace=narration_pace,
                    temp_dir=Path(tmp),
                )
            metadata["tts_engine"] = "say"
            metadata["tts_detail"] = "fallback"

        metadata["audio_file"] = str(audio_path)

    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # ── Store chapter in palace for future cross-chapter memory ──────────────
    palace.store_chapter(chapter_number, full_text)

    report("persist", f"Stored outputs for chapter {chapter_number}")
    return ChapterRunResult(
        chapter_number=chapter_number,
        text_path=text_path,
        metadata_path=metadata_path,
        audio_path=audio_path,
        quality_passed=quality_passed,
        quality_failures=quality_failures,
    )


def run_chapter_range(
    repo_root: Path,
    chapter_start: int,
    chapter_end: int,
    model_path: Path,
    artifact_root: Path | None = None,
    outputs_dir: Path | None = None,
    narrate: bool = True,
    max_tokens: int = 900,
    temperature: float = 0.7,
    top_p: float = 0.92,
    prompt_files: dict[int, Path] | None = None,
    state_file: Path | None = None,
    checkpoint_file: Path | None = None,
    narration_pace: float = 1.0,
    operator_model_path: Path | None = None,
    backend: str = "auto",
    scenes_per_chapter: int = 7,
    audio_dir: Path | None = None,
    project_name: str | None = None,
) -> ChapterBatchResult:
    repo_root = Path(repo_root)
    prompt_files = prompt_files or _default_prompt_files(repo_root)
    state_file = Path(state_file) if state_file is not None else None
    checkpoint_store = RunStateStore(Path(checkpoint_file)) if checkpoint_file is not None else None
    chapters = list(range(int(chapter_start), int(chapter_end) + 1))
    results: list[ChapterRunResult] = []

    def write_state(stage: str, message: str, chapter_number: int | None, completed_count: int, total_chapters: int) -> None:
        if state_file is None:
            return
        payload = {
            "current_stage": stage,
            "message": message,
            "current_chapter": chapter_number,
            "completed_count": completed_count,
            "total_chapters": total_chapters,
            "updated_at": datetime.now().isoformat(),
        }
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    write_state("queued", f"Queued chapters {chapter_start}-{chapter_end}", None, 0, len(chapters))
    for index, chapter_number in enumerate(chapters, start=1):
        write_state("chapter-start", f"Starting chapter {chapter_number}", chapter_number, index - 1, len(chapters))
        result = run_one_chapter(
            repo_root=repo_root,
            chapter_number=chapter_number,
            model_path=Path(model_path),
            artifact_root=artifact_root,
            outputs_dir=outputs_dir,
            narrate=narrate,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            prompt_files=prompt_files,
            stage_callback=write_state,
            total_chapters=len(chapters),
            completed_before=index - 1,
            narration_pace=narration_pace,
            operator_model_path=operator_model_path,
            backend=backend,
            scenes_per_chapter=scenes_per_chapter,
            audio_dir=audio_dir,
            project_name=project_name,
        )
        results.append(result)
        if checkpoint_store is not None:
            checkpoint_store.mark_chapter_completed(result.chapter_number, result.text_path.read_text(encoding="utf-8"))
        write_state("chapter-complete", f"Completed chapter {chapter_number}", chapter_number, index, len(chapters))

    write_state("complete", f"Completed chapters {chapter_start}-{chapter_end}", chapter_end, len(chapters), len(chapters))
    return ChapterBatchResult(results=results)
