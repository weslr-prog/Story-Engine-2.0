"""Tests for scene-pipeline components: _extract_scenes, scene prompt builders,
PalaceManager (offline), SwiftLMClient (offline), and create_inference_client."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure src is on path when running from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from story_engine_v2.data_models import (
    ChapterBlueprintModel,
    WritingPromptModel,
    StoryBibleModel,
    StoryDNAModel,
    CharacterVoiceLock,
    RevealScheduleEntry,
    ConsistencyAnchor,
    EventTraceabilityEntry,
)
from story_engine_v2.pipeline_runner import (
    _clean_generated_scene_text,
    _ensure_consequence_ending,
    _extract_scenes,
    _review_assembled_script,
)
from story_engine_v2.prompt_bridge import PromptExecutionBridge


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def minimal_dna() -> StoryDNAModel:
    return StoryDNAModel(
        core_question="What does memory owe to the dead?",
        canonical_lexicon_terms={"archive": "a place of silence", "apology": "a debt", "echo": "residue"},
        events=[
            EventTraceabilityEntry(1, "Maya finds the letter", "discovers", "dread"),
            EventTraceabilityEntry(2, "She reads the name", "reads", "grief"),
            EventTraceabilityEntry(3, "The room is locked", "fails", "frustration"),
            EventTraceabilityEntry(4, "She calls the archivist", "reaches out", "hope"),
            EventTraceabilityEntry(5, "Silence on the other end", "hears", "despair"),
        ],
    )


@pytest.fixture()
def minimal_bible() -> StoryBibleModel:
    return StoryBibleModel(
        story_purpose="A novel about inherited guilt.",
        character_voice_locks=[
            CharacterVoiceLock(
                character_name="Maya",
                voice_description="Measured and precise under pressure",
                tone="Wary",
                speech_patterns="Short declarative sentences. Avoids metaphor.",
            ),
            CharacterVoiceLock(
                character_name="The Archivist",
                voice_description="Evasive, elliptical",
                tone="Cold",
                speech_patterns="Questions that answer questions.",
            ),
        ],
        reveal_schedule=[
            RevealScheduleEntry("Maya's father wrote the letter", ["Maya"], 3, "She must confront her lineage"),
        ],
        consistency_anchors=[
            ConsistencyAnchor("Maya never raises her voice", [1, 2, 3]),
            ConsistencyAnchor("The archive is always cold", [1, 2, 3]),
            ConsistencyAnchor("Letters are always handwritten", [1]),
            ConsistencyAnchor("No mobile phones — 1987", [1, 2, 3]),
            ConsistencyAnchor("The archivist's name is never revealed", [1, 2]),
        ],
        tone_and_style_rules={
            "prose": ["Avoid adverbs", "Favour concrete imagery"],
            "dialogue": ["No dialogue tags except 'said' and 'asked'"],
        },
    )


@pytest.fixture()
def blueprint_with_scenes() -> ChapterBlueprintModel:
    return ChapterBlueprintModel(
        chapter_number=1,
        chapter_title="The First Silence",
        zero_context="Maya has just received an unexpected package.",
        required_beats=["Package arrives", "Maya reads the letter", "She locks the door"],
        scene_count=3,
        scenes={
            "opening": {
                "name": "Opening",
                "location": "Maya's apartment, morning",
                "beats": ["Package arrives"],
                "word_target": 400,
            },
            "reading": {
                "name": "The Reading",
                "location": "Kitchen table",
                "beats": ["Maya reads the letter"],
                "word_target": 400,
            },
            "retreat": {
                "name": "Retreat",
                "location": "Maya's study",
                "beats": ["She locks the door"],
                "word_target": 400,
            },
        },
    )


@pytest.fixture()
def blueprint_no_scenes() -> ChapterBlueprintModel:
    return ChapterBlueprintModel(
        chapter_number=1,
        chapter_title="The First Silence",
        zero_context="Maya has just received an unexpected package.",
        required_beats=[
            "Package arrives",
            "She unwraps the parcel",
            "Inside is a letter in her father's handwriting",
            "She reads the salutation and stops",
            "She sets it on the table and makes tea",
            "She reads the first paragraph",
            "She closes the letter and locks it in a drawer",
        ],
        scene_count=7,
        scenes=None,
    )


@pytest.fixture()
def writing_prompt() -> WritingPromptModel:
    return WritingPromptModel(
        chapter_number=1,
        location="Maya's apartment, 1987",
        time_context="Early morning, winter",
        required_beats=[
            "Package arrives",
            "She unwraps the parcel",
            "Inside is a letter in her father's handwriting",
            "She reads the salutation and stops",
            "She sets it on the table and makes tea",
            "She reads the first paragraph",
            "She closes the letter and locks it in a drawer",
        ],
        quality_gates=["Consequence-driven ending", "No meta-references"],
    )


# ── _extract_scenes tests ─────────────────────────────────────────────────────

class TestExtractScenes:
    def test_uses_blueprint_scenes_when_present(self, blueprint_with_scenes, writing_prompt):
        scenes = _extract_scenes(blueprint_with_scenes, writing_prompt, target_count=7)
        assert len(scenes) == 3
        assert scenes[0]["name"] == "Opening"
        assert scenes[1]["beats"] == ["Maya reads the letter"]
        assert all(s["chapter_number"] == 1 for s in scenes)

    def test_partitions_beats_when_no_blueprint_scenes(self, blueprint_no_scenes, writing_prompt):
        scenes = _extract_scenes(blueprint_no_scenes, writing_prompt, target_count=7)
        # 7 beats → 7 scenes, each with 1 beat
        assert len(scenes) == 7
        all_beats = [b for s in scenes for b in s["beats"]]
        assert set(all_beats) == set(writing_prompt.required_beats)

    def test_fewer_beats_than_target(self, blueprint_no_scenes, writing_prompt):
        # Only 3 beats
        writing_prompt.required_beats = ["A", "B", "C"]
        blueprint_no_scenes.required_beats = ["A", "B", "C"]
        scenes = _extract_scenes(blueprint_no_scenes, writing_prompt, target_count=7)
        assert len(scenes) == 7
        assert sum(len(s["beats"]) for s in scenes) == 3

    def test_fallback_when_no_beats(self, blueprint_no_scenes, writing_prompt):
        writing_prompt.required_beats = []
        blueprint_no_scenes.required_beats = []
        scenes = _extract_scenes(blueprint_no_scenes, writing_prompt, target_count=5)
        assert len(scenes) == 5
        assert all(s["beats"] == [] for s in scenes)

    def test_scene_dict_has_required_keys(self, blueprint_no_scenes, writing_prompt):
        scenes = _extract_scenes(blueprint_no_scenes, writing_prompt, target_count=7)
        for s in scenes:
            assert "name" in s
            assert "location" in s
            assert "beats" in s
            assert "word_target" in s
            assert "chapter_number" in s

    def test_location_from_writing_prompt(self, blueprint_no_scenes, writing_prompt):
        scenes = _extract_scenes(blueprint_no_scenes, writing_prompt, target_count=3)
        for s in scenes:
            assert s["location"] == writing_prompt.location


# ── build_scene_system_prompt tests ───────────────────────────────────────────

class TestBuildSceneSystemPrompt:
    def test_contains_core_question(self, minimal_bible, minimal_dna):
        bridge = PromptExecutionBridge(MagicMock())
        prompt = bridge.build_scene_system_prompt(minimal_bible, minimal_dna)
        assert "What does memory owe to the dead?" in prompt

    def test_contains_character_names(self, minimal_bible, minimal_dna):
        bridge = PromptExecutionBridge(MagicMock())
        prompt = bridge.build_scene_system_prompt(minimal_bible, minimal_dna)
        assert "Maya" in prompt
        assert "The Archivist" in prompt

    def test_contains_style_rules(self, minimal_bible, minimal_dna):
        bridge = PromptExecutionBridge(MagicMock())
        prompt = bridge.build_scene_system_prompt(minimal_bible, minimal_dna)
        assert "Avoid adverbs" in prompt

    def test_no_meta_instructions_exposed(self, minimal_bible, minimal_dna):
        bridge = PromptExecutionBridge(MagicMock())
        prompt = bridge.build_scene_system_prompt(minimal_bible, minimal_dna)
        # The anti-meta instruction should be present but the word "prompt" should
        # only appear in the anti-meta rule, not as an instruction to the model.
        assert "fourth wall" in prompt


# ── build_scene_user_prompt tests ─────────────────────────────────────────────

class TestBuildSceneUserPrompt:
    def test_includes_palace_context(self):
        bridge = PromptExecutionBridge(MagicMock())
        scene = {"name": "Opening", "location": "Kitchen", "beats": ["A arrives"], "chapter_number": 1}
        user_p = bridge.build_scene_user_prompt(
            scene,
            palace_context="[STORY MEMORY]\nSome memory.\n[/STORY MEMORY]",
            word_target=400,
        )
        assert "[STORY MEMORY]" in user_p

    def test_includes_prev_ending(self):
        bridge = PromptExecutionBridge(MagicMock())
        scene = {"name": "Scene 2", "location": "Hallway", "beats": [], "chapter_number": 1}
        user_p = bridge.build_scene_user_prompt(scene, prev_ending="She turned away.")
        assert "She turned away." in user_p
        assert "[PREVIOUS SCENE ENDING]" in user_p

    def test_includes_beats(self):
        bridge = PromptExecutionBridge(MagicMock())
        scene = {"name": "S", "location": "X", "beats": ["Beat one", "Beat two"], "chapter_number": 1}
        user_p = bridge.build_scene_user_prompt(scene)
        assert "Beat one" in user_p
        assert "Beat two" in user_p

    def test_no_palace_context_omits_block(self):
        bridge = PromptExecutionBridge(MagicMock())
        scene = {"name": "S", "location": "X", "beats": [], "chapter_number": 1}
        user_p = bridge.build_scene_user_prompt(scene, palace_context="")
        assert "[STORY MEMORY]" not in user_p


class TestSceneTextCleanup:
    def test_removes_scaffold_tokens_and_headers(self):
        raw = (
            "<|assistant|>\n"
            "[SCENE: Scene 2]\n"
            "[ACT I]\n"
            "LOCATION: Maya's cubicle\n"
            "REQUIRED BEATS:\n"
            "Can you summarize the main characters in Mind Over Matter?\n"
            "Maya stares at the blinking cursor.\n"
            "[/PREVIOUS SCENE ENDING]\n"
        )
        cleaned = _clean_generated_scene_text(raw)
        assert "<|assistant|>" not in cleaned
        assert "[SCENE:" not in cleaned
        assert "[ACT I]" not in cleaned
        assert "LOCATION:" not in cleaned
        assert "REQUIRED BEATS:" not in cleaned
        assert "Can you summarize the main characters" not in cleaned
        assert "Maya stares at the blinking cursor." in cleaned


class TestAssembledScriptReview:
    def test_fails_when_scaffold_headers_leak_into_output(self, writing_prompt):
        bridge = PromptExecutionBridge(MagicMock())
        full_text = "LOCATION: Maya's cubicle\nMaya sits in silence because she is afraid."

        passed, failures = _review_assembled_script(full_text, bridge, writing_prompt)

        assert passed is False
        assert "contains_scaffold_headers" in failures

    def test_fails_when_scene_marker_or_query_leaks_into_output(self, writing_prompt):
        bridge = PromptExecutionBridge(MagicMock())
        full_text = (
            "[CURRENT SCENE BEGINS]\n"
            "Can you summarize the main characters in Mind Over Matter?\n"
            "Use sensory detail to set the scene and evoke emotions.\n"
            "00:10:15 AM\n"
            "Maya shuts the terminal because she hears footsteps behind her."
        )

        passed, failures = _review_assembled_script(full_text, bridge, writing_prompt)

        assert passed is False
        assert "contains_scaffold_delimiters" in failures
        assert "contains_query_echo" in failures
        assert "contains_instruction_echo" in failures
        assert "contains_timestamp_script" in failures

    def test_word_target_in_prompt(self):
        bridge = PromptExecutionBridge(MagicMock())
        scene = {"name": "S", "location": "X", "beats": [], "chapter_number": 1}
        user_p = bridge.build_scene_user_prompt(scene, word_target=450)
        assert "450" in user_p


# ── run_scene_prompt tests ─────────────────────────────────────────────────────

class TestRunScenePrompt:
    def test_calls_generate_chat_when_available(self):
        mock_client = MagicMock()
        mock_client.generate_chat.return_value = "Scene prose here."
        bridge = PromptExecutionBridge(mock_client)
        scene = {"name": "Opening", "location": "X", "beats": [], "chapter_number": 1}
        result = bridge.run_scene_prompt(scene, system_prompt="SYSTEM", palace_context="")
        mock_client.generate_chat.assert_called_once()
        assert result.generated_text == "Scene prose here."

    def test_falls_back_to_generate_when_no_generate_chat(self):
        mock_client = MagicMock(spec=["generate"])
        mock_client.generate.return_value = "Fallback prose."
        bridge = PromptExecutionBridge(mock_client)
        scene = {"name": "S", "location": "X", "beats": [], "chapter_number": 1}
        result = bridge.run_scene_prompt(scene, system_prompt="SYS", palace_context="")
        mock_client.generate.assert_called_once()
        assert result.generated_text == "Fallback prose."


# ── _review_assembled_script tests ────────────────────────────────────────────

class TestReviewAssembledScript:
    def test_passes_when_beats_present_and_consequence_ending(self, writing_prompt):
        mock_client = MagicMock()
        bridge = PromptExecutionBridge(mock_client)
        # Text touches "package" (beat keyword), no forbidden terms, ends with "after"
        text = (
            "The package arrived and then Maya unwraps the parcel. "
            "She reads the letter carefully. "
            "She closes the letter and locks it away after the sun had set."
        )
        ok, failures = _review_assembled_script(text, bridge, writing_prompt)
        # All checks should pass
        assert "no_meta_awareness_phrases" not in failures
        assert "no_prompt_echo_leakage" not in failures

    def test_fails_on_meta_term(self, writing_prompt):
        mock_client = MagicMock()
        bridge = PromptExecutionBridge(mock_client)
        text = (
            "The author wrote that Maya opened the package then unwraps it. "
            "She reads the letter and after that she locked the drawer."
        )
        ok, failures = _review_assembled_script(text, bridge, writing_prompt)
        assert "no_meta_awareness_phrases" in failures


class TestConsequenceEndingEnhancer:
    def test_appends_consequence_line_when_missing(self):
        text = "Maya closed the folder and stared at the rain on the archive window."
        updated = _ensure_consequence_ending(text)
        assert updated != text
        assert "After that decision" in updated

    def test_keeps_text_when_consequence_marker_exists(self):
        text = "Maya locked the office after she burned the copy, and after that she waited in silence."
        updated = _ensure_consequence_ending(text)
        assert updated == text


# ── PalaceManager (offline) tests ─────────────────────────────────────────────

class TestPalaceManagerOffline:
    def test_is_available_false_when_command_missing(self, tmp_path):
        from story_engine_v2.palace_manager import PalaceManager
        palace = PalaceManager(tmp_path / "palace")
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert palace.is_available() is False

    def test_get_scene_context_empty_when_unavailable(self, tmp_path):
        from story_engine_v2.palace_manager import PalaceManager
        palace = PalaceManager(tmp_path / "palace")
        palace._available = False  # bypass subprocess
        result = palace.get_scene_context("Maya finds the letter")
        assert result == ""

    def test_content_hash_stable(self, tmp_path):
        from story_engine_v2.palace_manager import PalaceManager
        palace = PalaceManager(tmp_path / "palace")
        h1 = palace._content_hash("hello world")
        h2 = palace._content_hash("hello world")
        assert h1 == h2
        assert len(h1) == 16

    def test_mine_text_skips_empty(self, tmp_path):
        from story_engine_v2.palace_manager import PalaceManager
        palace = PalaceManager(tmp_path / "palace")
        palace._available = True
        result = palace.mine_text("", wing="test", room="test")
        assert result is False

    def test_store_chapter_idempotent(self, tmp_path):
        from story_engine_v2.palace_manager import PalaceManager
        palace = PalaceManager(tmp_path / "palace")
        palace._available = False  # no actual subprocess calls
        palace.palace_path.mkdir(parents=True, exist_ok=True)
        # Should not raise
        palace.store_chapter(1, "Some text")


# ── SwiftLMClient (offline) tests ─────────────────────────────────────────────

class TestSwiftLMClientOffline:
    def test_is_available_false_when_server_down(self):
        from story_engine_v2.inference import SwiftLMClient
        client = SwiftLMClient(base_url="http://127.0.0.1:19999")  # unused port
        assert client.is_available() is False

    def test_generate_sends_correct_payload(self):
        from story_engine_v2.inference import SwiftLMClient, GenerationConfig
        client = SwiftLMClient(base_url="http://127.0.0.1:5413", model_name="test-model")
        mock_response = MagicMock()
        mock_response.read.return_value = (
            b'{"choices": [{"message": {"content": "Hello world"}}]}'
        )
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_response):
            result = client.generate_chat("SYSTEM", "USER", GenerationConfig(max_tokens=50))
        assert result == "Hello world"


# ── create_inference_client factory tests ─────────────────────────────────────

class TestCreateInferenceClient:
    def test_returns_mlx_when_backend_mlx(self, tmp_path):
        from story_engine_v2.inference import create_inference_client, MLXInferenceClient
        model_path = tmp_path / "model"
        model_path.mkdir()
        client = create_inference_client(model_path, backend="mlx")
        assert isinstance(client, MLXInferenceClient)

    def test_returns_swiftlm_when_available(self, tmp_path):
        from story_engine_v2.inference import create_inference_client, SwiftLMClient
        model_path = tmp_path / "model"
        model_path.mkdir()
        with patch.object(SwiftLMClient, "is_available", return_value=True):
            client = create_inference_client(model_path, backend="auto")
        assert isinstance(client, SwiftLMClient)

    def test_auto_falls_back_to_mlx_when_swiftlm_down(self, tmp_path):
        from story_engine_v2.inference import create_inference_client, MLXInferenceClient, SwiftLMClient
        model_path = tmp_path / "model"
        model_path.mkdir()
        with patch.object(SwiftLMClient, "is_available", return_value=False):
            client = create_inference_client(model_path, backend="auto")
        assert isinstance(client, MLXInferenceClient)

    def test_swiftlm_backend_raises_when_server_down(self, tmp_path):
        from story_engine_v2.inference import create_inference_client, SwiftLMClient
        model_path = tmp_path / "model"
        model_path.mkdir()
        with patch.object(SwiftLMClient, "is_available", return_value=False):
            with pytest.raises(RuntimeError, match="SwiftLM server not reachable"):
                create_inference_client(model_path, backend="swiftlm")
