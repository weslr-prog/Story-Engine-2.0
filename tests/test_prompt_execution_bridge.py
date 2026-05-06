"""Tests for Phase F prompt execution bridge."""

from pathlib import Path

from src.story_engine_v2.data_models import StoryDocumentSet, WritingPromptModel
from src.story_engine_v2.prompt_bridge import PromptExecutionBridge
from src.story_engine_v2.runtime_state import RunStateStore


class _FakeInferenceClient:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.prompts = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response_text


def _sample_prompt(chapter_number: int = 1) -> WritingPromptModel:
    return WritingPromptModel(
        chapter_number=chapter_number,
        location="Archive floor",
        time_context="Morning",
        required_beats=[
            "Maya flags the recording",
            "Sterling notices the log entry",
        ],
        quality_gates=["No meta-language", "Consequence-driven ending"],
        instructions="Write in close third person and keep momentum.",
    )


def test_prompt_bridge_runs_one_chapter_and_passes_quality_gate():
    response = (
        "Maya flags the recording, then closes the window when footsteps pass her cubicle. "
        "Sterling notices the log entry before lunch, and because the alert routes to Legal, "
        "she knows the meeting request will follow."
    )
    bridge = PromptExecutionBridge(_FakeInferenceClient(response))

    result = bridge.run_chapter_prompt(_sample_prompt())

    assert result.chapter_number == 1
    assert result.quality_gate.passed is True
    assert result.quality_gate.failures == []


def test_prompt_bridge_quality_gate_fails_on_meta_and_prompt_echo():
    response = (
        "What Maya didn't know was that the system would expose everything. "
        "The reader can see the prompt structure in this scene."
    )
    bridge = PromptExecutionBridge(_FakeInferenceClient(response))

    result = bridge.run_chapter_prompt(_sample_prompt())

    assert result.quality_gate.passed is False
    assert "no_meta_awareness_phrases" in result.quality_gate.failures
    assert "no_prompt_echo_leakage" in result.quality_gate.failures


def test_prompt_bridge_quality_gate_fails_on_scene_scaffold_leakage():
    response = (
        "[SCENE: Scene 1]\n"
        "LOCATION: Maya's cubicle\n"
        "REQUIRED BEATS: Maya opens the queue\n"
        "Maya breathes in and starts working."
    )
    bridge = PromptExecutionBridge(_FakeInferenceClient(response))

    result = bridge.run_chapter_prompt(_sample_prompt())

    assert result.quality_gate.passed is False
    assert "no_prompt_echo_leakage" in result.quality_gate.failures


def test_prompt_bridge_runs_selected_chapters_from_document_set():
    response = "Maya flags the recording, then Sterling notices it, and then the consequence lands."
    bridge = PromptExecutionBridge(_FakeInferenceClient(response))
    document_set = StoryDocumentSet()
    document_set.add_writing_prompt(_sample_prompt(chapter_number=1))
    document_set.add_writing_prompt(_sample_prompt(chapter_number=2))

    results = bridge.run_document_set(document_set, chapter_numbers=[2])

    assert len(results) == 1
    assert results[0].chapter_number == 2


def test_prompt_bridge_resume_skips_completed_chapters(tmp_path: Path):
    response = "Maya flags the recording, then Sterling notices it, and then the consequence lands."
    state_store = RunStateStore(tmp_path / "run_state.json")
    state_store.mark_chapter_completed(chapter_number=1, generated_text="existing output")
    client = _FakeInferenceClient(response)
    bridge = PromptExecutionBridge(client, state_store=state_store)

    document_set = StoryDocumentSet()
    document_set.add_writing_prompt(_sample_prompt(chapter_number=1))
    document_set.add_writing_prompt(_sample_prompt(chapter_number=2))

    results = bridge.run_document_set(document_set, chapter_numbers=[1, 2], resume=True)

    assert len(results) == 1
    assert results[0].chapter_number == 2
    assert len(client.prompts) == 1


def test_run_state_store_round_trip(tmp_path: Path):
    state_store = RunStateStore(tmp_path / "nested" / "run_state.json")
    state_store.mark_chapter_completed(chapter_number=3, generated_text="chapter text")

    loaded = state_store.load()

    assert loaded.completed_chapters[3] == "chapter text"
