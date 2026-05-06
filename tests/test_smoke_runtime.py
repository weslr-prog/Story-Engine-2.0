"""Smoke tests for the minimal MLX runtime path."""

from pathlib import Path

import pytest

from src.story_engine_v2.data_models import StoryDocumentSet, WritingPromptModel
from src.story_engine_v2.inference import MLXInferenceClient
from src.story_engine_v2.smoke import StoryEngineSmokeRunner


class FakeInferenceClient:
    """Small fake client to validate prompt wiring without live inference."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "Generated prose about a throne room."


def _sample_prompt() -> WritingPromptModel:
    return WritingPromptModel(
        chapter_number=1,
        location="The throne room",
        time_context="Morning, shortly after sunrise",
        required_beats=["Queen finds the letter", "Queen hides the evidence"],
        quality_gates=["No meta-language", "End on a consequence-driven beat"],
        instructions="Write in close third person with concrete sensory detail.",
        notes="Mention the signet ring.",
    )


def test_smoke_runner_formats_and_generates():
    fake_client = FakeInferenceClient()
    runner = StoryEngineSmokeRunner(fake_client)

    result = runner.run_prompt(_sample_prompt())

    assert result.chapter_number == 1
    assert "CHAPTER 1 WRITING PROMPT" in result.formatted_prompt
    assert "Generated prose" in result.generated_text
    assert fake_client.prompts


def test_smoke_runner_uses_document_set_prompt():
    fake_client = FakeInferenceClient()
    runner = StoryEngineSmokeRunner(fake_client)
    document_set = StoryDocumentSet()
    document_set.add_writing_prompt(_sample_prompt())

    result = runner.run_document_set(document_set, 1)

    assert result.chapter_number == 1
    assert "Queen finds the letter" in result.formatted_prompt


@pytest.mark.live
def test_live_mlx_generation_with_local_model():
    model_path = Path("/Users/wes/Desktop/Story Engine 2.0/.models/tinier-llama-1b")
    if not model_path.exists():
        pytest.skip("Local TinyLlama model is not available")

    client = MLXInferenceClient(model_path)
    runner = StoryEngineSmokeRunner(client)
    result = runner.run_prompt(_sample_prompt())

    assert result.generated_text.strip()
    assert len(result.generated_text.split()) >= 3