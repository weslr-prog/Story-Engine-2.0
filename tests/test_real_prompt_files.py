"""Regression tests using the real Prompt Files documents."""

from pathlib import Path
import tempfile

from src.story_engine_v2.ingestion import StoryDocumentIngester
from src.story_engine_v2.parser import parse_phase_document
from src.story_engine_v2.validator import validate_phase_document


PROMPT_FILES = {
    1: Path("docs/Prompt Files/Story DNA.md"),
    2: Path("docs/Prompt Files/Story Bible.md"),
    3: Path("docs/Prompt Files/Chapter Blueprint.md"),
    4: Path("docs/Prompt Files/Writing Prompts.md"),
}


def _read_phase(phase: int) -> str:
    path = PROMPT_FILES[phase]
    return path.read_text(encoding="utf-8")


class TestRealPromptFilesParsingValidation:
    """Ensure real phase documents remain parseable and valid."""

    def test_phase_1_real_document_parses_and_validates(self):
        text = _read_phase(1)
        parsed = parse_phase_document(1, text)
        report = validate_phase_document(1, text)

        assert len(parsed.sections) == 6
        assert report.valid is True

    def test_phase_2_real_document_parses_and_validates(self):
        text = _read_phase(2)
        parsed = parse_phase_document(2, text)
        report = validate_phase_document(2, text)

        assert len(parsed.sections) == 8
        assert report.valid is True

    def test_phase_3_real_document_parses_and_validates(self):
        text = _read_phase(3)
        parsed = parse_phase_document(3, text)
        report = validate_phase_document(3, text)

        assert len(parsed.sections) == 8
        assert report.valid is True

    def test_phase_4_real_document_parses_and_validates(self):
        text = _read_phase(4)
        parsed = parse_phase_document(4, text)
        report = validate_phase_document(4, text)

        assert len(parsed.sections) == 4
        assert report.valid is True


class TestRealPromptFilesOrderedIngestion:
    """Ensure full ordered ingestion works on real Prompt Files."""

    def test_ingest_phases_1_to_4_and_load_document_set(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ingester = StoryDocumentIngester(Path(tmpdir), strict=True)

            _, a1 = ingester.ingest_phase_1(_read_phase(1))
            _, a2 = ingester.ingest_phase_2(_read_phase(2))
            _, a3 = ingester.ingest_phase_3(_read_phase(3))
            _, a4 = ingester.ingest_phase_4(_read_phase(4))

            assert a1["phase"] == 1
            assert a2["phase"] == 2
            assert a3["phase"] == 3
            assert a4["phase"] == 4

            doc_set = ingester.load_story_document_set()
            assert doc_set is not None
            assert doc_set.phase_1 is not None
            assert doc_set.phase_2 is not None
            assert len(doc_set.phase_3_chapters) >= 1
            assert len(doc_set.phase_4_prompts) >= 1
            assert doc_set.is_complete() is True
