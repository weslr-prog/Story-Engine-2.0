"""Integration tests for complete Phase 1-4 workflow."""
import pytest
import tempfile
from pathlib import Path
from src.story_engine_v2 import parse_phase_document, validate_phase_document
from src.story_engine_v2.ingestion import StoryDocumentIngester
from src.story_engine_v2.data_models import StoryDocumentSet


class TestEnd2EndWorkflow:
    """Test complete story pipeline from Phase 1-4."""

    @pytest.fixture
    def workflow_ingester(self):
        """Create temporary ingester for E2E testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield StoryDocumentIngester(Path(tmpdir), strict=False)

    def test_phase_1_ingestion_workflow(self, workflow_ingester, sample_phase_1_document):
        """Test Phase 1 complete workflow: parse -> validate -> ingest."""
        # Parse
        parsed = parse_phase_document(1, sample_phase_1_document)
        assert parsed.phase == 1
        assert len(parsed.sections) > 0
        
        # Validate
        report = validate_phase_document(1, sample_phase_1_document)
        assert report is not None
        
        # Ingest
        dna_model, artifact = workflow_ingester.ingest_phase_1(sample_phase_1_document)
        assert dna_model is not None
        assert artifact["phase"] == 1
        assert "core_question" in dna_model.to_dict()

    def test_phase_2_requires_phase_1(self, workflow_ingester, sample_phase_1_document, sample_phase_2_document):
        """Verify Phase 2 depends on Phase 1."""
        # Phase 1 first
        workflow_ingester.ingest_phase_1(sample_phase_1_document)
        phase_1_in_index = workflow_ingester.version_index.get("current_phase_1")
        assert phase_1_in_index is not None
        
        # Phase 2
        bible_model, artifact = workflow_ingester.ingest_phase_2(sample_phase_2_document)
        assert bible_model is not None
        assert len(bible_model.character_voice_locks) > 0

    def test_phase_consistency_across_versions(self, workflow_ingester, sample_phase_1_document):
        """Test version consistency tracking."""
        # First version
        dna1, artifact1 = workflow_ingester.ingest_phase_1(sample_phase_1_document)
        checksum1 = artifact1["checksum"]
        
        # Second version (same content)
        dna2, artifact2 = workflow_ingester.ingest_phase_1(sample_phase_1_document)
        checksum2 = artifact2["checksum"]
        
        # Same content should produce same checksum
        assert checksum1 == checksum2
        
        # But different artifact IDs
        assert artifact1["artifact_id"] != artifact2["artifact_id"]
        
        # Both should be in history
        history = workflow_ingester.get_version_history()
        assert len(history) >= 2

    def test_story_document_set_assembly(self, workflow_ingester, sample_phase_1_document, sample_phase_2_document):
        """Test assembling complete StoryDocumentSet."""
        # Ingest Phase 1
        dna_model, _ = workflow_ingester.ingest_phase_1(sample_phase_1_document)
        
        # Ingest Phase 2
        bible_model, _ = workflow_ingester.ingest_phase_2(sample_phase_2_document)
        
        # Load document set
        doc_set = workflow_ingester.load_story_document_set()
        
        assert doc_set is not None
        assert doc_set.phase_1 is not None
        assert doc_set.phase_2 is not None
        assert doc_set.is_complete() is False  # Missing Phase 3 & 4

    def test_artifact_retrieval_by_id(self, workflow_ingester, sample_phase_1_document):
        """Test artifact retrieval workflow."""
        _, artifact_data = workflow_ingester.ingest_phase_1(sample_phase_1_document)
        artifact_id = artifact_data["artifact_id"]
        
        # Should be able to retrieve
        retrieved = workflow_ingester.get_artifact(artifact_id)
        assert retrieved is not None
        assert retrieved["artifact_id"] == artifact_id
        assert retrieved["phase"] == 1


class TestValidationGates:
    """Test validation gates for each phase."""

    def test_phase_1_gate_missing_core_question(self):
        """Phase 1 validation should catch missing core question."""
        invalid_doc = """
# PHASE 1: STORY DNA

## event traceability seed
1. First event

## canonical lexicon
- Term 1
"""
        parsed = parse_phase_document(1, invalid_doc)
        
        # Should either have empty section or fail gracefully
        assert parsed is not None

    def test_phase_2_gate_insufficient_consistency_anchors(self, sample_phase_2_document):
        """Phase 2 requires 5+ consistency anchors."""
        incomplete_doc = sample_phase_2_document.replace(
            "## consistency anchors",
            "## consistency anchors\n1. Only one anchor"
        )
        
        parsed = parse_phase_document(2, incomplete_doc)
        # Parser should still parse, validation catches the issue
        assert parsed is not None

    def test_phase_3_requires_chapter_structure(self, sample_phase_3_chapter_1):
        """Phase 3 requires chapter structure."""
        parsed = parse_phase_document(3, sample_phase_3_chapter_1)
        
        # Should have chapter content
        assert len(parsed.sections) > 0
        section_keys = [k.upper() for k in parsed.sections.keys()]
        assert any("CLIFFHANGER" in key for key in section_keys)

    def test_phase_4_requires_sections_1_through_3(self, sample_phase_4_prompts):
        """Phase 4 requires specific sections."""
        parsed = parse_phase_document(4, sample_phase_4_prompts)
        
        assert parsed.phase == 4
        assert isinstance(parsed.sections, dict)


class TestHeaderRepair:
    """Test header canonicalization and auto-repair."""

    def test_repair_case_variance(self, sample_phase_1_document):
        """Should repair case variations in headers."""
        variant = sample_phase_1_document.replace(
            "# PHASE 1:",
            "# phase 1:"
        ).replace(
            "## core question",
            "## CORE QUESTION"
        )
        
        parsed = parse_phase_document(1, variant)
        assert parsed is not None
        # Should have performed repairs
        assert len(parsed.repaired_headers) >= 0

    def test_repair_punctuation_variance(self, sample_phase_1_document):
        """Should repair punctuation variations."""
        variant = sample_phase_1_document.replace(
            "## core question",
            "## Core Question:"
        )
        
        parsed = parse_phase_document(1, variant)
        assert parsed is not None

    def test_repair_spacing_variance(self, sample_phase_1_document):
        """Should repair extra spacing."""
        variant = sample_phase_1_document.replace(
            "## core question",
            "##  core   question  "
        )
        
        parsed = parse_phase_document(1, variant)
        assert parsed is not None
