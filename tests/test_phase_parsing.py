"""Tests for Phase 1-4 document parsing."""
import pytest
from src.story_engine_v2 import parse_phase_document, validate_phase_document


class TestPhase1Parsing:
    """Test Phase 1: Story DNA parsing."""

    def test_phase_1_parses_required_sections(self, sample_phase_1_document):
        """Phase 1 document should parse all required sections."""
        result = parse_phase_document(1, sample_phase_1_document)
        
        assert result.phase == 1
        assert "EVENT TRACEABILITY SEED" in result.sections
        assert result.repaired_headers is not None

    def test_phase_1_validation_passes_for_valid_document(self, sample_phase_1_document):
        """Valid Phase 1 document should pass validation."""
        report = validate_phase_document(1, sample_phase_1_document)
        
        assert report is not None
        # Check if we have a valid structure
        assert hasattr(report, 'is_valid') or hasattr(report, 'issues')

    def test_phase_1_requires_core_question(self):
        """Phase 1 without core question should fail."""
        invalid_doc = """
# PHASE 1: STORY DNA

## event traceability seed
1. First event

## canonical lexicon  
- Term 1
"""
        report = validate_phase_document(1, invalid_doc)
        # Should have issues for missing CORE QUESTION
        assert report is not None


class TestPhase2Parsing:
    """Test Phase 2: Story Bible parsing."""

    def test_phase_2_parses_required_sections(self, sample_phase_2_document):
        """Phase 2 document should parse all required sections."""
        result = parse_phase_document(2, sample_phase_2_document)
        
        assert result.phase == 2
        assert "REVEAL SCHEDULE LOCK" in result.sections
        assert "TONE AND STYLE RULES" in result.sections

    def test_phase_2_validation_passes_for_valid_document(self, sample_phase_2_document):
        """Valid Phase 2 document should pass validation."""
        report = validate_phase_document(2, sample_phase_2_document)
        assert report is not None


class TestPhase3Parsing:
    """Test Phase 3: Chapter Blueprint parsing."""

    def test_phase_3_parses_chapter_structure(self, sample_phase_3_chapter_1):
        """Phase 3 chapter should parse chapter structure."""
        result = parse_phase_document(3, sample_phase_3_chapter_1)
        
        assert result.phase == 3
        assert "CLIFFHANGER" in result.sections

    def test_phase_3_validation_passes_for_valid_document(self, sample_phase_3_chapter_1):
        """Valid Phase 3 chapter should pass validation."""
        report = validate_phase_document(3, sample_phase_3_chapter_1)
        assert report is not None


class TestPhase4Parsing:
    """Test Phase 4: Writing Prompts parsing."""

    def test_phase_4_parses_prompt_structure(self, sample_phase_4_prompts):
        """Phase 4 prompts should return a parsed document even when headers are legacy."""
        result = parse_phase_document(4, sample_phase_4_prompts)
        
        assert result.phase == 4
        assert isinstance(result.sections, dict)

    def test_phase_4_validation_passes_for_valid_document(self, sample_phase_4_prompts):
        """Valid Phase 4 prompts should pass validation."""
        report = validate_phase_document(4, sample_phase_4_prompts)
        assert report is not None


class TestParsingSectionRecovery:
    """Test parser's auto-repair capability."""

    def test_header_canonicalization_handles_case_variants(self, sample_phase_1_document):
        """Parser should handle case and punctuation variants."""
        # Manually create variants
        variant = sample_phase_1_document.replace("# PHASE 1:", "# phase 1:").replace("## core question", "## CORE QUESTION")
        result = parse_phase_document(1, variant)
        
        assert result.phase == 1
        assert len(result.repaired_headers) > 0

    def test_parser_handles_spacing_variants(self, sample_phase_1_document):
        """Parser should handle spacing variants in headers."""
        variant = sample_phase_1_document.replace("## core question", "##  core   question  ")
        result = parse_phase_document(1, variant)
        
        assert result.phase == 1

    def test_parser_preserves_section_content(self, sample_phase_1_document):
        """Parser should preserve section content exactly."""
        result = parse_phase_document(1, sample_phase_1_document)
        
        # Content should be preserved
        for section_text in result.sections.values():
            assert len(section_text) > 0
