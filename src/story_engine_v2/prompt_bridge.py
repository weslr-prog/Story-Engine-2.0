"""Phase F: Prompt execution bridge for Story Engine v2.

Connects ingested Phase 4 writing prompts to generation, then applies
post-generation quality checks before downstream assembly.
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional

from .data_models import StoryDocumentSet, WritingPromptModel
from .runtime_state import RunStateStore


@dataclass
class QualityGateResult:
    """Result of post-generation quality gate checks."""

    passed: bool
    checks: Dict[str, bool]
    failures: List[str] = field(default_factory=list)


@dataclass
class PromptExecutionResult:
    """Execution result for one chapter prompt."""

    chapter_number: int
    prompt_text: str
    generated_text: str
    quality_gate: QualityGateResult


class PromptExecutionBridge:
    """Executes Phase 4 prompts and enforces mandatory scene quality gates."""

    # Anti-meta and anti-prompt-echo leakage patterns from Story Engine v2.
    FORBIDDEN_META_TERMS = ("author", "reader", "prompt", "instruction", "system")
    FORBIDDEN_PROMPT_ECHO = (
        "what maya didn't know was",
        "little did she realize",
        "[scene:",
        "[story memory]",
        "[previous scene ending]",
        "[current scene begins]",
        "[current scene continues]",
        "[previous scene begins]",
        "[act i]",
        "[end of scene]",
        "[cut to:",
        "location:",
        "required beats:",
        "narrative job:",
        "specific beats:",
        "incorporate the following",
        "contact:",
        "keywords:",
        "can you summarize the main characters",
    )
    FORBIDDEN_STRUCTURE_PATTERN = re.compile(
        r"\[(?:scene|story memory|previous scene ending|current scene|previous scene|act\s+[ivx]+|end of scene|cut to:)|^(?:location|required beats|narrative job|specific beats|incorporate the following|contact|keywords|date)\s*:",
        flags=re.IGNORECASE | re.MULTILINE,
    )

    def __init__(self, inference_client, state_store: Optional[RunStateStore] = None):
        self.inference_client = inference_client
        self.state_store = state_store

    def render_prompt(self, prompt: WritingPromptModel) -> str:
        """Render a prompt model into a generation-ready instruction block."""
        return prompt.format_for_writer_agent().strip()

    def run_chapter_prompt(
        self,
        prompt: WritingPromptModel,
        enforce_quality_gate: bool = True,
    ) -> PromptExecutionResult:
        """Generate prose for one chapter prompt and run quality gates."""
        rendered_prompt = self.render_prompt(prompt)
        generated_text = self.inference_client.generate(rendered_prompt)
        quality_gate = self._quality_gate(prompt, generated_text) if enforce_quality_gate else QualityGateResult(
            passed=True,
            checks={},
            failures=[],
        )

        return PromptExecutionResult(
            chapter_number=prompt.chapter_number,
            prompt_text=rendered_prompt,
            generated_text=generated_text,
            quality_gate=quality_gate,
        )

    def run_document_set(
        self,
        document_set: StoryDocumentSet,
        chapter_numbers: Optional[List[int]] = None,
        enforce_quality_gate: bool = True,
        resume: bool = True,
    ) -> List[PromptExecutionResult]:
        """Run prompt execution for selected chapters from a document set."""
        if chapter_numbers is None:
            chapter_numbers = sorted(document_set.phase_4_prompts.keys())

        already_completed = set()
        if resume and self.state_store is not None:
            already_completed = set(self.state_store.completed_chapters().keys())

        results: List[PromptExecutionResult] = []
        for chapter_number in chapter_numbers:
            if chapter_number in already_completed:
                continue
            prompt = document_set.phase_4_prompts.get(chapter_number)
            if prompt is None:
                raise KeyError(f"No Phase 4 prompt found for chapter {chapter_number}")
            result = self.run_chapter_prompt(prompt, enforce_quality_gate=enforce_quality_gate)
            if self.state_store is not None:
                self.state_store.mark_chapter_completed(
                    chapter_number=chapter_number,
                    generated_text=result.generated_text,
                )
            results.append(result)
        return results

    def _quality_gate(self, prompt: WritingPromptModel, generated_text: str) -> QualityGateResult:
        """Apply mandatory scene quality gate checks from Phase 4."""
        text_l = generated_text.lower()

        # Check 1: Required beats should be represented using keyword overlap.
        beat_keywords = [
            {token.lower() for token in beat.split() if token.isalpha() and len(token) >= 4}
            for beat in prompt.required_beats
        ]
        beat_hits = 0
        for keyword_set in beat_keywords:
            if not keyword_set:
                continue
            if any(keyword in text_l for keyword in keyword_set):
                beat_hits += 1
        required_beats_present = beat_hits >= max(1, min(2, len(beat_keywords)))

        # Check 2: No forbidden meta terms.
        no_meta_awareness_phrases = not any(term in text_l for term in self.FORBIDDEN_META_TERMS)

        # Check 3: No prompt echo leakage.
        no_prompt_echo_leakage = not any(phrase in text_l for phrase in self.FORBIDDEN_PROMPT_ECHO)
        no_structural_scaffold = self.FORBIDDEN_STRUCTURE_PATTERN.search(generated_text) is None
        no_prompt_echo_leakage = no_prompt_echo_leakage and no_structural_scaffold

        # Check 4: Ending should include consequence-style language.
        ending_window = " ".join(generated_text.strip().split()[-40:]).lower()
        consequence_markers = ("because", "therefore", "so that", "then", "as a result", "after")
        ending_consequence_driven = any(marker in ending_window for marker in consequence_markers)

        checks = {
            "required_beats_present": required_beats_present,
            "no_meta_awareness_phrases": no_meta_awareness_phrases,
            "no_prompt_echo_leakage": no_prompt_echo_leakage,
            "ending_consequence_driven": ending_consequence_driven,
        }
        failures = [name for name, ok in checks.items() if not ok]
        return QualityGateResult(
            passed=not failures,
            checks=checks,
            failures=failures,
        )

    # ── Scene-level generation ─────────────────────────────────────────────────

    def build_scene_system_prompt(
        self,
        bible: "StoryBibleModel",
        dna: "StoryDNAModel",
    ) -> str:
        """Build the system prompt shared across all scenes in one chapter.

        This prompt contains character voices and core story rules. When running
        SwiftLM with --turbo-kv, the KV cache for this prompt is reused after
        the first scene, so scenes 2–7 skip re-encoding the full system context.
        """
        from .data_models import StoryBibleModel, StoryDNAModel  # local to avoid circulars

        voices = "\n".join(
            f"  {lock.character_name}: {lock.voice_description}. "
            f"Tone: {lock.tone}. Speech: {lock.speech_patterns}"
            for lock in bible.character_voice_locks
        )
        style_lines: list[str] = []
        if bible.tone_and_style_rules:
            for category, items in bible.tone_and_style_rules.items():
                style_lines.extend(f"  [{category}] {item}" for item in items)
        style_block = ("\nSTYLE RULES:\n" + "\n".join(style_lines) + "\n") if style_lines else ""

        return (
            "You are a literary fiction writer producing a scene for a novel.\n\n"
            f"CORE STORY QUESTION: {dna.core_question}\n\n"
            "CHARACTER VOICES:\n"
            f"{voices}\n"
            f"{style_block}\n"
            "Rules: Write in close third person with internal monologue, sharp "
            "dialogue, and grounded sensory detail. Show — do not tell. Never break "
            "the fourth wall, reference the author, or echo these instructions."
        )

    def build_scene_user_prompt(
        self,
        scene: dict,
        palace_context: str = "",
        word_target: int = 400,
        prev_ending: str = "",
    ) -> str:
        """Build the per-scene user prompt with MemPalace context injected.

        *palace_context* is the raw output of PalaceManager.get_scene_context() —
        a formatted [STORY MEMORY] block, or empty string when MemPalace is
        unavailable.
        """
        parts: list[str] = []

        if palace_context:
            parts.append(palace_context)

        if prev_ending:
            parts.append(
                f"[PREVIOUS SCENE ENDING]\n{prev_ending}\n[/PREVIOUS SCENE ENDING]"
            )

        scene_name = scene.get("name", "Scene")
        location = scene.get("location", "")
        beats: list[str] = scene.get("beats", [])
        beat_lines = "\n".join(f"  - {b}" for b in beats) if beats else ""

        parts.append(f"[SCENE: {scene_name}]")
        if location:
            parts.append(f"LOCATION: {location}")
        if beat_lines:
            parts.append(f"REQUIRED BEATS:\n{beat_lines}")

        parts.append(
            f"\nWrite this scene as flowing literary prose. "
            f"Target approximately {word_target} words. "
            "End the scene on a natural consequence — tension earned, not manufactured. "
            "No chapter headings or scene labels in your output."
        )
        return "\n\n".join(parts)

    def run_scene_prompt(
        self,
        scene: dict,
        system_prompt: str,
        palace_context: str = "",
        word_target: int = 400,
        prev_ending: str = "",
    ) -> PromptExecutionResult:
        """Generate prose for one scene and return a PromptExecutionResult.

        Uses generate_chat() when the inference client supports it (SwiftLMClient),
        falling back to a concatenated prompt for MLXInferenceClient.
        """
        user_prompt = self.build_scene_user_prompt(
            scene, palace_context, word_target, prev_ending
        )
        if hasattr(self.inference_client, "generate_chat"):
            generated_text = self.inference_client.generate_chat(system_prompt, user_prompt)
        else:
            generated_text = self.inference_client.generate(
                f"{system_prompt}\n\n{user_prompt}"
            )
        return PromptExecutionResult(
            chapter_number=scene.get("chapter_number", 0),
            prompt_text=user_prompt,
            generated_text=generated_text,
            quality_gate=QualityGateResult(passed=True, checks={}, failures=[]),
        )
