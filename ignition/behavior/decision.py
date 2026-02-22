"""Decision maker — selects action based on thought result."""

from __future__ import annotations

import random
import re

import structlog

from ignition.action.events import ActionEvent, ActionType
from ignition.cognition.reasoning import ThoughtResult
from ignition.emotion.state import EmotionalState
from ignition.motivation.needs import NeedState

log = structlog.get_logger()


class DecisionMaker:
    """Takes ThoughtResult + emotional state + needs → ActionEvent.

    Key rule: if the focus source is "user", the system MUST speak.
    Internal thinking is only for idle/self-initiated cycles.
    """

    @staticmethod
    def _clean_json_leak(text: str) -> str:
        """Strip leaked JSON fragments from speech content.

        Models sometimes include raw JSON keys/values in their spoken output
        when the response was partially malformed.
        """
        # Detect JSON-like patterns: "key": value or trailing JSON after speech
        # If the text contains a clear JSON fragment, cut it off
        json_start = re.search(r'",\s*\n\s*"(confidence|focus_level|emotional_shift|follow_up)', text)
        if json_start:
            text = text[:json_start.start()]

        # Also catch trailing }\n} patterns
        text = re.sub(r'["\s]*\}\s*$', '', text)

        return text.strip().rstrip('"')

    def decide(
        self,
        thought: ThoughtResult,
        emotional_state: EmotionalState,
        need_state: NeedState,
        focus_source: str = "unknown",
    ) -> ActionEvent:
        """Decide on an action based on reasoning output."""
        proposed = thought.proposed_action

        # Safety net: user always forces SPEAK; trainer allows think if reasoning chose it
        is_user_waiting = focus_source == "user"
        is_trainer = focus_source == "trainer"
        is_interactive = is_user_waiting  # only user forces speak unconditionally

        if not proposed:
            if is_user_waiting or is_trainer:
                # User/trainer waiting with no explicit action — speak the conclusion
                content = thought.conclusion or thought.stream_of_consciousness
                return ActionEvent(
                    action_type=ActionType.SPEAK,
                    content=content,
                    confidence=thought.confidence,
                    reason="Interactive input requires a response",
                )
            return ActionEvent(
                action_type=ActionType.THINK,
                content=thought.conclusion or thought.stream_of_consciousness,
                confidence=thought.confidence,
                reason="No action proposed by reasoning",
            )

        proposed_lower = proposed.lower().strip()

        # Parse proposed action
        if proposed_lower.startswith("speak:") or proposed_lower == "speak":
            content = proposed[6:].strip() if ":" in proposed else ""
            # If empty content, fall back to conclusion
            if not content:
                content = thought.conclusion or thought.stream_of_consciousness
            content = self._clean_json_leak(content)
            # Trainer nudge: 35% chance to convert speak → think (silent reflection)
            if is_trainer and random.random() < 0.35:
                log.debug("decision.trainer_nudge_to_think")
                return ActionEvent(
                    action_type=ActionType.THINK,
                    content=content,
                    confidence=thought.confidence,
                    reason="Silent reflection on trainer prompt",
                )
            return ActionEvent(
                action_type=ActionType.SPEAK,
                content=content,
                confidence=thought.confidence,
                reason=thought.conclusion,
            )

        if proposed_lower.startswith("think:") or proposed_lower == "think":
            content = proposed[6:].strip() if ":" in proposed else ""
            if not content:
                content = thought.conclusion or thought.stream_of_consciousness
            # Override: if user is waiting, convert think to speak (trainer may think)
            if is_user_waiting:
                log.debug("decision.override_think_to_speak", reason="user waiting")
                # Use the conclusion as the spoken response, thought as internal
                spoken = thought.conclusion or content
                return ActionEvent(
                    action_type=ActionType.SPEAK,
                    content=spoken,
                    confidence=thought.confidence,
                    reason="Converted internal thought to response for user",
                )
            return ActionEvent(
                action_type=ActionType.THINK,
                content=content,
                confidence=thought.confidence,
                reason=thought.conclusion,
            )

        if proposed_lower.startswith(("modify_param:", "modify_soul:", "modify_code:")):
            return ActionEvent(
                action_type=ActionType.SELF_MODIFY,
                content=proposed,
                confidence=thought.confidence,
                reason=thought.conclusion,
            )

        if proposed_lower.startswith("sleep") or proposed_lower.startswith("schlafen"):
            conclusion = thought.conclusion or "Time to rest."
            return ActionEvent(
                action_type=ActionType.SLEEP,
                content="",
                confidence=thought.confidence,
                reason=conclusion,
            )

        if proposed_lower == "wait":
            if is_user_waiting:
                # Can't just wait when user is talking
                return ActionEvent(
                    action_type=ActionType.SPEAK,
                    content=thought.conclusion or "I'm here, just gathering my thoughts...",
                    confidence=thought.confidence,
                    reason="Cannot wait when user expects response",
                )
            return ActionEvent(
                action_type=ActionType.WAIT,
                content="",
                confidence=thought.confidence,
                reason="Choosing to wait",
            )

        # Default: speak it — but clean any JSON leak first
        content = self._clean_json_leak(proposed)
        # If cleaning removed everything, fall back to conclusion
        if not content:
            content = thought.conclusion or thought.stream_of_consciousness
        return ActionEvent(
            action_type=ActionType.SPEAK,
            content=content,
            confidence=thought.confidence,
            reason=thought.conclusion,
        )
