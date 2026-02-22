"""Tier 2 — Soul extension applier."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from ignition.autonomy.models import ModificationResult, ModificationTier, SoulModification, SoulModificationType

if TYPE_CHECKING:
    from ignition.core.loop import ConsciousnessLoop

log = structlog.get_logger()


def apply_soul(mod: SoulModification, loop: ConsciousnessLoop) -> ModificationResult:
    """Apply a soul modification to the loop. Returns result with rollback data."""
    mt = mod.modification_type
    p = mod.payload
    soul = loop.soul

    if soul is None:
        return ModificationResult(
            request_id="",
            success=False,
            message="No soul loaded",
            tier=ModificationTier.SOUL,
        )

    try:
        if mt == SoulModificationType.ADD_VALUE:
            from ignition.core.soul_loader import CoreValue
            new_value = CoreValue(
                name=p["name"],
                description=p.get("description", ""),
                weight=p.get("weight", 0.5),
            )
            # Check for duplicates
            existing_names = {v.name.lower() for v in soul.identity.core_values}
            if new_value.name.lower() in existing_names:
                return ModificationResult(
                    request_id="",
                    success=False,
                    message=f"Duplicate value: {new_value.name}",
                    tier=ModificationTier.SOUL,
                )
            soul.identity.core_values.append(new_value)
            log.info("tier2.add_value", name=new_value.name, weight=new_value.weight)
            return ModificationResult(
                request_id="",
                success=True,
                message=f"Added core value: {new_value.name}",
                tier=ModificationTier.SOUL,
                rollback_data={"type": "remove_value", "name": new_value.name},
            )

        elif mt == SoulModificationType.MODIFY_PERSONALITY:
            group = p["group"]
            trait = p["trait"]
            new_val = float(p["value"])
            trait_dict = getattr(soul.personality, group, None)
            if trait_dict is None or not isinstance(trait_dict, dict):
                return ModificationResult(
                    request_id="",
                    success=False,
                    message=f"Unknown personality group: {group}",
                    tier=ModificationTier.SOUL,
                )
            old_val = trait_dict.get(trait)
            trait_dict[trait] = new_val
            log.info(
                "tier2.modify_personality",
                group=group,
                trait=trait,
                old=old_val,
                new=new_val,
            )
            return ModificationResult(
                request_id="",
                success=True,
                message=f"Personality {group}.{trait}: {old_val} -> {new_val}",
                tier=ModificationTier.SOUL,
                rollback_data={
                    "type": "modify_personality",
                    "group": group,
                    "trait": trait,
                    "old_value": old_val,
                },
            )

        elif mt == SoulModificationType.ADD_ASSOCIATION:
            from ignition.core.soul_loader import EmotionalAssociation
            assoc = EmotionalAssociation(
                stimulus=p["stimulus"],
                emotion=p["emotion"],
                valence=p.get("valence", 0.0),
                arousal=p.get("arousal", 0.3),
                dominance=p.get("dominance", 0.5),
            )
            loop.emotional_associations.add(assoc)
            log.info("tier2.add_association", stimulus=assoc.stimulus, emotion=assoc.emotion)
            return ModificationResult(
                request_id="",
                success=True,
                message=f"Added association: '{assoc.stimulus}' -> {assoc.emotion}",
                tier=ModificationTier.SOUL,
                rollback_data={"type": "remove_association", "stimulus": assoc.stimulus},
            )

        elif mt == SoulModificationType.ADD_KNOWLEDGE:
            topic = p["topic"]
            fact = p["fact"]
            existing_topic = topic in loop.semantic_memory.topics
            loop.semantic_memory.add(topic, fact)
            log.info("tier2.add_knowledge", topic=topic, fact=fact[:60])
            return ModificationResult(
                request_id="",
                success=True,
                message=f"Added knowledge: [{topic}] {fact[:60]}...",
                tier=ModificationTier.SOUL,
                rollback_data={
                    "type": "remove_knowledge",
                    "topic": topic,
                    "fact": fact,
                    "was_new_topic": not existing_topic,
                },
            )

        elif mt == SoulModificationType.ADD_MEMORY:
            content = p.get("content", "")
            emotion = p.get("emotion", "neutral")
            importance = min(p.get("importance", 0.5), 0.7)  # enforce cap
            loop.episodic_memory.store(
                content=content,
                emotion=emotion,
                valence=p.get("valence", 0.0),
                arousal=p.get("arousal", 0.3),
                importance=importance,
            )
            log.info("tier2.add_memory", content=content[:60], importance=importance)
            return ModificationResult(
                request_id="",
                success=True,
                message=f"Stored self-memory: {content[:60]}...",
                tier=ModificationTier.SOUL,
            )

        elif mt == SoulModificationType.MODIFY_BASELINE:
            component = p["component"]
            new_val = float(p["value"])
            old_val = getattr(soul.emotions.baseline, component)

            # Clamp to valid range
            if component == "valence":
                new_val = max(-1.0, min(1.0, new_val))
            else:
                new_val = max(0.0, min(1.0, new_val))

            # Apply via model_copy to maintain Pydantic validation
            soul.emotions.baseline = soul.emotions.baseline.model_copy(
                update={component: new_val}
            )
            log.info(
                "tier2.modify_baseline",
                component=component,
                old=old_val,
                new=new_val,
            )
            return ModificationResult(
                request_id="",
                success=True,
                message=f"Baseline {component}: {old_val} -> {new_val}",
                tier=ModificationTier.SOUL,
                rollback_data={
                    "type": "modify_baseline",
                    "component": component,
                    "old_value": old_val,
                },
            )

        return ModificationResult(
            request_id="",
            success=False,
            message=f"Unknown soul modification type: {mt}",
            tier=ModificationTier.SOUL,
        )

    except Exception as e:
        log.error("tier2.apply_failed", type=mt, error=str(e))
        return ModificationResult(
            request_id="",
            success=False,
            message=f"Failed to apply {mt}: {e}",
            tier=ModificationTier.SOUL,
        )
