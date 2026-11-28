"""Tracks visible whiteboard state, highlights, and correction history over time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from schemas import AnnotationInstruction


@dataclass
class AnnotationStateItem:
    instruction: AnnotationInstruction
    is_visible: bool = True
    is_crossed_out: bool = False
    replaced_by: Optional[str] = None


class AnnotationStateManager:
    """Maintains active annotations, temporary highlights, and correction history."""

    def __init__(self) -> None:
        self.items: Dict[str, AnnotationStateItem] = {}
        self.history: List[str] = []

    def apply(self, instruction: AnnotationInstruction) -> Optional[AnnotationInstruction]:
        """Apply an instruction to the board state.

        Returns an optional synthesized instruction (e.g., an auto cross-out
        when `action == 'update'` targets an already-visible annotation).
        """
        action = instruction.action
        self.history.append(instruction.id)

        if action in ("draw", "highlight"):
            self.items[instruction.id] = AnnotationStateItem(
                instruction=instruction,
                is_visible=True,
            )
            return None

        if action == "remove":
            target_id = instruction.target_annotation_id or instruction.target
            if target_id and target_id in self.items:
                self.items[target_id].is_visible = False
            return None

        if action == "cross_out":
            target_id = instruction.target_annotation_id or instruction.target
            if target_id and target_id in self.items:
                self.items[target_id].is_crossed_out = True
            self.items[instruction.id] = AnnotationStateItem(
                instruction=instruction,
                is_visible=True,
            )
            return None

        if action == "update":
            target_id = instruction.target_annotation_id or instruction.target
            synthesized_cross_out: Optional[AnnotationInstruction] = None
            if target_id and target_id in self.items and self.items[target_id].is_visible:
                self.items[target_id].is_crossed_out = True
                self.items[target_id].replaced_by = instruction.id
                synthesized_cross_out = AnnotationInstruction(
                    id=f"{instruction.id}_cross",
                    type="cross_out",
                    action="cross_out",
                    target=target_id,
                    target_annotation_id=target_id,
                    content="",
                    start_time=max(0.0, instruction.start_time - 0.25),
                    end_time=instruction.start_time,
                    color="red",
                    reason=f"Cross out superseded annotation {target_id}",
                )
            self.items[instruction.id] = AnnotationStateItem(
                instruction=instruction,
                is_visible=True,
            )
            return synthesized_cross_out

        return None

    def get_visible_ids(self) -> Set[str]:
        return {k for k, v in self.items.items() if v.is_visible}

    def get_crossed_out_ids(self) -> Set[str]:
        return {k for k, v in self.items.items() if v.is_crossed_out}

    def snapshot_summary(self) -> List[Dict[str, str]]:
        return [
            {
                "id": item.instruction.id,
                "type": item.instruction.type,
                "content": item.instruction.content,
                "visible": str(item.is_visible),
                "crossed_out": str(item.is_crossed_out),
            }
            for item in self.items.values()
        ]
