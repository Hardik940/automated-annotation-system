"""Stage 4: Annotation state management, layout planning, and stroke-based handwriting."""

from .handwriting import HandwritingRenderer
from .planner import AnnotationPlanner, ScheduledAnnotation
from .state_manager import AnnotationStateManager

__all__ = [
    "AnnotationPlanner",
    "AnnotationStateManager",
    "HandwritingRenderer",
    "ScheduledAnnotation",
]
