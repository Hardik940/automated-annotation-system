"""Pydantic data models shared across all five pipeline stages."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class BoundingBox(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def area(self) -> int:
        return self.width * self.height


class OCRTextElement(BaseModel):
    id: str
    text: str
    bbox: BoundingBox
    element_type: Literal["text", "number", "formula", "label"] = "text"
    numeric_value: Optional[float] = None
    unit: Optional[str] = None


class DiagramRegion(BaseModel):
    id: str
    bbox: BoundingBox
    description: str = "Visual diagram or figure"


class ImageAnalysisResult(BaseModel):
    image_path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    full_text: str
    elements: List[OCRTextElement] = Field(default_factory=list)
    numbers: List[OCRTextElement] = Field(default_factory=list)
    formulas: List[OCRTextElement] = Field(default_factory=list)
    diagrams: List[DiagramRegion] = Field(default_factory=list)
    blank_regions: List[BoundingBox] = Field(default_factory=list)
    question_region: Optional[BoundingBox] = None


class WordTimestamp(BaseModel):
    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    punctuated_word: Optional[str] = None

    @field_validator("end")
    @classmethod
    def end_not_before_start(cls, v: float, info: Any) -> float:
        start = info.data.get("start", 0.0)
        return max(v, start)


class TranscriptResult(BaseModel):
    audio_path: str
    duration: float = Field(ge=0.0)
    language: str = "multi"
    model: str = "nova-3"
    full_transcript: str = ""
    transcription: List[WordTimestamp] = Field(default_factory=list)
    raw_response: Optional[Dict[str, Any]] = None


AnnotationType = Literal[
    "text",
    "formula",
    "highlight",
    "calculation",
    "diagram",
    "label",
    "correction",
    "cross_out",
    "removal",
]

AnnotationAction = Literal["draw", "highlight", "remove", "cross_out", "update"]

AnnotationLifecycle = Literal["permanent", "temporary", "erase", "correction"]


class AnnotationInstruction(BaseModel):
    id: str
    type: AnnotationType
    action: AnnotationAction
    lifecycle: Optional[AnnotationLifecycle] = None
    target: Optional[str] = None
    content: str = ""
    start_time: float = Field(ge=0.0)
    end_time: Optional[float] = Field(default=None, ge=0.0)
    position: Optional[List[int]] = None
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)
    color: str = "black"
    reason: str = ""
    animation: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    target_annotation_id: Optional[str] = None
    spoken_start_time: Optional[float] = None
    uncertain: bool = False

    @field_validator("position")
    @classmethod
    def validate_position(cls, v: Optional[List[int]]) -> Optional[List[int]]:
        if v is not None and len(v) != 2:
            raise ValueError("position must be [x, y]")
        return v


class AnnotationPlan(BaseModel):
    annotations: List[AnnotationInstruction] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PipelineResult(BaseModel):
    video_path: str
    transcript_path: str
    annotation_plan_path: str
    stage_times: Dict[str, float]
    total_time: float
    audio_duration: float
    annotation_count: int
    verified: bool = False
