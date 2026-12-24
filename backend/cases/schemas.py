"""Pydantic v2 schemas for cases, members, documents, and pages (FR-18-FR-30)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

CaseStatus = Literal["open", "closed"]
CaseMemberRole = Literal["senior_advocate", "junior_advocate", "clerk"]
DocumentType = Literal[
    "fir",
    "charge_sheet",
    "s161_statement",
    "s164_statement",
    "seizure_list",
    "gd_record",
    "medical_report",
    "post_mortem_report",
    "inquest_report",
    "deposition",
    "defence_submission",
    "memo",
    "other",
]
DocumentStatus = Literal["queued", "processing", "needs_review", "done", "failed"]
PageSourceMode = Literal["text_layer", "ocr", "manual"]
PageLanguage = Literal["en", "bn", "mixed"]
Fraction = Annotated[float, Field(ge=0, le=1)]


class CaseCreate(BaseModel):
    """Input schema for creating a new case workspace (FR-18)."""

    name: str
    thana: str | None = None
    district: str | None = None
    court: str | None = None
    case_numbers: list[str] = Field(default_factory=list)
    incident_date: date | None = None
    fir_date: date | None = None
    charge_sheet_date: date | None = None
    charge_framed_date: date | None = None
    relevant_dates: dict[str, Any] = Field(default_factory=dict)
    charged_sections: list[str] = Field(default_factory=list)
    jurisdiction: str = "BD"
    owner_user_id: str | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Case name must not be empty.")
        return cleaned


class CaseUpdate(BaseModel):
    """Partial update payload for editing case metadata (FR-19)."""

    name: str | None = None
    thana: str | None = None
    district: str | None = None
    court: str | None = None
    case_numbers: list[str] | None = None
    incident_date: date | None = None
    fir_date: date | None = None
    charge_sheet_date: date | None = None
    charge_framed_date: date | None = None
    relevant_dates: dict[str, Any] | None = None
    charged_sections: list[str] | None = None
    jurisdiction: str | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Case name must not be empty.")
        return cleaned


class CaseRecord(BaseModel):
    """Persisted case row."""

    model_config = ConfigDict(from_attributes=True)

    case_id: str
    name: str
    thana: str | None = None
    district: str | None = None
    court: str | None = None
    case_numbers: list[str] = Field(default_factory=list)
    incident_date: date | None = None
    fir_date: date | None = None
    charge_sheet_date: date | None = None
    charge_framed_date: date | None = None
    relevant_dates: dict[str, Any] = Field(default_factory=dict)
    charged_sections: list[str] = Field(default_factory=list)
    jurisdiction: str = "BD"
    status: CaseStatus = "open"
    owner_user_id: str | None = None
    created_at: datetime
    updated_at: datetime
    closed_at: datetime | None = None


class CaseProgressSummary(CaseRecord):
    """Assigned case row with document-processing status counts (FR-20)."""

    total_docs: int = 0
    queued_docs: int = 0
    processing_docs: int = 0
    needs_review_docs: int = 0
    done_docs: int = 0
    failed_docs: int = 0


class CaseMemberRecord(BaseModel):
    """Persisted case membership row (FR-19)."""

    model_config = ConfigDict(from_attributes=True)

    case_id: str
    user_id: str
    role: CaseMemberRole
    added_by: str | None = None
    added_at: datetime


class CaseDocumentRecord(BaseModel):
    """Persisted uploaded case document row (FR-23, FR-27, FR-29)."""

    model_config = ConfigDict(from_attributes=True)

    doc_id: str
    case_id: str
    filename: str
    mime_type: Literal["application/pdf", "image/jpeg", "image/png"]
    file_size_bytes: int
    sha256: str
    storage_key: str
    doc_type: DocumentType = "other"
    local_only: bool = False
    status: DocumentStatus = "queued"
    error_message: str | None = None
    page_count: int = 0
    ocr_avg_confidence: float | None = None
    has_handwriting: bool = False
    has_low_confidence_pages: bool = False
    uploaded_by: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None


class CaseDocumentPageRecord(BaseModel):
    """Persisted per-page extraction/OCR record (FR-25, FR-26, FR-28)."""

    model_config = ConfigDict(from_attributes=True)

    doc_id: str
    case_id: str
    page_number: int
    source_mode: PageSourceMode = "text_layer"
    raw_text: str = ""
    corrected_text: str | None = None
    effective_text: str = ""
    ocr_confidence: float | None = None
    is_handwritten: bool = False
    needs_review: bool = False
    language: PageLanguage = "en"
    word_boxes: list[dict[str, Any]] = Field(default_factory=list)
    page_image_key: str | None = None
    corrected_by: str | None = None
    corrected_at: datetime | None = None


def _without_nul(text: str) -> str:
    return text.replace("\x00", "")  # Postgres cannot store it


class BrowserWord(BaseModel):
    """A word and its place on the page: left, top, right, bottom as fractions of the page."""

    text: Annotated[str, AfterValidator(_without_nul), Field(max_length=1000)]
    bbox: tuple[Fraction, Fraction, Fraction, Fraction]
    polygon: None = None
    confidence: None = None


class PreExtractedPage(BaseModel):
    """Browser-extracted page payload from pdf.js (FR-25)."""

    page_number: int = Field(ge=1)
    text: Annotated[str, AfterValidator(_without_nul), Field(max_length=1_000_000)] = ""
    word_boxes: list[BrowserWord] = Field(default_factory=list, max_length=20_000)
    needs_ocr: bool = False
