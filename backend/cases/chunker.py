"""Case document chunking & BGE-M3 embedding pipeline (FR-31, NFR-02, NFR-05).

Reuses Phase 1/2 chunking normalization utilities and `BGEM3Embedder` so case
passages live inside the exact same `passages` table and forced RLS isolation
with `source_type = 'case_doc'`, `library_scope = 'case'`, and `case_id`.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Sequence

from pgvector import HalfVector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.cases.errors import CaseNotFoundError, DocumentNotFoundError
from backend.cases.intake import list_document_pages
from backend.cases.repository import CaseRepository
from backend.cases.schemas import CaseDocumentPageRecord, CaseDocumentRecord, CaseRecord
from backend.db.connection import db_session
from backend.rag.chunking.config import ChunkingConfig
from backend.rag.chunking.normalize import (
    clean_for_embedding,
    detect_language,
    estimate_tokens_bge_m3,
    extract_chunk_statute_keys,
    normalize_statute_refs,
    sha256_text,
    trim_span,
)
from backend.rag.chunking.schemas import PassageChunk

logger = logging.getLogger("justitia.cases.chunker")

_BLANK_LINE_RE = re.compile(r"\n\s*\n+")
_NUM_PARA_RE = re.compile(r"(?:^|\n)\s*(\d{1,3})\.\s+(?=[A-Z\u0980-\u09FF\"'\(\[])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[\.\?\!\u0964])\s+")
_SINGLE_NEWLINE_RE = re.compile(r"\n+")

_DOC_TYPE_LABELS: dict[str, str] = {
    "fir": "FIR",
    "charge_sheet": "Charge Sheet",
    "s161_statement": "s.161 Statement",
    "s164_statement": "s.164 Statement",
    "seizure_list": "Seizure List",
    "gd_record": "GD Record",
    "medical_report": "Medical Report",
    "post_mortem_report": "Post-Mortem Report",
    "inquest_report": "Inquest Report",
    "deposition": "Deposition",
    "defence_submission": "Defence Submission",
    "memo": "Memo",
    "other": "Case Document",
}


def _log_event(event: str, **fields: Any) -> None:
    """Emit structured metadata-only logs (zero case text, NFR-05)."""
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


def _split_into_paragraphs(text: str) -> list[tuple[int, int, int]]:
    """Return `(char_start, char_end, para_num)` spans covering non-empty paragraphs."""
    if not text or not text.strip():
        return []

    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _BLANK_LINE_RE.finditer(text):
        s, e = trim_span(text, pos, m.start())
        if e > s:
            spans.append((s, e))
        pos = m.end()
    s, e = trim_span(text, pos, len(text))
    if e > s:
        spans.append((s, e))

    # If the page has no blank-line breaks, split on numbered paragraph markers.
    if len(spans) <= 1 and len(text) > 1200:
        markers = [m.start() for m in _NUM_PARA_RE.finditer(text)]
        if len(markers) >= 2:
            numbered: list[tuple[int, int]] = []
            pts = [0] + [p for p in markers if p > 0] + [len(text)]
            for a, b in zip(pts, pts[1:]):
                s2, e2 = trim_span(text, a, b)
                if e2 > s2:
                    numbered.append((s2, e2))
            if len(numbered) > len(spans):
                spans = numbered

    return [(s, e, idx + 1) for idx, (s, e) in enumerate(spans)]


def _split_oversized_span(
    text: str,
    start: int,
    end: int,
    para_num: int,
    max_tokens: int,
) -> list[tuple[int, int, int]]:
    """Subdivide a single paragraph exceeding `max_tokens` while preserving exact offsets."""
    s, e = trim_span(text, start, end)
    if e <= s:
        return []
    if estimate_tokens_bge_m3(text[s:e]) <= max_tokens:
        return [(s, e, para_num)]

    seg = text[s:e]
    for pat in (_SENTENCE_SPLIT_RE, _SINGLE_NEWLINE_RE):
        pts = [0]
        for m in pat.finditer(seg):
            if m.end() > pts[-1] and m.end() < len(seg):
                pts.append(m.end())
        pts.append(len(seg))
        if len(pts) <= 2:
            continue

        pieces: list[tuple[int, int, int]] = []
        cur_s = pts[0]
        prev_end = pts[0]
        for nxt in pts[1:]:
            cand = seg[cur_s:nxt]
            if estimate_tokens_bge_m3(cand) > max_tokens and nxt > cur_s:
                ps, pe = trim_span(text, s + cur_s, s + prev_end) if cur_s != prev_end else (s + cur_s, s + nxt)
                if ps < pe and estimate_tokens_bge_m3(text[ps:pe]) <= max_tokens:
                    pieces.append((ps, pe, para_num))
                    cur_s = prev_end if cur_s != prev_end else nxt
                else:
                    # Hard-split this atomic unit
                    pieces.extend(_hard_split_span(text, s + cur_s, s + nxt, para_num, max_tokens))
                    cur_s = nxt
            prev_end = nxt
        if cur_s < len(seg):
            ts, te = trim_span(text, s + cur_s, e)
            if te > ts:
                if estimate_tokens_bge_m3(text[ts:te]) <= max_tokens:
                    pieces.append((ts, te, para_num))
                else:
                    pieces.extend(_hard_split_span(text, ts, te, para_num, max_tokens))
        if pieces:
            return pieces

    return _hard_split_span(text, s, e, para_num, max_tokens)


def _hard_split_span(
    text: str,
    start: int,
    end: int,
    para_num: int,
    max_tokens: int,
) -> list[tuple[int, int, int]]:
    """Word-boundary fallback split for very long unbroken text."""
    results: list[tuple[int, int, int]] = []
    # Conservative char window (~3 chars/token covers mixed Bangla + English).
    approx_chars = max(200, max_tokens * 3)
    pos = start
    while pos < end:
        limit = min(end, pos + approx_chars)
        if limit < end:
            ws = text.rfind(" ", pos + approx_chars // 2, limit)
            if ws > pos:
                limit = ws
        ts, te = trim_span(text, pos, limit)
        if te > ts:
            results.append((ts, te, para_num))
        if limit <= pos:
            pos += approx_chars
        else:
            pos = limit
    return results


def _build_citation_display(
    doc: CaseDocumentRecord,
    page_number: int,
    para_start: int,
    para_end: int,
) -> str:
    label = _DOC_TYPE_LABELS.get(doc.doc_type, "Case Document")
    para_label = (
        f"para. {para_start}" if para_start == para_end else f"paras. {para_start}-{para_end}"
    )
    return f"{label} ({doc.filename}), p. {page_number}, {para_label}"


def chunk_case_pages(
    case_record: CaseRecord,
    doc: CaseDocumentRecord,
    pages: Sequence[CaseDocumentPageRecord],
    *,
    cfg: ChunkingConfig | None = None,
) -> list[PassageChunk]:
    """Deterministically chunk case document pages into stable PassageChunk records (FR-31)."""
    config = cfg or ChunkingConfig()
    charged_norm = set(case_record.charged_sections or ())
    charged_norm.update(normalize_statute_refs(list(case_record.charged_sections or ())))

    chunks: list[PassageChunk] = []
    year_val = case_record.incident_date.year if case_record.incident_date else None

    for page in sorted(pages, key=lambda p: p.page_number):
        page_text = page.effective_text or ""
        if not page_text.strip():
            continue

        raw_units = _split_into_paragraphs(page_text)
        units: list[tuple[int, int, int]] = []
        for s, e, pnum in raw_units:
            units.extend(_split_oversized_span(page_text, s, e, pnum, config.max_tokens))
        if not units:
            continue

        doc_statute_keys = sorted(
            charged_norm | set(extract_chunk_statute_keys(page_text, list(charged_norm)))
        )

        # Pack units into chunks up to target_tokens/max_tokens with trailing overlap.
        packed: list[list[tuple[int, int, int]]] = []
        cur: list[tuple[int, int, int]] = []
        cur_tokens = 0
        for unit in units:
            utoks = estimate_tokens_bge_m3(page_text[unit[0] : unit[1]])
            if cur and (
                cur_tokens + utoks > config.max_tokens
                or (cur_tokens >= config.target_tokens and utoks >= config.min_tokens)
            ):
                packed.append(cur)
                # Carry trailing unit as overlap if small enough.
                overlap: list[tuple[int, int, int]] = []
                last = cur[-1]
                last_toks = estimate_tokens_bge_m3(page_text[last[0] : last[1]])
                if last_toks <= config.overlap_para_max_tokens and last_toks + utoks <= config.max_tokens:
                    overlap.append(last)
                    cur_tokens = last_toks
                else:
                    cur_tokens = 0
                cur = overlap
            cur.append(unit)
            cur_tokens += utoks
        if cur:
            packed.append(cur)

        for chunk_idx, group in enumerate(packed):
            char_start = group[0][0]
            char_end = group[-1][1]
            span_text = page_text[char_start:char_end]
            if not span_text.strip():
                continue

            para_start = group[0][2]
            para_end = group[-1][2]
            embed_text = clean_for_embedding(span_text) or span_text
            lang_raw = detect_language(span_text)
            language = lang_raw if lang_raw in ("en", "bn", "mixed") else "en"
            passage_id = f"{doc.doc_id}:p{page.page_number:04d}:c{chunk_idx:04d}"
            chunk_statute_keys = extract_chunk_statute_keys(span_text, doc_statute_keys)
            cit_display = _build_citation_display(doc, page.page_number, para_start, para_end)

            chunks.append(
                PassageChunk(
                    passage_id=passage_id,
                    doc_id=doc.doc_id,
                    source_type="case_doc",
                    library_scope="case",
                    case_id=doc.case_id,
                    jurisdiction=case_record.jurisdiction,
                    authority_tier="case_doc",
                    language=language,
                    text=span_text,
                    embed_text=embed_text,
                    source_record_id=f"{doc.doc_id}:p{page.page_number}",
                    source_field="body",
                    char_start=char_start,
                    char_end=char_end,
                    text_sha256=sha256_text(span_text),
                    chunk_index=chunk_idx,
                    token_count_est=estimate_tokens_bge_m3(span_text),
                    chunk_role="case_doc_body",
                    is_authoritative_court_text=True,
                    is_disposition=False,
                    citation_display=cit_display,
                    citation_meta={
                        "case_id": doc.case_id,
                        "doc_id": doc.doc_id,
                        "doc_type": doc.doc_type,
                        "filename": doc.filename,
                        "page_number": page.page_number,
                        "para_start": para_start,
                        "para_end": para_end,
                        "source_mode": page.source_mode,
                        "ocr_confidence": page.ocr_confidence,
                        "is_handwritten": bool(page.is_handwritten),
                        "local_only": bool(doc.local_only),
                    },
                    canonical_section_keys=chunk_statute_keys,
                    doc_statute_keys=doc_statute_keys,
                    year=year_val,
                    ocr_quality=page.ocr_confidence,
                )
            )

    return chunks


def index_case_document(
    repo: CaseRepository,
    case_id: str,
    doc_id: str,
    *,
    embedder: Any | None = None,
    cfg: ChunkingConfig | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Chunk, embed (BGE-M3), and upsert case document passages into Postgres under RLS."""
    t0 = time.perf_counter()
    scoped_uid = user_id if user_id is not None else getattr(repo, "_user_id", None)
    case_record = repo.get_case(case_id, user_id=scoped_uid)
    if case_record is None:
        raise CaseNotFoundError(f"Case not found: {case_id}")
    doc = repo.get_document(case_id, doc_id, user_id=scoped_uid)
    if doc is None:
        raise DocumentNotFoundError(f"Document not found: {doc_id}")

    pages = list_document_pages(case_id, doc_id, user_id=scoped_uid)
    chunks = chunk_case_pages(case_record, doc, pages, cfg=cfg)

    embeddings = None
    if chunks:
        active_embedder = embedder
        if active_embedder is None:
            from backend.rag.embedding.bge_m3 import BGEM3Embedder

            active_embedder = BGEM3Embedder()
        embeddings = active_embedder.encode([c.embed_text for c in chunks])

    # Aggregate document-level language & statute refs.
    langs = {c.language for c in chunks}
    if not langs:
        doc_lang = "en"
    elif len(langs) == 1:
        doc_lang = next(iter(langs))
    else:
        doc_lang = "mixed"

    doc_statute_keys = sorted(
        {k for c in chunks for k in c.canonical_section_keys}
    )
    year_val = case_record.incident_date.year if case_record.incident_date else None
    label = _DOC_TYPE_LABELS.get(doc.doc_type, "Case Document")

    with db_session(case_id=case_id, user_id=scoped_uid) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # Embedding takes a while. Lock the document so that one deleted or marked
            # local only in the meantime does not leave searchable text behind.
            cur.execute(
                "SELECT local_only FROM case_documents WHERE case_id = %s AND doc_id = %s FOR SHARE",
                (case_id, doc_id),
            )
            current = cur.fetchone()
            if current is None:
                raise DocumentNotFoundError(f"Document not found: {doc_id}")
            local_only = bool(current["local_only"])
            cur.execute(
                """
                INSERT INTO legal_documents (
                    doc_id, source_type, library_scope, case_id,
                    jurisdiction, authority_tier, file, case_title,
                    citation_display, year, statute_refs_canonical,
                    language, pages, ocr_quality, sha256,
                    body_chunk_count, headnote_chunk_count, is_local_only
                ) VALUES (
                    %s, 'case_doc', 'case', %s,
                    %s, 'case_doc', %s, %s,
                    %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, 0, %s
                )
                ON CONFLICT (doc_id) DO UPDATE SET
                    case_id = EXCLUDED.case_id,
                    jurisdiction = EXCLUDED.jurisdiction,
                    file = EXCLUDED.file,
                    case_title = EXCLUDED.case_title,
                    citation_display = EXCLUDED.citation_display,
                    year = EXCLUDED.year,
                    statute_refs_canonical = EXCLUDED.statute_refs_canonical,
                    language = EXCLUDED.language,
                    pages = EXCLUDED.pages,
                    ocr_quality = EXCLUDED.ocr_quality,
                    sha256 = EXCLUDED.sha256,
                    body_chunk_count = EXCLUDED.body_chunk_count,
                    is_local_only = EXCLUDED.is_local_only
                """,
                (
                    doc.doc_id,
                    case_id,
                    case_record.jurisdiction,
                    doc.filename,
                    f"{label}: {doc.filename}",
                    f"{label} ({doc.filename})",
                    year_val,
                    doc_statute_keys,
                    doc_lang,
                    len(pages),
                    doc.ocr_avg_confidence,
                    doc.sha256,
                    len(chunks),
                    local_only,
                ),
            )

            # Replace stale passages for this document atomically.
            cur.execute(
                "DELETE FROM passages WHERE case_id = %s AND doc_id = %s AND library_scope = 'case'",
                (case_id, doc.doc_id),
            )

            statute_ref_count = 0
            for idx, chunk in enumerate(chunks):
                vec = HalfVector(embeddings[idx]) if embeddings is not None else None
                cur.execute(
                    """
                    INSERT INTO passages (
                        passage_id, doc_id, source_type, library_scope, case_id,
                        jurisdiction, authority_tier, language, text, embed_text,
                        source_record_id, source_field, char_start, char_end, text_sha256,
                        chunk_index, token_count_est, chunk_role, is_authoritative_court_text,
                        is_disposition, citation_display, citation_meta,
                        canonical_section_keys, doc_statute_keys, cited_cases_chunk,
                        outcome_tags, year, ocr_quality, embedding, is_local_only
                    ) VALUES (
                        %s, %s, 'case_doc', 'case', %s,
                        %s, 'case_doc', %s, %s, %s,
                        %s, 'body', %s, %s, %s,
                        %s, %s, 'case_doc_body', TRUE,
                        FALSE, %s, %s,
                        %s, %s, '{}',
                        '{}', %s, %s, %s, %s
                    )
                    """,
                    (
                        chunk.passage_id,
                        chunk.doc_id,
                        case_id,
                        chunk.jurisdiction,
                        chunk.language,
                        chunk.text,
                        chunk.embed_text,
                        chunk.source_record_id,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.text_sha256,
                        chunk.chunk_index,
                        chunk.token_count_est,
                        chunk.citation_display,
                        Jsonb(chunk.citation_meta),
                        chunk.canonical_section_keys,
                        chunk.doc_statute_keys,
                        chunk.year,
                        chunk.ocr_quality,
                        vec,
                        local_only,
                    ),
                )
                if not local_only:
                    for key in chunk.canonical_section_keys:
                        cur.execute(
                            """
                            INSERT INTO passage_statute_refs (passage_id, canonical_section_key, is_chunk_level)
                            VALUES (%s, %s, TRUE)
                            ON CONFLICT (passage_id, canonical_section_key) DO NOTHING
                            """,
                            (chunk.passage_id, key),
                        )
                        statute_ref_count += 1

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _log_event(
        "case_document_indexed",
        case_id=case_id,
        doc_id=doc_id,
        pages=len(pages),
        passages=len(chunks),
        statute_refs=statute_ref_count,
        local_only=local_only,
        language=doc_lang,
        elapsed_ms=elapsed_ms,
    )
    return {
        "case_id": case_id,
        "doc_id": doc_id,
        "pages": len(pages),
        "passages": len(chunks),
        "statute_refs": statute_ref_count,
        "language": doc_lang,
        "local_only": local_only,
        "elapsed_ms": elapsed_ms,
    }
