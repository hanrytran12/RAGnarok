from __future__ import annotations

import hashlib
import re

import tiktoken

from app.domain.models import Citation, RetrievedChunk

_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_EVIDENCE_END_RE = re.compile(r"</evidence>", re.IGNORECASE)


def _escape_attr(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _escape_evidence_body(text: str) -> str:
    return _EVIDENCE_END_RE.sub("&lt;/evidence&gt;", text)


def _normalized_text_hash(text: str) -> str:
    cleaned = _NON_WORD_RE.sub(" ", text.strip().lower())
    norm = _WS_RE.sub(" ", cleaned).strip()
    return hashlib.sha256(norm.encode()).hexdigest()


class ContextBuilder:
    """Deduplicates retrieved chunks, enforces token budget, and assigns stable citation IDs."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding = tiktoken.get_encoding(encoding_name)

    def _count_tokens(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))

    def build(
        self,
        chunks: list[RetrievedChunk],
        *,
        max_context_tokens: int = 3000,
    ) -> tuple[str, dict[str, Citation]]:
        if not chunks or max_context_tokens <= 0:
            return "", {}

        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        blocks: list[str] = []
        citation_map: dict[str, Citation] = {}
        used_tokens = 0

        for item in chunks:
            chunk = item.chunk
            text = chunk.text.strip()
            if not text:
                continue

            text_hash = _normalized_text_hash(text)
            if chunk.chunk_id in seen_ids or text_hash in seen_hashes:
                continue

            cid = f"C{len(citation_map) + 1}"
            section_str = " > ".join(chunk.section_path) if chunk.section_path else "Unknown"
            if chunk.page_start is not None and chunk.page_end is not None:
                pages_str = f"{chunk.page_start}-{chunk.page_end}"
            elif chunk.page_start is not None:
                pages_str = str(chunk.page_start)
            else:
                pages_str = "N/A"
            title = _escape_attr(
                chunk.document_title or chunk.source_filename or chunk.document_id
            )
            safe_doc_id = _escape_attr(chunk.document_id)
            safe_section = _escape_attr(section_str)
            safe_text = _escape_evidence_body(text)

            block = (
                f'<evidence id="{cid}" doc_id="{safe_doc_id}" '
                f'title="{title}" section="{safe_section}" pages="{pages_str}">\n'
                f"{safe_text}\n"
                f"</evidence>"
            )
            block_tokens = self._count_tokens(block)

            if used_tokens + block_tokens > max_context_tokens:
                if not blocks and max_context_tokens >= 60:
                    # Fit at least the top-ranked chunk when a single chunk exceeds the budget
                    header = (
                        f'<evidence id="{cid}" doc_id="{safe_doc_id}" '
                        f'title="{title}" section="{safe_section}" pages="{pages_str}">\n'
                    )
                    footer = "\n</evidence>"
                    overhead = self._count_tokens(header + footer)
                    remaining = max(16, max_context_tokens - overhead)
                    truncated_tokens = self._encoding.encode(text, disallowed_special=())[
                        :remaining
                    ]
                    text = self._encoding.decode(truncated_tokens).strip()
                    block = f"{header}{_escape_evidence_body(text)}{footer}"
                else:
                    continue

            seen_ids.add(chunk.chunk_id)
            seen_hashes.add(text_hash)
            blocks.append(block)
            used_tokens += self._count_tokens(block)
            citation_map[cid] = Citation(
                citation_id=cid,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                section_path=list(chunk.section_path),
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                chunk_id=chunk.chunk_id,
                evidence_text=text,
            )

        return "\n\n".join(blocks), citation_map
