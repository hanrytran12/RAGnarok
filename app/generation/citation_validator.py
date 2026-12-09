from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.domain.models import Citation

_BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")
_CIT_ID_RE = re.compile(r"\b(C\d+)\b")


class CitationValidationResult(BaseModel):
    """Result of validating generated [C#] identifiers against supplied context citations.

    Note: Citation identifier validity verifies that cited IDs existed in supplied evidence;
    it does not guarantee factual entailment of the surrounding claim.
    """

    valid_ids: list[str] = Field(default_factory=list)
    invalid_ids: list[str] = Field(default_factory=list)
    resolved_citations: list[Citation] = Field(default_factory=list)
    validity_rate: float = 0.0


class CitationValidator:
    """Validates inline [C#] citation tags emitted by an LLM against supplied evidence."""

    def validate(
        self, answer: str, citation_map: dict[str, Citation]
    ) -> CitationValidationResult:
        extracted: list[str] = []
        for group in _BRACKET_GROUP_RE.findall(answer):
            for cid in _CIT_ID_RE.findall(group):
                if cid not in extracted:
                    extracted.append(cid)

        valid_ids: list[str] = []
        invalid_ids: list[str] = []
        resolved: list[Citation] = []

        for cid in extracted:
            if cid in citation_map:
                valid_ids.append(cid)
                resolved.append(citation_map[cid])
            else:
                invalid_ids.append(cid)

        total_unique = len(valid_ids) + len(invalid_ids)
        validity_rate = (len(valid_ids) / total_unique) if total_unique > 0 else 0.0

        return CitationValidationResult(
            valid_ids=valid_ids,
            invalid_ids=invalid_ids,
            resolved_citations=resolved,
            validity_rate=validity_rate,
        )
