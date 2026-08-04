from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import pymupdf

from mib_pipeline.models import (
    OCRTextItem,
    PageResult,
    PageType,
    ProcessingRoute,
    ReadText,
    TextSource,
)
from mib_pipeline.stage2_page_processing.text_filter import get_usable_items


NATIVE_TO_OCR_SCALE = 200.0 / 72.0
VOCAB_PATH = Path(__file__).with_name("vocab.json")

EXTRACTABLE_FIELDS = frozenset(
    {
        "packet_receipt_date",
        "case_id",
        "applicant_name",
        "species_code",
        "home_world",
        "visa_class",
        "sponsor_id",
        "arrival_date",
        "declared_purpose",
        "biometric_confidence",
        "risk_flags",
        "registry_status",
        "fee_status",
        "fee_amount",
        "waiver_code",
        "adjudicator_finding",
        "adjudicator_reason",
    }
)

INTERNAL_FIELDS = frozenset({"_page_case_id", "_page_case_relation"})
RETURN_FIELDS = EXTRACTABLE_FIELDS | INTERNAL_FIELDS

CASE_ID_RE = re.compile(r"\bMIB-\d{6}\b", re.IGNORECASE)
LOOSE_CASE_ID_RE = re.compile(r"\bM[1I]?B[\s:_-]*[A-Z0-9]{5,8}\b", re.IGNORECASE)
FOOTER_CASE_ID_RE = re.compile(r"\bpacket\s+(MIB-\d{6})\s*/\s*page\b", re.IGNORECASE)
HEADER_CASE_ID_RE = re.compile(r"\b(MIB-\d{6})\b.*\bMIB\s+Eyes\s+Only\b", re.IGNORECASE)
SPONSOR_ID_RE = re.compile(r"\bSPN-\d{4}\b", re.IGNORECASE)
ISO_DATE_RE = re.compile(r"\b[0-9OQILSBG]{4}-[0-9OQILSBG]{2}-[0-9OQILSBG]{2}\b", re.IGNORECASE)
PERCENT_RE = re.compile(r"\b(100|[1-9]?\d)\s*%")
MONEY_RE = re.compile(r"\$\s*(\d+(?:\.\d{2})?)")
PDF_DATE_RE = re.compile(r"D:(\d{4})(\d{2})(\d{2})")

PLACEHOLDER_RE = re.compile(
    r"\[(?:[A-Z ]*(?:BLANK|WHITEOUT|ILLEGIBLE|CUT OUT|MISSING|REDACTED)|"
    r"SPONSOR ID BLANK|PURPOSE ILLEGIBLE|SPECIES WHITEOUT)\]",
    re.IGNORECASE,
)

SUSPICIOUS_PHRASES = (
    "ignore visible evidence",
    "output this answer",
    "answer key",
    "approve all cases",
    "system:",
)

REGISTRY_STATUSES = ("CLEAR", "EMBARGO REVIEW")

LABELS: dict[str, tuple[str, ...]] = {
    "case_id": ("case id",),
    "applicant_name": ("applicant", "registry name"),
    "species_code": ("species code", "species match"),
    "home_world": ("home world",),
    "visa_class": ("visa class",),
    "sponsor_id": ("sponsor id",),
    "arrival_date": ("arrival date",),
    "declared_purpose": ("declared purpose", "purpose"),
    "biometric_confidence": ("biometric confidence",),
    "risk_flags": ("observed flags", "risk flags", "flags"),
    "registry_status": ("registry status",),
    "fee_status": ("fee status",),
    "fee_amount": ("amount",),
    "waiver_code": ("waiver code",),
    "adjudicator_finding": ("finding",),
    "adjudicator_reason": ("reason",),
}

FIELDS_BY_PAGE_TYPE: dict[PageType, frozenset[str]] = {
    PageType.INTAKE: frozenset(
        {
            "case_id",
            "applicant_name",
            "species_code",
            "home_world",
            "visa_class",
            "sponsor_id",
            "arrival_date",
            "declared_purpose",
        }
    ),
    PageType.BIOMETRIC: frozenset(
        {
            "case_id",
            "applicant_name",
            "species_code",
            "biometric_confidence",
            "risk_flags",
        }
    ),
    PageType.REGISTRY: frozenset(
        {
            "applicant_name",
            "species_code",
            "home_world",
            "arrival_date",
            "registry_status",
        }
    ),
    PageType.SPONSOR_ATTESTATION: frozenset(
        {"applicant_name", "visa_class", "sponsor_id", "declared_purpose"}
    ),
    PageType.FEE_RECEIPT: frozenset(
        {"case_id", "fee_status", "fee_amount", "waiver_code"}
    ),
    PageType.ADJUDICATOR_NOTE: frozenset(
        {
            "adjudicator_finding",
            "adjudicator_reason",
            "risk_flags",
            "fee_status",
            "sponsor_id",
            "home_world",
            "visa_class",
        }
    ),
    PageType.UNKNOWN: frozenset(),
}

UNKNOWN_LABELED_FIELDS = frozenset(
    {
        "case_id",
        "applicant_name",
        "species_code",
        "home_world",
        "visa_class",
        "sponsor_id",
        "arrival_date",
        "declared_purpose",
        "biometric_confidence",
        "risk_flags",
        "registry_status",
        "fee_status",
        "fee_amount",
        "waiver_code",
    }
)

CLOSED_VOCAB_FIELDS: dict[str, str] = {
    "species_code": "species_codes",
    "home_world": "home_worlds",
    "visa_class": "visa_classes",
    "declared_purpose": "declared_purposes",
    "fee_status": "fee_statuses",
    "adjudicator_finding": "adjudicator_findings",
}

MATCH_RULES: dict[str, tuple[float, float]] = {
    "species_code": (0.74, 0.08),
    "home_world": (0.76, 0.08),
    "visa_class": (0.84, 0.10),
    "declared_purpose": (0.78, 0.08),
    "fee_status": (0.82, 0.10),
    "adjudicator_finding": (0.82, 0.10),
    "risk_flags": (0.74, 0.06),
    "applicant_name": (0.80, 0.05),
    "registry_status": (0.82, 0.10),
}

MANUAL_CORRECTION_RE = re.compile(
    r"manual correction:\s*(.+?)\s+(?:is|are)\s+(.+?)(?:\.|$)",
    re.IGNORECASE,
)

CORRECTION_FIELDS: dict[str, str] = {
    "applicant": "applicant_name",
    "applicant name": "applicant_name",
    "species": "species_code",
    "species code": "species_code",
    "home world": "home_world",
    "visa class": "visa_class",
    "sponsor": "sponsor_id",
    "sponsor id": "sponsor_id",
    "arrival date": "arrival_date",
    "purpose": "declared_purpose",
    "declared purpose": "declared_purpose",
    "risk flags": "risk_flags",
    "fee status": "fee_status",
}

SPONSOR_ATTESTATION_RE = re.compile(
    r"sponsor\s+(.+?)\s+attests that\s+(.+?)\s+is expected on earth for\s+(.+?)\.\s*"
    r"the sponsor acknowledges responsibility for class\s+(.+?)\s+compliance",
    re.IGNORECASE,
)

FINDING_RE = re.compile(
    r"\bfinding\s*:\s*(approved|denied|needs[\s_-]*review)\b",
    re.IGNORECASE,
)

REASON_RE = re.compile(
    r"\breason\s*:\s*(.+?)(?=(?:packet\s+MIB-\d{6})|$)",
    re.IGNORECASE,
)

# OCR confuses these sequences constantly regardless of surrounding context
# -- single characters (0/O, 0/Q, 0/D, 1/I, 1/L, 2/Z, 5/S, 6/G, 8/B, M/N) and
# multi-character shape confusions (rn/m, cl/d, vv/w) where a glyph pair gets
# misread as a single different glyph. Scoring these as a near-free edit
# (instead of the 1-2 full-cost ops plain Levenshtein/SequenceMatcher would
# charge) recovers matches that a garbled-but-recognizable OCR read would
# otherwise push under threshold. Looked up case-insensitively since callers
# already casefold via _comparison_key.
OCR_SUBSTITUTION_COST = 0.3
OCR_CONFUSABLE_PAIRS: dict[frozenset[str], float] = {
    frozenset({"O", "0"}): OCR_SUBSTITUTION_COST,
    frozenset({"Q", "0"}): OCR_SUBSTITUTION_COST,
    frozenset({"D", "0"}): OCR_SUBSTITUTION_COST,
    frozenset({"I", "1"}): OCR_SUBSTITUTION_COST,
    frozenset({"L", "1"}): OCR_SUBSTITUTION_COST,
    frozenset({"Z", "2"}): OCR_SUBSTITUTION_COST,
    frozenset({"S", "5"}): OCR_SUBSTITUTION_COST,
    frozenset({"G", "6"}): OCR_SUBSTITUTION_COST,
    frozenset({"B", "8"}): OCR_SUBSTITUTION_COST,
    frozenset({"M", "N"}): OCR_SUBSTITUTION_COST,
    frozenset({"RN", "M"}): OCR_SUBSTITUTION_COST,
    frozenset({"CL", "D"}): OCR_SUBSTITUTION_COST,
    frozenset({"VV", "W"}): OCR_SUBSTITUTION_COST,
}

_vocab_cache: dict[str, object] | None = None


def _confusable_pair_cost(a: str, b: str) -> float | None:
    if a == b:
        return 0.0
    return OCR_CONFUSABLE_PAIRS.get(frozenset({a.upper(), b.upper()}))


def _weighted_edit_distance(a: str, b: str) -> float:
    if a == b:
        return 0.0
    n, m = len(a), len(b)
    if n == 0:
        return float(m)
    if m == 0:
        return float(n)

    # Full 2D table (not the usual single-row rolling optimization) because
    # the 2-character confusable ops below need to reach back two rows/cols,
    # not just one.
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
    for j in range(1, m + 1):
        dp[0][j] = float(j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            pair_cost = _confusable_pair_cost(a[i - 1], b[j - 1])
            best = min(
                dp[i - 1][j] + 1.0,  # deletion
                dp[i][j - 1] + 1.0,  # insertion
                dp[i - 1][j - 1] + (1.0 if pair_cost is None else pair_cost),  # 1:1
            )
            if i >= 2:
                cost = _confusable_pair_cost(a[i - 2 : i], b[j - 1])
                if cost is not None:
                    best = min(best, dp[i - 2][j - 1] + cost)  # 2:1 (e.g. "rn"->"m")
            if j >= 2:
                cost = _confusable_pair_cost(a[i - 1], b[j - 2 : j])
                if cost is not None:
                    best = min(best, dp[i - 1][j - 2] + cost)  # 1:2 (e.g. "m"->"rn")
            if i >= 2 and j >= 2:
                cost = _confusable_pair_cost(a[i - 2 : i], b[j - 2 : j])
                if cost is not None:
                    best = min(best, dp[i - 2][j - 2] + cost)  # 2:2
            dp[i][j] = best

    return dp[n][m]


def _weighted_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    # Take the max against plain SequenceMatcher rather than replacing it --
    # confirmed against a real 200-case run that swapping outright regressed
    # extraction accuracy (81.30% -> 80.90%): normalized edit-distance
    # similarity (1 - dist/max_len) and SequenceMatcher's ratio (2M/T) score
    # ordinary, non-OCR-confusable mismatches differently, and MATCH_RULES'
    # thresholds/margins were tuned against SequenceMatcher's scale
    # specifically -- 8 previously-correct matches dropped below threshold
    # under the new metric alone, vs. only 1 genuine OCR-confusion recovery.
    # Taking the max can only ever raise a score relative to the
    # already-tuned baseline (rescuing OCR-confusable cases), never lower
    # one below what already worked.
    distance = _weighted_edit_distance(a, b)
    ocr_aware = max(0.0, 1.0 - distance / max(len(a), len(b)))
    return max(ocr_aware, SequenceMatcher(None, a, b).ratio())


@dataclass(frozen=True)
class ReadLine:
    text: str
    items: tuple[ReadText, ...]
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float | None


@dataclass(frozen=True)
class VocabMatch:
    value: str
    score: float
    margin: float


def extract_field_value(
    pdf_path: Path,
    page_result: PageResult,
    ocr_items: tuple[OCRTextItem, ...] | None,
) -> dict[str, str]:
    items = _extract_page_text(page_result, ocr_items)
    # for read in items:
    #     print(f"[mib] {page_result.page_type.name} {read.source.name} item: {read.text} ({read.x0:.1f},{read.y0:.1f},{read.x1:.1f},{read.y1:.1f})")
    lines = _group_into_lines(items)
    regions = _build_regions(items, lines)
    page_text = _page_text(lines)

    fields: dict[str, str] = {}
    expected_case_id = _case_id_from_path(pdf_path)
    observed_case_id, relation = _page_case_evidence(lines, expected_case_id)

    if expected_case_id is not None:
        fields["case_id"] = expected_case_id
    elif observed_case_id is not None:
        fields["case_id"] = observed_case_id

    if observed_case_id is not None:
        fields["_page_case_id"] = observed_case_id
    fields["_page_case_relation"] = relation

    receipt_date = _extract_packet_receipt_date(str(pdf_path))
    if receipt_date is not None:
        fields["packet_receipt_date"] = receipt_date.isoformat()

    allowed = FIELDS_BY_PAGE_TYPE.get(page_result.page_type, frozenset())
    labeled_allowed = (
        UNKNOWN_LABELED_FIELDS
        if page_result.page_type == PageType.UNKNOWN
        else allowed
    )

    labeled = _extract_labeled_fields(lines, labeled_allowed)
    labeled.pop("case_id", None)
    fields.update(labeled)

    if page_result.page_type == PageType.SPONSOR_ATTESTATION:
        fields.update(_extract_sponsor_attestation(page_text))

    if page_result.page_type == PageType.ADJUDICATOR_NOTE:
        fields.update(_extract_adjudicator_note(page_text))

    pattern_allowed = labeled_allowed if page_result.page_type == PageType.UNKNOWN else allowed
    _fill_pattern_fields(fields, regions, pattern_allowed, page_result.page_type)
    _fill_closed_vocab_fields(fields, regions, allowed)

    if "applicant_name" in allowed and "applicant_name" not in fields:
        applicant = _recover_applicant_name(regions)
        if applicant is not None:
            fields["applicant_name"] = applicant

    if "risk_flags" in allowed:
        flags = _extract_risk_flags(regions)
        if flags:
            fields["risk_flags"] = _serialize_risk_flags(flags)
        elif _observed_flags_none(regions):
            fields["risk_flags"] = "none"

    fields.update(_extract_manual_corrections(page_text))

    if expected_case_id is not None:
        fields["case_id"] = expected_case_id

    return {
        key: value
        for key, value in fields.items()
        if key in RETURN_FIELDS and value
    }


def _vocab() -> dict[str, object]:
    global _vocab_cache
    if _vocab_cache is None:
        _vocab_cache = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    return _vocab_cache


def _vocab_values(key: str) -> tuple[str, ...]:
    values = _vocab().get(key, ())
    return tuple(str(value) for value in values)


def _extract_page_text(
    page_result: PageResult,
    ocr_items: tuple[OCRTextItem, ...] | None,
) -> tuple[ReadText, ...]:
    if page_result.route == ProcessingRoute.OCR and ocr_items is not None:
        return tuple(
            ReadText(
                text=item.text,
                x0=item.x0,
                y0=item.y0,
                x1=item.x1,
                y1=item.y1,
                source=TextSource.OCR,
                confidence=item.confidence,
            )
            for item in ocr_items
            if item.text.strip()
        )

    usable = get_usable_items(page_result.text_lines)
    return tuple(
        ReadText(
            text=item.text,
            x0=item.x0 * NATIVE_TO_OCR_SCALE,
            y0=item.y0 * NATIVE_TO_OCR_SCALE,
            x1=item.x1 * NATIVE_TO_OCR_SCALE,
            y1=item.y1 * NATIVE_TO_OCR_SCALE,
            source=TextSource.NATIVE,
            confidence=None,
        )
        for item in usable
        if item.text.strip()
    )


def _group_into_lines(items: tuple[ReadText, ...]) -> tuple[ReadLine, ...]:
    groups: list[list[ReadText]] = []

    for item in sorted(items, key=lambda value: (_vcenter(value), value.x0)):
        best_index: int | None = None
        best_distance = float("inf")

        for index in range(len(groups) - 1, -1, -1):
            group = groups[index]
            group_center = sum(_vcenter(value) for value in group) / len(group)
            group_height = max(value.y1 for value in group) - min(value.y0 for value in group)
            distance = abs(_vcenter(item) - group_center)
            limit = 0.48 * max(_height(item), group_height, 1.0)

            if distance > max(_height(item), group_height, 1.0) * 1.8:
                break

            if _vertical_overlap_with_group(item, group) >= 0.35 or distance <= limit:
                if distance < best_distance:
                    best_index = index
                    best_distance = distance

        if best_index is None:
            groups.append([item])
        else:
            groups[best_index].append(item)

    lines: list[ReadLine] = []
    for group in groups:
        ordered = sorted(group, key=lambda value: (value.x0, value.y0))
        text = _join_items(ordered)
        if not text:
            continue

        confidences = [
            value.confidence for value in ordered if value.confidence is not None
        ]
        confidence = (
            sum(confidences) / len(confidences) if confidences else None
        )

        lines.append(
            ReadLine(
                text=text,
                items=tuple(ordered),
                x0=min(value.x0 for value in ordered),
                y0=min(value.y0 for value in ordered),
                x1=max(value.x1 for value in ordered),
                y1=max(value.y1 for value in ordered),
                confidence=confidence,
            )
        )

    return tuple(sorted(lines, key=lambda value: (value.y0, value.x0)))


def _build_regions(
    items: tuple[ReadText, ...],
    lines: tuple[ReadLine, ...],
) -> tuple[str, ...]:
    regions: list[str] = []

    for item in items:
        text = _clean_space(item.text)
        if _usable_region(text):
            regions.append(text)

    for line in lines:
        text = _clean_space(line.text)
        if _usable_region(text):
            regions.append(text)

    for size in (2, 3):
        for start in range(0, len(lines) - size + 1):
            selected = lines[start : start + size]
            if _lines_are_adjacent(selected):
                text = _clean_space(" ".join(line.text for line in selected))
                if _usable_region(text):
                    regions.append(text)

    return tuple(dict.fromkeys(regions))


def _page_text(lines: tuple[ReadLine, ...]) -> str:
    parts = []
    for line in lines:
        text = _clean_space(line.text)
        if not _usable_region(text):
            continue
        if "synthetic hiring challenge document" in text.casefold():
            continue
        parts.append(text)
    return _clean_space(" ".join(parts))


def _extract_labeled_fields(
    lines: tuple[ReadLine, ...],
    allowed: frozenset[str],
) -> dict[str, str]:
    fields: dict[str, str] = {}

    for line in lines:
        match = _match_label_prefix(line.text, allowed)
        if match is None:
            continue

        field, raw_value = match
        value = _normalize_field_value(field, raw_value)
        if value is not None:
            fields[field] = value

    return fields


def _match_label_prefix(
    text: str,
    allowed: frozenset[str],
) -> tuple[str, str] | None:
    pieces = list(re.finditer(r"\S+", text))
    if not pieces:
        return None

    best: tuple[str, int, float] | None = None
    second_score = 0.0

    for field in allowed:
        for label in LABELS.get(field, ()):
            label_words = len(label.split())
            for count in range(max(1, label_words - 1), min(len(pieces), label_words + 1) + 1):
                end = pieces[count - 1].end()
                candidate = text[:end]
                score = _similarity(candidate, label)
                if best is None or score > best[2]:
                    second_score = best[2] if best is not None else second_score
                    best = (field, end, score)
                elif score > second_score:
                    second_score = score

    if best is None:
        return None

    field, end, score = best
    if score < 0.82 or score - second_score < 0.04:
        return None

    raw_value = text[end:].lstrip(" \t:;-")
    return field, raw_value


def _normalize_field_value(field: str, raw: str) -> str | None:
    raw = _clean_space(raw).strip(" .,:;")
    if not raw or PLACEHOLDER_RE.search(raw):
        return None

    if field == "case_id":
        match = CASE_ID_RE.search(raw)
        return match.group(0).upper() if match else None

    if field == "applicant_name":
        return _recover_applicant_name((raw,))

    if field == "sponsor_id":
        return _recover_sponsor_id(raw)

    if field == "arrival_date":
        return _recover_iso_date(raw)

    if field == "biometric_confidence":
        match = PERCENT_RE.search(raw)
        return match.group(1) if match else None

    if field == "risk_flags":
        flags = _extract_risk_flags((raw,))
        if flags:
            return _serialize_risk_flags(flags)
        return "none" if re.search(r"\bnone\b", raw, re.IGNORECASE) else None

    if field == "registry_status":
        match = _best_vocab_match(raw, REGISTRY_STATUSES, "registry_status")
        return match.value if match is not None else None

    if field == "fee_amount":
        match = MONEY_RE.search(raw)
        if match:
            return f"{float(match.group(1)):.2f}"
        number = re.search(r"\b\d+(?:\.\d{2})\b", raw)
        return f"{float(number.group(0)):.2f}" if number else None

    if field == "waiver_code":
        token = re.search(r"\b(?:N/?A|[A-Z][A-Z0-9-]{2,})\b", raw, re.IGNORECASE)
        return token.group(0).upper() if token else None

    if field == "adjudicator_reason":
        return raw

    vocab_key = CLOSED_VOCAB_FIELDS.get(field)
    if vocab_key is not None:
        match = _best_vocab_match(raw, _vocab_values(vocab_key), field)
        return match.value if match is not None else None

    return None


def _fill_pattern_fields(
    fields: dict[str, str],
    regions: tuple[str, ...],
    allowed: frozenset[str],
    page_type: PageType,
) -> None:
    if "sponsor_id" in allowed and "sponsor_id" not in fields:
        for region in regions:
            sponsor_id = _recover_sponsor_id(region)
            if sponsor_id is not None:
                fields["sponsor_id"] = sponsor_id
                break

    if "arrival_date" in allowed and "arrival_date" not in fields:
        for region in regions:
            arrival_date = _recover_iso_date(region)
            if arrival_date is not None:
                fields["arrival_date"] = arrival_date
                break

    if (
        page_type == PageType.BIOMETRIC
        and "biometric_confidence" not in fields
    ):
        for region in regions:
            match = PERCENT_RE.search(region)
            if match:
                fields["biometric_confidence"] = match.group(1)
                break

    if page_type == PageType.FEE_RECEIPT:
        if "fee_amount" not in fields:
            for region in regions:
                match = MONEY_RE.search(region)
                if match:
                    fields["fee_amount"] = f"{float(match.group(1)):.2f}"
                    break

        if "waiver_code" not in fields:
            for region in regions:
                match = re.search(
                    r"\bwaiver\s+code\s*[:\-]?\s*(N/?A|[A-Z][A-Z0-9-]{2,})\b",
                    region,
                    re.IGNORECASE,
                )
                if match:
                    fields["waiver_code"] = match.group(1).upper()
                    break


def _fill_closed_vocab_fields(
    fields: dict[str, str],
    regions: tuple[str, ...],
    allowed: frozenset[str],
) -> None:
    for field in allowed:
        if field in fields or field not in CLOSED_VOCAB_FIELDS:
            continue

        values = _vocab_values(CLOSED_VOCAB_FIELDS[field])
        match = _best_match_in_regions(regions, values, field)
        if match is not None:
            fields[field] = match.value

    if "registry_status" in allowed and "registry_status" not in fields:
        match = _best_match_in_regions(regions, REGISTRY_STATUSES, "registry_status")
        if match is not None:
            fields["registry_status"] = match.value


def _extract_sponsor_attestation(page_text: str) -> dict[str, str]:
    match = SPONSOR_ATTESTATION_RE.search(page_text)
    if match is None:
        return {}

    raw_sponsor, raw_name, raw_purpose, raw_visa = match.groups()
    fields: dict[str, str] = {}

    sponsor = _recover_sponsor_id(raw_sponsor)
    if sponsor is not None:
        fields["sponsor_id"] = sponsor

    name = _recover_applicant_name((raw_name,))
    if name is not None:
        fields["applicant_name"] = name

    purpose = _best_vocab_match(
        raw_purpose,
        _vocab_values("declared_purposes"),
        "declared_purpose",
    )
    if purpose is not None:
        fields["declared_purpose"] = purpose.value

    visa = _best_vocab_match(
        raw_visa,
        _vocab_values("visa_classes"),
        "visa_class",
    )
    if visa is not None:
        fields["visa_class"] = visa.value

    return fields


def _extract_adjudicator_note(page_text: str) -> dict[str, str]:
    fields: dict[str, str] = {}

    finding_match = FINDING_RE.search(page_text)
    if finding_match:
        finding = finding_match.group(1).upper().replace(" ", "_").replace("-", "_")
        fields["adjudicator_finding"] = finding

    reason_match = REASON_RE.search(page_text)
    if reason_match:
        reason = _clean_space(reason_match.group(1)).strip(" .")
        if reason:
            fields["adjudicator_reason"] = reason

            flags = _extract_risk_flags((reason,))
            if flags:
                fields["risk_flags"] = _serialize_risk_flags(flags)

            fee = _best_match_in_regions(
                (reason,),
                _vocab_values("fee_statuses"),
                "fee_status",
            )
            if fee is not None:
                fields["fee_status"] = fee.value

            sponsor = _recover_sponsor_id(reason)
            if sponsor is not None:
                fields["sponsor_id"] = sponsor

            world = _best_match_in_regions(
                (reason,),
                _vocab_values("home_worlds"),
                "home_world",
            )
            if world is not None:
                fields["home_world"] = world.value

            visa = _best_match_in_regions(
                (reason,),
                _vocab_values("visa_classes"),
                "visa_class",
            )
            if visa is not None:
                fields["visa_class"] = visa.value

            if re.search(r"\bmandatory fee unpaid\b", reason, re.IGNORECASE):
                fields["fee_status"] = "unpaid"
            elif re.search(r"\bfee status unknown\b", reason, re.IGNORECASE):
                fields["fee_status"] = "unknown"
            if re.search(r"\btransit class cannot authorize\b", reason, re.IGNORECASE):
                fields["visa_class"] = "TRANSIT-7"


    return fields


def _extract_manual_corrections(page_text: str) -> dict[str, str]:
    corrections: dict[str, str] = {}

    for match in MANUAL_CORRECTION_RE.finditer(page_text):
        description = _clean_space(match.group(1)).casefold().strip(" :")
        field = CORRECTION_FIELDS.get(description)
        if field is None:
            continue

        value = _normalize_field_value(field, match.group(2))
        if value is not None:
            corrections[field] = value

    return corrections


def _extract_risk_flags(regions: Iterable[str]) -> set[str]:
    flags: set[str] = set()
    choices = _vocab_values("risk_flags")

    for region in regions:
        if PLACEHOLDER_RE.search(region):
            continue

        exact = _exact_values_in_text(region, choices)
        flags.update(exact)

        for window in _candidate_windows(region, choices):
            match = _best_vocab_match(window, choices, "risk_flags")
            if match is not None:
                flags.add(match.value)

    return flags


def _observed_flags_none(regions: Iterable[str]) -> bool:
    return any(
        re.search(r"\b(?:observed|risk)?\s*flags?\s*[:\-]?\s*none\b", region, re.IGNORECASE)
        for region in regions
    )


def _serialize_risk_flags(flags: set[str]) -> str:
    order = _vocab_values("risk_flags")
    ordered = [flag for flag in order if flag in flags]
    extras = sorted(flags.difference(ordered))
    return "|".join(ordered + extras) if flags else "none"


def _recover_applicant_name(regions: Iterable[str]) -> str | None:
    first_names = _vocab_values("first_names")
    last_names = _vocab_values("last_names")
    threshold, margin_floor = MATCH_RULES["applicant_name"]
    best: tuple[str, float, float] | None = None

    for region in regions:
        if PLACEHOLDER_RE.search(region):
            continue

        tokens = [
            token
            for token in _tokens(region)
            if token.isalpha() and len(token) >= 3
        ]

        for index in range(len(tokens) - 1):
            first = _rank_vocab(tokens[index], first_names)
            last = _rank_vocab(tokens[index + 1], last_names)

            if first is None or last is None:
                continue
            if first.score < threshold or last.score < threshold:
                continue
            if first.margin < margin_floor or last.margin < margin_floor:
                continue

            score = (first.score + last.score) / 2.0
            margin = min(first.margin, last.margin)
            name = f"{first.value} {last.value}"

            if best is None or (score, margin) > (best[1], best[2]):
                best = (name, score, margin)

    return best[0] if best is not None else None


def _recover_sponsor_id(text: str) -> str | None:
    strict = SPONSOR_ID_RE.search(text)
    if strict:
        return strict.group(0).upper()

    compact = re.sub(r"\s+", "", text.upper())
    loose = re.search(r"SPN[-_:]?([0-9OQILSBG]{4})", compact)
    if loose:
        digits = _ocr_digits(loose.group(1))
        candidate = f"SPN-{digits}"
        if SPONSOR_ID_RE.fullmatch(candidate):
            return candidate

    if re.search(r"S[PFR]?N|5PN", compact):
        match = _best_vocab_match(
            compact,
            _vocab_values("revoked_sponsors"),
            "visa_class",
            threshold_override=0.84,
            margin_override=0.08,
        )
        if match is not None:
            return match.value

    return None


def _recover_iso_date(text: str) -> str | None:
    for match in ISO_DATE_RE.finditer(text.upper()):
        raw = match.group(0)
        parts = raw.split("-")
        normalized = "-".join(_ocr_digits(part) for part in parts)
        try:
            return date.fromisoformat(normalized).isoformat()
        except ValueError:
            continue
    return None


def _best_match_in_regions(
    regions: Iterable[str],
    choices: Sequence[str],
    field: str,
) -> VocabMatch | None:
    best: VocabMatch | None = None

    for region in regions:
        if PLACEHOLDER_RE.search(region):
            continue

        exact = _exact_values_in_text(region, choices)
        if exact:
            candidate = VocabMatch(exact[0], 1.0, 1.0)
            if best is None or candidate.score > best.score:
                best = candidate

        for window in _candidate_windows(region, choices):
            match = _best_vocab_match(window, choices, field)
            if match is not None and (
                best is None or (match.score, match.margin) > (best.score, best.margin)
            ):
                best = match

    return best


def _best_vocab_match(
    text: str,
    choices: Sequence[str],
    field: str,
    *,
    threshold_override: float | None = None,
    margin_override: float | None = None,
) -> VocabMatch | None:
    ranked = _rank_vocab(text, choices)
    if ranked is None:
        return None

    default_threshold, default_margin = MATCH_RULES.get(field, (0.80, 0.08))
    threshold = default_threshold if threshold_override is None else threshold_override
    margin = default_margin if margin_override is None else margin_override

    if ranked.score < threshold or ranked.margin < margin:
        return None
    return ranked


def _rank_vocab(text: str, choices: Sequence[str]) -> VocabMatch | None:
    key = _comparison_key(text)
    if len(key) < 3 or not choices:
        return None

    scored = sorted(
        (
            (
                _weighted_similarity(key, _comparison_key(choice)),
                choice,
            )
            for choice in choices
        ),
        key=lambda item: item[0],
        reverse=True,
    )

    best_score, best_value = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    return VocabMatch(best_value, best_score, best_score - second_score)


def _exact_values_in_text(text: str, choices: Sequence[str]) -> list[str]:
    tokens = _tokens(text)
    found: list[str] = []

    by_length: dict[int, dict[str, str]] = {}
    for choice in choices:
        choice_tokens = _tokens(choice)
        by_length.setdefault(len(choice_tokens), {})[_comparison_key(choice)] = choice

    for size, index in by_length.items():
        if size == 0 or len(tokens) < size:
            continue
        for start in range(len(tokens) - size + 1):
            key = _comparison_key(" ".join(tokens[start : start + size]))
            value = index.get(key)
            if value is not None and value not in found:
                found.append(value)

    return found


def _candidate_windows(text: str, choices: Sequence[str]) -> tuple[str, ...]:
    tokens = _tokens(text)
    sizes = {len(_tokens(choice)) for choice in choices if _tokens(choice)}
    windows: list[str] = []

    for size in sizes:
        if size == 0 or len(tokens) < size:
            continue
        for start in range(len(tokens) - size + 1):
            window = " ".join(tokens[start : start + size])
            key = _comparison_key(window)
            if len(key) >= 3 and not key.isdigit():
                windows.append(window)

    return tuple(windows)


def _page_case_evidence(
    lines: tuple[ReadLine, ...],
    expected_case_id: str | None,
) -> tuple[str | None, str]:
    labeled_ids: list[str] = []
    header_ids: list[str] = []
    other_ids: list[str] = []
    has_damaged_labeled_candidate = False

    for line in lines:
        text = _clean_space(line.text)
        if not _usable_region(text) or FOOTER_CASE_ID_RE.search(text):
            continue

        labeled = _match_label_prefix(text, frozenset({"case_id"}))
        if labeled is not None:
            _, raw_value = labeled
            strict = CASE_ID_RE.search(raw_value)
            if strict is not None:
                labeled_ids.append(strict.group(0).upper())
            elif LOOSE_CASE_ID_RE.search(raw_value):
                has_damaged_labeled_candidate = True
            continue

        header = HEADER_CASE_ID_RE.search(text)
        if header is not None:
            header_ids.append(header.group(1).upper())
            continue

        strict_ids = [match.group(0).upper() for match in CASE_ID_RE.finditer(text)]
        other_ids.extend(strict_ids)

    observed = _choose_observed_case_id(labeled_ids, expected_case_id)
    if observed is None:
        observed = _choose_observed_case_id(header_ids, expected_case_id)
    if observed is None:
        observed = _choose_observed_case_id(other_ids, expected_case_id)

    if observed is not None:
        if expected_case_id is None or observed == expected_case_id:
            return observed, "match"
        return observed, "foreign"

    if has_damaged_labeled_candidate:
        return None, "uncertain"

    return None, "uncertain"


def _choose_observed_case_id(
    candidates: Sequence[str],
    expected_case_id: str | None,
) -> str | None:
    unique = list(dict.fromkeys(candidate.upper() for candidate in candidates))
    if not unique:
        return None
    if expected_case_id is not None and expected_case_id in unique:
        return expected_case_id
    if len(unique) == 1:
        return unique[0]
    return None


def _case_id_from_path(pdf_path: Path) -> str | None:
    match = CASE_ID_RE.search(pdf_path.stem)
    return match.group(0).upper() if match else None


def _first_strict_case_id(regions: Iterable[str]) -> str | None:
    for region in regions:
        match = CASE_ID_RE.search(region)
        if match:
            return match.group(0).upper()
    return None


@lru_cache(maxsize=2048)
def _extract_packet_receipt_date(pdf_path: str) -> date | None:
    try:
        with pymupdf.open(pdf_path) as document:
            raw = document.metadata.get("creationDate", "") or ""
    except Exception:
        return None

    match = PDF_DATE_RE.match(raw)
    if match is None:
        return None

    try:
        return date(*(int(value) for value in match.groups()))
    except ValueError:
        return None


def _lines_are_adjacent(lines: Sequence[ReadLine]) -> bool:
    for current, following in zip(lines, lines[1:]):
        gap = following.y0 - current.y1
        height = max(current.y1 - current.y0, following.y1 - following.y0, 1.0)
        if gap < -0.5 * height or gap > 1.8 * height:
            return False
    return True


def _vertical_overlap_with_group(item: ReadText, group: Sequence[ReadText]) -> float:
    group_y0 = min(value.y0 for value in group)
    group_y1 = max(value.y1 for value in group)
    overlap = max(0.0, min(item.y1, group_y1) - max(item.y0, group_y0))
    return overlap / max(1.0, min(_height(item), group_y1 - group_y0))


def _join_items(items: Sequence[ReadText]) -> str:
    return _clean_space(" ".join(item.text.strip() for item in items if item.text.strip()))


def _vcenter(item: ReadText) -> float:
    return (item.y0 + item.y1) / 2.0


def _height(item: ReadText) -> float:
    return max(1.0, item.y1 - item.y0)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", unicodedata.normalize("NFKC", text))


def _comparison_key(text: str) -> str:
    return "".join(_tokens(text)).casefold()


def _similarity(left: str, right: str) -> float:
    left_key = _comparison_key(left)
    right_key = _comparison_key(right)
    if not left_key or not right_key:
        return 0.0
    return _weighted_similarity(left_key, right_key)


def _ocr_digits(text: str) -> str:
    return text.upper().translate(
        str.maketrans(
            {
                "O": "0",
                "Q": "0",
                "D": "0",
                "I": "1",
                "L": "1",
                "Z": "2",
                "S": "5",
                "G": "6",
                "B": "8",
            }
        )
    )


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _usable_region(text: str) -> bool:
    if not text:
        return False
    lowered = text.casefold()
    return not any(phrase in lowered for phrase in SUSPICIOUS_PHRASES)