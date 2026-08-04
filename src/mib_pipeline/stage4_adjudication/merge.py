from __future__ import annotations

from collections import Counter
from datetime import date

from mib_pipeline.models import PageType

from .extraction import _vocab


TRUST_TIER: dict[PageType, int] = {
    PageType.ADJUDICATOR_NOTE: 0,
    PageType.INTAKE: 1,
    PageType.FEE_RECEIPT: 2,
    PageType.BIOMETRIC: 3,
    PageType.SPONSOR_ATTESTATION: 4,
    PageType.REGISTRY: 5,
    PageType.UNKNOWN: 6,
}

INTERNAL_FIELDS = {
    "case_id",
    "_page_case_id",
    "_page_case_relation",
}

STALE_DAYS_THRESHOLD = 180
# FIELD_MANUAL.md: "XW-1: short-term technical work, max 30 Earth days."
# Tried a 30-day override for XW-1 and confirmed against the real 1000-case
# run it does exactly what the earlier train_labels.csv check predicted it
# would: of 73 XW-1 cases it flagged DENIED, only 14 were truly DENIED (35
# were APPROVED, 24 NEEDS_REVIEW) -- 81% wrong, vs. the plain 180-day
# threshold getting XW-2/MED-3 right 12/14 times in the same run. Reverted;
# the flat 180-day threshold already matches XW-1's real denial pattern
# (flat ~8-13% from 0-180 days, then 100% at 180+, same as every other
# visa class -- no genuine 30-day cutoff in the labeled outcomes).
STALE_DAYS_THRESHOLD_BY_VISA: dict[str, int] = {}


def merge_fields(
    case_id: str,
    page_fields: list[tuple[PageType, dict[str, str]]],
) -> dict[str, str]:
    case_id = case_id.upper()
    kept = _drop_decoy_pages(case_id, page_fields)

    keys = {
        key
        for _, fields in kept
        for key in fields
        if key not in INTERNAL_FIELDS and not key.startswith("_")
    }

    merged: dict[str, str] = {
        "case_id": case_id,
    }

    for key in keys:
        candidates = [
            (page_type, fields[key])
            for page_type, fields in kept
            if key in fields and fields[key]
        ]

        if not candidates:
            continue

        if key == "risk_flags":
            merged[key] = _merge_risk_flags(candidates)
        else:
            merged[key] = _pick_winner(candidates)

    embargo_flag = _embargo_flag(merged)
    if embargo_flag is not None:
        flags = _parse_risk_flags(merged.get("risk_flags", ""))
        flags.add(embargo_flag)
        merged["risk_flags"] = _serialize_risk_flags(flags)

    merged["is_stale"] = "true" if _is_stale(merged) else "false"

    return merged


def _drop_decoy_pages(
    case_id: str,
    page_fields: list[tuple[PageType, dict[str, str]]],
) -> list[tuple[PageType, dict[str, str]]]:
    kept: list[tuple[PageType, dict[str, str]]] = []

    for page_type, fields in page_fields:
        relation = fields.get("_page_case_relation", "").casefold()
        observed_case_id = fields.get("_page_case_id")

        if relation == "foreign":
            continue

        if observed_case_id is not None:
            observed_case_id = observed_case_id.upper()

            if observed_case_id != case_id:
                continue

        kept.append((page_type, fields))

    return kept


def _pick_winner(
    candidates: list[tuple[PageType, str]],
) -> str:
    best_tier = min(
        TRUST_TIER.get(page_type, TRUST_TIER[PageType.UNKNOWN])
        for page_type, _ in candidates
    )

    top_values = [
        value
        for page_type, value in candidates
        if TRUST_TIER.get(page_type, TRUST_TIER[PageType.UNKNOWN])
        == best_tier
    ]

    counts = Counter(top_values)
    highest_count = max(counts.values())

    tied = {
        value
        for value, count in counts.items()
        if count == highest_count
    }

    for value in top_values:
        if value in tied:
            return value

    return top_values[0]


def _merge_risk_flags(
    candidates: list[tuple[PageType, str]],
) -> str:
    flags: set[str] = set()

    for _, value in candidates:
        flags.update(_parse_risk_flags(value))

    return _serialize_risk_flags(flags)


def _parse_risk_flags(value: str) -> set[str]:
    return {
        token.strip()
        for token in value.replace(",", "|").split("|")
        if token.strip() and token.strip().casefold() != "none"
    }


def _serialize_risk_flags(flags: set[str]) -> str:
    if not flags:
        return "none"

    known_order = tuple(_vocab().get("risk_flags", ()))

    ordered = [
        flag
        for flag in known_order
        if flag in flags
    ]

    extras = sorted(flags.difference(ordered))

    return "|".join(ordered + extras)


def _embargo_flag(fields: dict[str, str]) -> str | None:
    embargoed_worlds = _vocab().get("embargoed_worlds", {})

    if fields.get("home_world") in embargoed_worlds:
        return "planetary_embargo"

    return None


def _is_stale(fields: dict[str, str]) -> bool:
    if fields.get("visa_class") == "DIP-1":
        return False

    try:
        receipt = date.fromisoformat(fields["packet_receipt_date"])
        arrival = date.fromisoformat(fields["arrival_date"])
    except (KeyError, TypeError, ValueError):
        return False

    threshold = STALE_DAYS_THRESHOLD_BY_VISA.get(fields.get("visa_class", ""), STALE_DAYS_THRESHOLD)
    return (receipt - arrival).days > threshold