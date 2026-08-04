from __future__ import annotations

import re

from .extraction import _vocab


VALID_FINDINGS = frozenset({"APPROVED", "DENIED", "NEEDS_REVIEW"})

DISQUALIFYING_RISK_FLAGS = frozenset(
    {
        "memory_tampering",
        "planetary_embargo",
        "active_warrant",
        "biohazard_red",
    }
)

REVIEW_RISK_FLAGS = frozenset(
    {
        "identity_conflict",
        "sponsor_mismatch",
        "illegible_biometrics",
        "rescinded_denial",
    }
)

SPONSOR_ID_RE = re.compile(r"^SPN-\d{4}$")
MISSING_SPONSOR_VALUES = frozenset({"", "none", "unknown", "SPN-0000"})


def _revoked_sponsors() -> frozenset[str]:
    return frozenset(
        str(value)
        for value in _vocab().get("revoked_sponsors", ())
    )


def _sponsor_exempt_embargoed_worlds() -> frozenset[str]:
    return frozenset(
        str(value)
        for value in _vocab().get(
            "embargoed_worlds_dip1_exempt",
            (),
        )
    )


def _normalize_finding(value: str | None) -> str:
    return (
        str(value or "")
        .strip()
        .upper()
        .replace("-", "_")
        .replace(" ", "_")
    )


def _parse_flags(value: str | None) -> set[str]:
    raw = str(value or "").strip().casefold()

    if raw in {"", "none", "null", "unknown"}:
        return set()

    return {
        part.strip()
        for part in re.split(r"[|,]", raw)
        if part.strip() and part.strip() != "none"
    }


def _is_true(value: str | None) -> bool:
    return str(value or "").strip().casefold() in {
        "true",
        "1",
        "yes",
        "y",
    }


def _valid_sponsor_id(value: str | None) -> bool:
    sponsor_id = str(value or "").strip().upper()

    if sponsor_id in MISSING_SPONSOR_VALUES:
        return False

    return SPONSOR_ID_RE.fullmatch(sponsor_id) is not None


def _has_valid_dip_waiver(
    fields: dict[str, str],
) -> bool:
    return (
        fields.get("visa_class") == "DIP-1"
        and fields.get("fee_status") == "waived"
        and fields.get("waiver_code") == "DIP-WAIVER"
    )


def _has_visible_hardship_waiver(
    fields: dict[str, str],
) -> bool:
    return _is_true(fields.get("hardship_waiver"))


# Confidence values below are calibrated to each branch's measured accuracy
# on the 1000-case training run (not intuition) -- the scorer's Brier term is
# (confidence - is_correct)**2 per case, which is minimized exactly when
# confidence == that branch's true hit rate. Branches with a small sample
# (n<20) are shrunk toward the branch above/below rather than set to the
# raw (noisy) empirical fraction.
def adjudicate_case(
    fields: dict[str, str],
) -> tuple[str, float]:
    finding = _normalize_finding(
        fields.get("adjudicator_finding")
    )

    if finding in VALID_FINDINGS:
        return finding, 0.99

    flags = _parse_flags(fields.get("risk_flags"))
    visa_class = fields.get("visa_class")
    fee_status = fields.get("fee_status")
    waiver_code = fields.get("waiver_code")
    sponsor_id = fields.get("sponsor_id")
    home_world = fields.get("home_world")

    sponsor_required = visa_class != "DIP-1"
    valid_sponsor = _valid_sponsor_id(sponsor_id)
    hardship_waiver = _has_visible_hardship_waiver(
        fields
    )
    valid_dip_waiver = _has_valid_dip_waiver(fields)

    if flags & DISQUALIFYING_RISK_FLAGS:
        return "DENIED", 0.98

    if visa_class == "TRANSIT-7":
        return "DENIED", 0.96

    if fee_status == "unpaid" and not hardship_waiver:
        return "DENIED", 0.94

    if (
        sponsor_required
        and valid_sponsor
        and sponsor_id in _revoked_sponsors()
    ):
        return "DENIED", 0.97

    if (
        sponsor_required
        and home_world
        in _sponsor_exempt_embargoed_worlds()
    ):
        return "DENIED", 0.70

    if fields.get("is_stale") == "true":
        return "DENIED", 0.90

    if (
        fee_status == "waived"
        and not valid_dip_waiver
        and not hardship_waiver
    ):
        return "NEEDS_REVIEW", 0.40

    if (
        waiver_code == "DIP-WAIVER"
        and not valid_dip_waiver
    ):
        return "NEEDS_REVIEW", 0.60

    if waiver_code and fee_status != "waived":
        return "NEEDS_REVIEW", 0.40

    if sponsor_required and not valid_sponsor:
        return "NEEDS_REVIEW", 0.25

    if not fields.get("risk_flags"):
        return "NEEDS_REVIEW", 0.35

    if not fee_status or fee_status == "unknown":
        return "NEEDS_REVIEW", 0.46

    if flags & REVIEW_RISK_FLAGS:
        return "NEEDS_REVIEW", 0.80

    required_fields = {
        "applicant_name",
        "home_world",
        "visa_class",
        "arrival_date",
        "declared_purpose",
    }

    if any(
        not fields.get(field)
        for field in required_fields
    ):
        return "NEEDS_REVIEW", 0.65

    return "APPROVED", 0.90