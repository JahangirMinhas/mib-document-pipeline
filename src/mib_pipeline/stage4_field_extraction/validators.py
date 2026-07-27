from __future__ import annotations

import re
from datetime import date


CASE_ID_PATTERN = re.compile(r"^MIB-\d{6}$", re.IGNORECASE)
SPONSOR_ID_PATTERN = re.compile(r"^SPN-\d{4}$", re.IGNORECASE)

VISA_CLASSES = {
    "XW-1",
    "XW-2",
    "DIP-1",
    "MED-3",
    "TRANSIT-7",
}

FEE_STATUSES = {
    "paid",
    "waived",
    "unpaid",
    "unknown",
}


def valid_date(value: str) -> bool:
    try:
        date.fromisoformat(value.strip())
        return True
    except ValueError:
        return False


def is_valid_value(
    field: str,
    value: str,
) -> bool:
    value = value.strip()

    if not value:
        return False

    if field == "case_id":
        return bool(CASE_ID_PATTERN.fullmatch(value))

    if field == "sponsor_id":
        return bool(SPONSOR_ID_PATTERN.fullmatch(value))

    if field == "visa_class":
        return value.upper() in VISA_CLASSES

    if field == "arrival_date":
        return valid_date(value)

    if field == "fee_status":
        return value.lower() in FEE_STATUSES

    # These fields are less structurally constrained.
    if field in {
        "applicant_name",
        "species_code",
        "home_world",
        "declared_purpose",
        "risk_flags",
    }:
        return len(value) >= 2

    return False