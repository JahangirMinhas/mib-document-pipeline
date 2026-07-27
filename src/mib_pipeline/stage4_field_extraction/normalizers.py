from __future__ import annotations


def normalize_value(
    field: str,
    value: str,
) -> str:
    value = " ".join(value.strip().split())

    if field in {
        "case_id",
        "sponsor_id",
        "visa_class",
        "species_code",
    }:
        return value.upper()

    if field == "fee_status":
        return value.lower()

    if field == "risk_flags":   
        if value.lower() == "none":
            return "none"

        flags = [
            flag.strip().lower()
            for flag in value.replace(",", "|").split("|")
            if flag.strip()
        ]

        return "|".join(flags)

    return value