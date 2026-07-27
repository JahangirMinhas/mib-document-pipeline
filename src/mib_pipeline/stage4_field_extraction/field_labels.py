FIELD_LABELS: dict[str, tuple[str, ...]] = {
    "case_id": (
        "case id",
    ),

    "applicant_name": (
        "applicant",
        "registry name",
    ),

    "species_code": (
        "species code",
        "species match",
    ),

    "home_world": (
        "home world",
    ),

    "visa_class": (
        "visa class",
    ),

    "sponsor_id": (
        "sponsor id",
        "sponsor",
    ),

    "arrival_date": (
        "arrival date",
    ),

    "declared_purpose": (
        "declared purpose",
        "purpose",
    ),

    "risk_flags": (
        "observed flags",
        "risk flags",
    ),

    "fee_status": (
        "fee status",
    ),
}


def normalize_label(text: str) -> str:
    return " ".join(
        text.lower()
        .replace(":", "")
        .strip()
        .split()
    )


def get_field_for_label(text: str) -> str | None:
    normalized = normalize_label(text)

    for field, labels in FIELD_LABELS.items():
        if normalized in labels:
            return field

    return None


def is_field_label(text: str) -> bool:
    return get_field_for_label(text) is not None