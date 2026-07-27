from mib_pipeline.models import PageType


def classify_page(text: str) -> PageType:
    text_upper = text.upper()

    if "MIB FEE RECEIPT" in text_upper:
        return PageType.FEE_RECEIPT

    if "PLANETARY REGISTRY EXTRACT" in text_upper:
        return PageType.REGISTRY

    if "FORM I-8090" in text_upper:
        return PageType.INTAKE

    if "FORM B-13" in text_upper:
        return PageType.BIOMETRIC

    if "SPONSOR ATTESTATION" in text_upper:
        return PageType.SPONSOR_ATTESTATION

    if "MANUAL ADJUDICATOR NOTE" in text_upper:
        return PageType.ADJUDICATOR_NOTE

    return PageType.UNKNOWN