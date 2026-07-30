"""
get_vocabulary.py

Run from wherever you keep it, pointing at the real training labels:

    python3 get_vocabulary.py

Reads ../../../data/train_labels.csv and outputs:
  1. vocab.json          -- possible values for each field, incl. inferred revoked sponsor ids
  2. row_reasons.csv      -- every row's case_id, actual adjudication, and a rule-derived reason
"""

import csv
import json
from collections import Counter, defaultdict

TRUTH_PATH = "../../data/train_labels.csv"
VOCAB_OUT = "vocab.json"
REASONS_OUT = "row_reasons.csv"

DISQUALIFYING_FLAGS = {"memory_tampering", "planetary_embargo", "active_warrant", "biohazard_red"}
REVIEW_ONLY_FLAGS = {"identity_conflict", "sponsor_mismatch", "illegible_biometrics", "rescinded_denial"}
KNOWN_REVOKED_SPONSORS_FROM_MANUAL = {"SPN-0007", "SPN-0139", "SPN-4040"}


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_name(full_name):
    parts = (full_name or "").strip().split()
    if not parts:
        return None, None
    if len(parts) == 1:
        return parts[0], None
    return parts[0], parts[-1]


def parse_flags(raw):
    raw = (raw or "").strip()
    if not raw or raw.lower() == "none":
        return []
    return [f.strip() for f in raw.split("|") if f.strip()]


def build_vocab(rows):
    first_names, last_names = Counter(), Counter()
    species_codes, home_worlds, purposes, sponsor_ids = Counter(), Counter(), Counter(), Counter()

    for r in rows:
        first, last = split_name(r.get("applicant_name"))
        if first:
            first_names[first] += 1
        if last:
            last_names[last] += 1
        if r.get("species_code"):
            species_codes[r["species_code"].strip()] += 1
        if r.get("home_world"):
            home_worlds[r["home_world"].strip()] += 1
        if r.get("declared_purpose"):
            purposes[r["declared_purpose"].strip()] += 1
        if r.get("sponsor_id"):
            sponsor_ids[r["sponsor_id"].strip()] += 1

    return {
        "first_names": sorted(first_names),
        "last_names": sorted(last_names),
        "species_codes": sorted(species_codes),
        "home_worlds": sorted(home_worlds),
        "declared_purposes": sorted(purposes),
        "sponsor_ids": sorted(sponsor_ids),
    }


def infer_embargoed_worlds(rows):
    worlds = set()
    for r in rows:
        if "planetary_embargo" in parse_flags(r.get("risk_flags")):
            hw = (r.get("home_world") or "").strip()
            if hw:
                worlds.add(hw)
    return worlds


def has_other_disqualifier(row, embargoed_worlds):
    flags = set(parse_flags(row.get("risk_flags")))
    if flags & DISQUALIFYING_FLAGS:
        return True
    if len(flags & REVIEW_ONLY_FLAGS) >= 2:
        return True
    if (row.get("visa_class") or "").strip() == "TRANSIT-7":
        return True
    if (row.get("fee_status") or "").strip() == "unpaid":
        return True
    if (row.get("home_world") or "").strip() in embargoed_worlds:
        return True
    if (row.get("sponsor_id") or "").strip() in KNOWN_REVOKED_SPONSORS_FROM_MANUAL:
        # DIP-1 doesn't require sponsor validity at all per the manual
        # ("An applicant needs a valid SPN-#### sponsor unless they are
        # applying under DIP-1") -- confirmed by MIB-000159, where a
        # normally-revoked sponsor (SPN-9090) was APPROVED specifically
        # because visa_class == DIP-1.
        if (row.get("visa_class") or "").strip() != "DIP-1":
            return True
    return False


def analyze_waived_non_dip1(rows):
    """Manual: 'waived: acceptable only for DIP-1 or a visible hardship
    waiver.' train_labels.csv has no hardship-waiver column, so this can't
    be checked directly -- but if 'waived + non-DIP-1' correlates strongly
    with DENIED anyway, that's evidence hardship waivers are rare/absent in
    this data and the combination itself is a useful signal."""
    matching = [r for r in rows
                if (r.get("fee_status") or "").strip() == "waived"
                and (r.get("visa_class") or "").strip() != "DIP-1"]
    outcome_counts = Counter((r.get("adjudication") or "").strip() for r in matching)
    total = len(matching)
    print(f"\nRows with fee_status=waived AND visa_class != DIP-1: {total}")
    if total:
        print(f"Outcome breakdown: {dict(outcome_counts)}")
        print(f"Denied fraction: {outcome_counts.get('DENIED', 0) / total:.2f}")


def diagnose_sponsor_repetition(rows):
    counts = Counter((r.get("sponsor_id") or "").strip() for r in rows if r.get("sponsor_id"))
    repeated = {sid: c for sid, c in counts.items() if c >= 2}
    print(f"Total distinct sponsor_ids: {len(counts)}")
    print(f"Sponsor_ids appearing 2+ times: {len(repeated)}")
    if repeated:
        print("Repeated sponsor_ids and counts:", repeated)
    else:
        print("No sponsor_id repeats at all -- ordinary sponsors are ~1-per-case, "
              "so a '2+ occurrences' threshold can never find anything. See "
              "unexplained_denials_single_occurrence below instead.")


def unexplained_denials_single_occurrence(rows):
    """Every DENIED row where no known field-based rule explains it, WITHOUT
    requiring the sponsor_id to repeat. If sponsor IDs are ~unique per case,
    this is the only way to surface suspects -- inspect these by hand."""
    embargoed_worlds = infer_embargoed_worlds(rows)
    suspects = []
    for r in rows:
        if (r.get("adjudication") or "").strip() != "DENIED":
            continue
        if has_other_disqualifier(r, embargoed_worlds):
            continue
        suspects.append({
            "case_id": r.get("case_id"),
            "sponsor_id": r.get("sponsor_id"),
            "visa_class": r.get("visa_class"),
            "fee_status": r.get("fee_status"),
            "risk_flags": r.get("risk_flags"),
        })
    return suspects


def infer_additional_revoked_sponsors(rows, frequency_threshold=5, min_denied_fraction=0.7):
    """Ordinary sponsor_ids are ~1-per-case; a handful of coincidental
    2x collisions are expected in a large random ID space. A sponsor_id
    appearing far more often than that (frequency_threshold) is very likely
    a deliberately reused 'trap' id, same as the 3 named in the manual --
    NOT proof by itself, but combined with a high denied_fraction it's a
    strong signal. Unlike a strict 'zero approved cases allowed' rule, this
    tolerates a case or two going the other way (e.g. a rescinded-denial
    override) without throwing out an otherwise-obvious revoked sponsor."""
    by_sponsor = defaultdict(list)
    for r in rows:
        sid = (r.get("sponsor_id") or "").strip()
        if sid:
            by_sponsor[sid].append(r)

    candidates = {}
    for sponsor_id, sponsor_rows in by_sponsor.items():
        if sponsor_id in KNOWN_REVOKED_SPONSORS_FROM_MANUAL:
            continue
        total = len(sponsor_rows)
        if total < frequency_threshold:
            continue

        outcome_counts = Counter((r.get("adjudication") or "").strip() for r in sponsor_rows)
        denied = outcome_counts.get("DENIED", 0)
        denied_fraction = denied / total

        if denied_fraction >= min_denied_fraction:
            candidates[sponsor_id] = {
                "total_occurrences": total,
                "outcome_breakdown": dict(outcome_counts),
                "denied_fraction": round(denied_fraction, 2),
            }

    return candidates


def reason_for_row(row, revoked_sponsors):
    """Best-effort explanation of why this row likely got its adjudication,
    using only fields present in train_labels.csv."""
    flags = set(parse_flags(row.get("risk_flags")))
    sponsor_id = (row.get("sponsor_id") or "").strip()
    visa_class = (row.get("visa_class") or "").strip()
    fee_status = (row.get("fee_status") or "").strip()

    disqualifying_hit = flags & DISQUALIFYING_FLAGS
    if disqualifying_hit:
        return f"Disqualifying risk flag: {sorted(disqualifying_hit)[0]}."

    if sponsor_id in revoked_sponsors and visa_class != "DIP-1":
        return f"Sponsor {sponsor_id} is revoked."

    if fee_status == "unpaid":
        return "Fee status unpaid with no visible waiver."

    if visa_class == "TRANSIT-7":
        return "Visa class TRANSIT-7: transit only, work authorization denied."

    if not sponsor_id and visa_class != "DIP-1":
        return "Sponsor ID missing and visa class is not DIP-1."

    if fee_status == "unknown":
        return "Fee status could not be determined."

    review_hits = sorted(flags & REVIEW_ONLY_FLAGS)
    if len(review_hits) >= 2:
        return f"Multiple review-only flags present: {'|'.join(review_hits)}."
    if len(review_hits) == 1:
        return f"Review-only flag present: {review_hits[0]}."

    return "clean"


def main():
    rows = load_rows(TRUTH_PATH)
    print(f"Loaded {len(rows)} rows from {TRUTH_PATH}")

    diagnose_sponsor_repetition(rows)
    analyze_waived_non_dip1(rows)
    suspects = unexplained_denials_single_occurrence(rows)
    print(f"\nUnexplained DENIED rows (no known rule fires), n={len(suspects)}:")
    for s in suspects:
        print(s)
    print()

    vocab = build_vocab(rows)
    vocab["revoked_sponsors_from_manual"] = sorted(KNOWN_REVOKED_SPONSORS_FROM_MANUAL)
    inferred = infer_additional_revoked_sponsors(rows)
    vocab["revoked_sponsors_inferred"] = inferred  # dict: sponsor_id -> {total_occurrences, outcome_breakdown, denied_fraction}

    all_revoked = KNOWN_REVOKED_SPONSORS_FROM_MANUAL | set(inferred.keys())

    with open(VOCAB_OUT, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    print(f"Wrote {VOCAB_OUT}")

    unexplained_count = 0
    with open(REASONS_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "adjudication", "reason", "explained_by_known_rule"])
        for r in rows:
            reason = reason_for_row(r, all_revoked)
            actual = (r.get("adjudication") or "").strip()
            # "clean" only correctly explains an APPROVED row. If actual is
            # DENIED or NEEDS_REVIEW but no field-based rule fired, that's
            # NOT evidence the row is clean -- it means the cause isn't
            # visible in this CSV at all (most likely a visible adjudicator
            # stamp/note on the PDF page, which this script can't see).
            # Don't mistake "clean" for an explanation in that case.
            explained = not (reason == "clean" and actual != "APPROVED")
            if not explained:
                unexplained_count += 1
                reason = (
                    "UNEXPLAINED by known field rules -- adjudication is "
                    f"{actual} but no rule fired. Check this case's PDF "
                    "for a visible adjudicator stamp/note, or an inferred "
                    "rule not yet modeled."
                )
            writer.writerow([r.get("case_id"), actual, reason, explained])
    print(f"Wrote {REASONS_OUT} ({unexplained_count} unexplained rows out of {len(rows)})")


if __name__ == "__main__":
    main()