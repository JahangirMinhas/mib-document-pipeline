"""
get_vocabulary.py

Run with cwd=src/ (one level up from this file's own tools/ directory):

    cd src && python tools/get_vocabulary.py

Reads ../../data/train_labels.csv (relative to cwd=src/, i.e.
mib-document-pipeline's sibling data/ dir) and writes
mib_pipeline/stage4_adjudication/vocab.json -- the closed-vocabulary lists
and revoked-sponsor/embargoed-world data that stage4_adjudication imports
at runtime.
"""

import csv
import json
from collections import Counter, defaultdict

TRUTH_PATH = "../../data/train_labels.csv"
VOCAB_OUT = "mib_pipeline/stage4_adjudication/vocab.json"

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
    risk_flags, visa_classes, fee_statuses, adjudicator_findings = Counter(), Counter(), Counter(), Counter()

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
        if r.get("visa_class"):
            visa_classes[r["visa_class"].strip()] += 1
        if r.get("fee_status"):
            fee_statuses[r["fee_status"].strip()] += 1
        if r.get("adjudication"):
            adjudicator_findings[r["adjudication"].strip()] += 1
        for flag in parse_flags(r.get("risk_flags")):
            risk_flags[flag] += 1

    return {
        "first_names": sorted(first_names),
        "last_names": sorted(last_names),
        "species_codes": sorted(species_codes),
        "home_worlds": sorted(home_worlds),
        "declared_purposes": sorted(purposes),
        "sponsor_ids": sorted(sponsor_ids),
        "risk_flags": sorted(risk_flags),
        "visa_classes": sorted(visa_classes),
        "fee_statuses": sorted(fee_statuses),
        "adjudicator_findings": sorted(adjudicator_findings),
    }


def infer_embargoed_worlds(rows, frequency_threshold=10, min_embargo_fraction=0.9):
    """Every home_world picks up the planetary_embargo flag by sheer chance
    occasionally (~1-5 times out of 75-90 occurrences each, across nearly
    every world in the data) -- that background rate is not a real signal.
    Same statistical shape as sponsor revocation: a world flagged *every*
    time it appears, well above that noise floor, is a deliberately-reused
    trap, not coincidence. Confirmed in this dataset: two worlds sit at
    100% (18/18 and 32/32) while every other world sits at <=6.5% -- a
    threshold anywhere between those two cleanly separates them, so this
    doesn't hinge on a finely-tuned cutoff."""
    by_world = defaultdict(list)
    for r in rows:
        hw = (r.get("home_world") or "").strip()
        if hw:
            by_world[hw].append(r)

    candidates = {}
    for world, world_rows in by_world.items():
        total = len(world_rows)
        if total < frequency_threshold:
            continue
        embargoed = sum(1 for r in world_rows if "planetary_embargo" in parse_flags(r.get("risk_flags")))
        embargo_fraction = embargoed / total
        if embargo_fraction >= min_embargo_fraction:
            candidates[world] = {
                "total_occurrences": total,
                "embargoed_occurrences": embargoed,
                "embargo_fraction": round(embargo_fraction, 2),
            }
    return candidates


def infer_sponsor_exempt_embargoed_worlds(rows, frequency_threshold=30, min_denied_fraction=0.9, max_dip1_denied_fraction=0.3):
    """A second embargo shape distinct from infer_embargoed_worlds: those
    worlds deny regardless of visa class and are always risk-flagged.
    Confirmed by direct adjudicator notes ("Embargo home world: Wolf-1061c")
    that this one isn't in that list at all -- it denies only when a
    sponsor is required (i.e. non-DIP-1), and the risk_flags field never
    signals it (~6% flag presence, same background noise every other world
    has). Wolf-1061c: 51/51 non-DIP-1 cases denied, but only 5/26 DIP-1
    cases denied (all independently explained by other flags) -- the
    embargo evaporates exactly where the manual says sponsor requirements
    do."""
    by_world = defaultdict(list)
    for r in rows:
        hw = (r.get("home_world") or "").strip()
        if hw:
            by_world[hw].append(r)

    candidates = {}
    for world, world_rows in by_world.items():
        non_dip1 = [r for r in world_rows if r.get("visa_class") != "DIP-1"]
        dip1 = [r for r in world_rows if r.get("visa_class") == "DIP-1"]
        if len(non_dip1) < frequency_threshold:
            continue

        non_dip1_denied_fraction = sum(1 for r in non_dip1 if r.get("adjudication") == "DENIED") / len(non_dip1)
        dip1_denied_fraction = (
            sum(1 for r in dip1 if r.get("adjudication") == "DENIED") / len(dip1) if dip1 else 0.0
        )
        if non_dip1_denied_fraction >= min_denied_fraction and dip1_denied_fraction <= max_dip1_denied_fraction:
            candidates[world] = {
                "non_dip1_occurrences": len(non_dip1),
                "non_dip1_denied_fraction": round(non_dip1_denied_fraction, 2),
                "dip1_occurrences": len(dip1),
                "dip1_denied_fraction": round(dip1_denied_fraction, 2),
            }
    return candidates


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


def main():
    rows = load_rows(TRUTH_PATH)
    print(f"Loaded {len(rows)} rows from {TRUTH_PATH}")

    vocab = build_vocab(rows)

    inferred = infer_additional_revoked_sponsors(rows)
    vocab["revoked_sponsors_from_manual"] = sorted(KNOWN_REVOKED_SPONSORS_FROM_MANUAL)
    vocab["revoked_sponsors_inferred"] = inferred  # dict: sponsor_id -> {total_occurrences, outcome_breakdown, denied_fraction}
    # One ready-to-use combined list -- callers that just need "is this a
    # revoked sponsor" shouldn't have to know it comes from two sources.
    vocab["revoked_sponsors"] = sorted(KNOWN_REVOKED_SPONSORS_FROM_MANUAL | set(inferred))

    vocab["embargoed_worlds"] = infer_embargoed_worlds(rows)  # dict: home_world -> {total_occurrences, embargoed_occurrences, embargo_fraction}
    vocab["embargoed_worlds_dip1_exempt"] = infer_sponsor_exempt_embargoed_worlds(rows)  # dict: home_world -> {non_dip1_occurrences, non_dip1_denied_fraction, dip1_occurrences, dip1_denied_fraction}

    with open(VOCAB_OUT, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    print(f"Wrote {VOCAB_OUT}")
    print(f"  revoked sponsors: {len(vocab['revoked_sponsors'])} total "
          f"({len(vocab['revoked_sponsors_from_manual'])} from manual, {len(inferred)} inferred)")
    print(f"  embargoed worlds: {sorted(vocab['embargoed_worlds'])}")


if __name__ == "__main__":
    main()
