"""Fail CI if an RFC 0023 vector is missing, duplicated, skipped, or failed."""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("junit", type=Path)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/training_corpus/v1/vectors.json"
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != "73b323a0cd455aded2d66c12edbc5b045ffad8612e22972d9b37effeb0961508":
        parser.exit(1, "RFC 0023 vector fixture checksum mismatch\n")
    expected = Counter(row["case_id"] for row in json.loads(content)["cases"])
    found = Counter()
    failed = []
    for testcase in ET.parse(args.junit).iter("testcase"):
        if not testcase.get("classname", "").endswith("test_training_corpus_vectors"):
            continue
        match = re.fullmatch(r"test_rfc_vector\[([A-Z]\d{2})\]", testcase.get("name", ""))
        if match:
            found[match[1]] += 1
            if any(child.tag in {"failure", "error", "skipped"} for child in testcase):
                failed.append(match[1])
    if found != expected or failed:
        parser.exit(1, f"Missing: {expected - found}; unexpected or duplicated: {found - expected}; failed: {failed}\n")
    print(f"Verified all {sum(found.values())} RFC 0023 vector results")


if __name__ == "__main__":
    main()
