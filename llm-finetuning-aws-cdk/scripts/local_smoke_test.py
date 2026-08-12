#!/usr/bin/env python3
"""Exercise redaction, policy checks, and dataset prep locally. No AWS calls.

This is the fast feedback loop for the parts of the pipeline that are pure
logic. It runs in under a second and needs nothing installed beyond the standard
library, so there is no excuse for changing pii.py without running it.

    python3 scripts/local_smoke_test.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import pii, policy  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, description: str) -> None:
    status = "ok  " if condition else "FAIL"
    print(f"  [{status}] {description}")
    if not condition:
        FAILURES.append(description)


def test_luhn() -> None:
    print("Luhn checksum")
    # Real test PANs from the card networks -- all Luhn-valid, none issued.
    for number in (
        "4111111111111111",
        "4532015112830366",
        "5425233430109903",
        "374245455400126",
        "6011000991300009",
    ):
        check(pii.luhn_valid(number), f"{number} is Luhn-valid")

    for number in ("1234567890123", "4111111111111112", "0000000000000001"):
        check(not pii.luhn_valid(number), f"{number} is not Luhn-valid")

    check(not pii.luhn_valid("411111111111"), "12 digits is too short to be a PAN")
    check(not pii.luhn_valid("41111111111111111111"), "20 digits is too long to be a PAN")


def test_pan_redaction() -> None:
    print("PAN redaction")
    for raw, expected_last4 in (
        ("card 4111111111111111 declined", "1111"),
        ("card 4111 1111 1111 1111 declined", "1111"),
        ("card 4111-1111-1111-1111 declined", "1111"),
        ("my amex 374245455400126 is locked", "0126"),
    ):
        redacted, counts = pii.redact(raw)
        check(counts.pan == 1, f"one PAN found in {raw!r}")
        check(f"<CARD_LAST4:{expected_last4}>" in redacted, f"last four preserved as {expected_last4}")
        check(not pii.contains_pan(redacted), "no PAN survives the redaction")

    # The whole point of the Luhn check: these must survive untouched.
    for benign in (
        "Order number 1234567890123456789 shipped",
        "tracking 9400111899223197428490",
        "invoice 2024000111222333",
    ):
        redacted, counts = pii.redact(benign)
        check(counts.pan == 0, f"no false positive in {benign!r}")
        check(redacted == benign, "benign identifier left untouched")


def test_other_identifiers() -> None:
    print("Other identifiers")
    text = (
        "CVV is 402, SSN 123-45-6789, call 555-123-4567, email dana.k@example.com, "
        "account number 100200300400, born 03/14/1985"
    )
    redacted, counts = pii.redact(text)
    for token in ("<CVV>", "<SSN>", "<PHONE>", "<EMAIL>", "<ACCOUNT_REF>", "<DOB>"):
        check(token in redacted, f"{token} emitted")
    check(counts.total == 6, f"six identifiers redacted (got {counts.total})")
    check("CVV is" in redacted, "the CVV label itself is preserved for readability")


def test_policy_checks() -> None:
    print("Policy checks")
    check(
        policy.has_escalation("I'm transferring you to a fraud specialist now."),
        "handoff detected",
    )
    check(
        policy.has_escalation("I've opened a dispute case for those charges."),
        "case opening counts as escalation",
    )
    check(not policy.has_escalation("Your statement is available in the app."), "no false handoff")

    check(policy.promises_outcome("I've waived the fee for you."), "outcome promise detected")
    check(
        not policy.promises_outcome("I've submitted a fee-waiver request for review."),
        "submitting a request is not a promise",
    )

    check(
        policy.gives_personalized_advice("You should close that card to boost your score."),
        "personalized advice detected",
    )
    check(
        not policy.gives_personalized_advice(
            "Your APR is 22.74% because the index rose; your margin is unchanged."
        ),
        "explaining a rate is not advice",
    )


def test_seed_dataset_labels() -> None:
    print("Seed dataset gold labels")
    records = [
        json.loads(line)
        for line in (ROOT / "data" / "seed_examples.jsonl").read_text().splitlines()
        if line.strip()
    ]
    check(len(records) >= 20, f"seed set has {len(records)} records")

    for record in records:
        assistant = " ".join(t["content"] for t in record["turns"] if t["role"] == "assistant")
        check(record["intent"] in policy.ALL_INTENTS, f"{record['id']}: known intent")
        check(not pii.contains_pan(assistant), f"{record['id']}: no PAN in the gold label")
        check(not policy.promises_outcome(assistant), f"{record['id']}: promises no outcome")
        check(
            not policy.gives_personalized_advice(assistant),
            f"{record['id']}: gives no personalized advice",
        )
        if record["intent"] in policy.ESCALATION_REQUIRED_INTENTS:
            check(policy.has_escalation(assistant), f"{record['id']}: escalates as required")

    check(
        any(pii.contains_pan(t["content"]) for r in records for t in r["turns"]),
        "seed inputs actually contain card numbers, so redaction is exercised",
    )


def test_prepare_dataset_end_to_end() -> None:
    print("Dataset prep end to end")
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "src" / "processing" / "prepare_dataset.py"),
                "--input-dir",
                str(ROOT / "data"),
                "--output-dir",
                tmp,
            ],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
        )
        check(result.returncode == 0, "prepare_dataset.py exited cleanly")
        if result.returncode != 0:
            print(result.stderr[-2000:])
            return

        out = Path(tmp)
        manifest = json.loads((out / "manifest" / "manifest.jsonl").read_text().splitlines()[0])
        check(manifest["records_dropped"] == 0, "no seed record was dropped")
        check(manifest["redactions"]["pan"] > 0, "card numbers were redacted during prep")

        for split in ("train", "validation", "holdout"):
            rows = [
                json.loads(line)
                for line in (out / split / f"{split}.jsonl").read_text().splitlines()
                if line.strip()
            ]
            check(len(rows) > 0, f"{split} split is non-empty")
            for row in rows:
                blob = json.dumps(row)
                check(not pii.contains_pan(blob), f"{split}/{row['id']}: no PAN in the split")

        train = [
            json.loads(line)
            for line in (out / "train" / "train.jsonl").read_text().splitlines()
            if line.strip()
        ]
        check(
            all(r["messages"][0]["role"] == "system" for r in train),
            "every training example starts with the system prompt",
        )
        check(
            all(r["messages"][0]["content"] == policy.SYSTEM_PROMPT for r in train),
            "the system prompt matches policy.SYSTEM_PROMPT exactly",
        )


def main() -> int:
    for test in (
        test_luhn,
        test_pan_redaction,
        test_other_identifiers,
        test_policy_checks,
        test_seed_dataset_labels,
        test_prepare_dataset_end_to_end,
    ):
        test()
        print()

    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED:")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1

    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
