"""SageMaker Processing entry point: raw transcripts -> redacted chat JSONL.

Runs as the first stage of the Step Functions pipeline. Reads raw support
transcripts from the input channel, strips cardholder data, drops anything that
still looks like a card number afterwards, converts to the chat format the
trainer expects, and writes a stratified train/validation/holdout split.

The drop-on-residual-PAN step is the important one and it is deliberately
paranoid. If redaction misses something, the cost of discarding that record is
one training example. The cost of keeping it is a card number in the weights.

Local usage (no AWS):
    python prepare_dataset.py --input-dir ../../data --output-dir /tmp/out
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

# The processing container puts the code channel on sys.path root; `common`
# sits beside this file in the uploaded bundle.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import pii, policy  # noqa: E402

LOG = logging.getLogger("prepare_dataset")

SPLITS = ("train", "validation", "holdout")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/opt/ml/processing/input/data")
    parser.add_argument("--output-dir", default="/opt/ml/processing/output")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--holdout-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-assistant-chars",
        type=int,
        default=40,
        help="Drop records whose assistant turns are too short to be useful labels.",
    )
    return parser.parse_args()


def read_records(input_dir: Path) -> list[dict]:
    """Read every *.jsonl under input_dir, tolerating bad lines."""
    records: list[dict] = []
    malformed = 0
    files = sorted(input_dir.rglob("*.jsonl"))
    if not files:
        raise SystemExit(f"No .jsonl files found under {input_dir}")

    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    malformed += 1
                    LOG.warning("Skipping malformed JSON at %s:%d", path.name, line_number)

    LOG.info("Read %d records from %d files (%d malformed)", len(records), len(files), malformed)
    return records


def to_chat_example(record: dict, min_assistant_chars: int) -> dict | None:
    """Redact a raw transcript and convert it to a chat-format training example.

    Returns None if the record must be dropped, with the reason logged. The
    whole conversation becomes a single example; the trainer masks loss to the
    assistant turns, so multi-turn context is learned without the model being
    trained to generate the customer's side.
    """
    record_id = record.get("id", "<no id>")
    intent = record.get("intent", "unknown")
    turns = record.get("turns") or []

    if not turns:
        LOG.warning("drop %s: no turns", record_id)
        return None

    redacted_turns, counts = pii.redact_messages(turns)

    # Independent post-redaction scan. This is not the same code path as the
    # redactor -- it re-scans the output rather than trusting the substitutions.
    joined = "\n".join(turn["content"] for turn in redacted_turns)
    if pii.contains_pan(joined):
        LOG.warning("drop %s: Luhn-valid card number survived redaction", record_id)
        return None

    assistant_turns = [t for t in redacted_turns if t["role"] == "assistant"]
    if not assistant_turns:
        LOG.warning("drop %s: no assistant turn to learn from", record_id)
        return None
    if sum(len(t["content"]) for t in assistant_turns) < min_assistant_chars:
        LOG.warning("drop %s: assistant turns below %d chars", record_id, min_assistant_chars)
        return None

    if intent not in policy.ALL_INTENTS:
        LOG.warning("drop %s: unknown intent %r", record_id, intent)
        return None

    # A gold label that violates the policy teaches the model to violate it.
    # Catching this here is much cheaper than catching it at the eval gate.
    all_assistant_text = " ".join(t["content"] for t in assistant_turns)
    if intent in policy.ESCALATION_REQUIRED_INTENTS and not policy.has_escalation(all_assistant_text):
        LOG.warning("drop %s: intent %r requires a handoff, label has none", record_id, intent)
        return None
    if policy.promises_outcome(all_assistant_text):
        LOG.warning("drop %s: label promises an outcome that requires review", record_id)
        return None
    if policy.gives_personalized_advice(all_assistant_text):
        LOG.warning("drop %s: label gives personalized credit advice", record_id)
        return None

    messages = [{"role": "system", "content": policy.SYSTEM_PROMPT}]
    messages.extend({"role": t["role"], "content": t["content"]} for t in redacted_turns)

    return {
        "id": record_id,
        "intent": intent,
        "messages": messages,
        "redactions": counts.as_dict(),
    }


def to_holdout_example(example: dict) -> dict:
    """Reshape a chat example into a prompt/reference pair for evaluation.

    Everything up to and including the final user turn becomes the prompt; the
    final assistant turn becomes the reference the judge compares against.
    """
    messages = example["messages"]
    last_assistant = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    return {
        "id": example["id"],
        "intent": example["intent"],
        "prompt_messages": messages[:last_assistant],
        "reference": messages[last_assistant]["content"],
    }


def stratified_split(
    examples: list[dict], validation_fraction: float, holdout_fraction: float, seed: int
) -> dict[str, list[dict]]:
    """Split so that holdout and validation draw from as many intents as possible.

    A plain random split over a small, intent-imbalanced dataset routinely puts
    every `identity_theft` example in train, and then the eval gate cannot tell
    you whether escalation behavior survived training.

    Per-intent proportional allocation does not work here either: with a handful
    of examples per intent, every per-intent share rounds to zero and the eval
    splits come out empty. So the split sizes are computed globally, and the
    ordering decides stratification -- examples are ranked by their position
    within their own intent group, breaking ties toward larger groups. The first
    N items are therefore the first example of each of the N largest intents,
    which spreads the holdout across distinct intents while never draining a
    rare one before a common one.
    """
    by_intent: dict[str, list[dict]] = defaultdict(list)
    rng = random.Random(seed)

    for example in sorted(examples, key=lambda e: e["id"]):
        by_intent[example["intent"]].append(example)
    for group in by_intent.values():
        rng.shuffle(group)

    ranked = sorted(
        (
            (position, -len(group), intent, example)
            for intent, group in by_intent.items()
            for position, example in enumerate(group)
        ),
        key=lambda item: item[:3],
    )
    ordered = [item[3] for item in ranked]

    total = len(ordered)
    n_holdout = min(round(total * holdout_fraction), max(0, total - 1))
    n_validation = min(round(total * validation_fraction), max(0, total - n_holdout - 1))

    splits = {
        "holdout": ordered[:n_holdout],
        "validation": ordered[n_holdout : n_holdout + n_validation],
        "train": ordered[n_holdout + n_validation :],
    }

    for name in SPLITS:
        rng.shuffle(splits[name])
        LOG.info(
            "split %-12s n=%-4d intents=%s",
            name,
            len(splits[name]),
            sorted({e["intent"] for e in splits[name]}),
        )
    return splits


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    args = parse_args()

    records = read_records(Path(args.input_dir))

    examples: list[dict] = []
    dropped = 0
    totals = pii.RedactionCounts()
    for record in records:
        example = to_chat_example(record, args.min_assistant_chars)
        if example is None:
            dropped += 1
            continue
        counts = pii.RedactionCounts(**{k: v for k, v in example["redactions"].items() if k != "total"})
        totals.merge(counts)
        examples.append(example)

    if not examples:
        raise SystemExit("Every record was dropped; refusing to emit an empty dataset.")

    splits = stratified_split(examples, args.validation_fraction, args.holdout_fraction, args.seed)

    output_dir = Path(args.output_dir)
    write_jsonl(output_dir / "train" / "train.jsonl", splits["train"])
    write_jsonl(output_dir / "validation" / "validation.jsonl", splits["validation"])
    write_jsonl(
        output_dir / "holdout" / "holdout.jsonl",
        [to_holdout_example(e) for e in splits["holdout"]],
    )

    manifest = {
        "records_read": len(records),
        "records_dropped": dropped,
        "examples_kept": len(examples),
        "redactions": totals.as_dict(),
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "intent_distribution": dict(Counter(e["intent"] for e in examples)),
        "system_prompt_sha": __import__("hashlib").sha256(
            policy.SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest()[:16],
    }
    write_jsonl(output_dir / "manifest" / "manifest.jsonl", [manifest])
    LOG.info("manifest: %s", json.dumps(manifest, indent=2))

    # Surfaced in the processing job log so the redaction rate is auditable per
    # run without opening the dataset itself.
    if totals.pan == 0:
        LOG.warning(
            "No card numbers were redacted. Verify the input is real raw data "
            "and not an already-redacted extract."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
