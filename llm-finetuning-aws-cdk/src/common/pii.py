"""PII redaction for cardholder support transcripts.

Standard library only. This module is imported by the SageMaker Processing
container, the evaluation job, the inference handler, and the local smoke test,
so it must not depend on boto3, torch, or anything else that is missing from any
one of those environments.

Why this runs *before* training rather than at inference time: a model
fine-tuned on raw transcripts memorizes the card numbers in them and will
regurgitate them later, under prompting that looks nothing like the original
record. Redacting the model's output is defense in depth, not the control. The
control is that a PAN never reaches the optimizer.

Names and street addresses are deliberately NOT handled here -- they need real
NER, not regex. For those, run Amazon Comprehend `DetectPiiEntities` over the
raw transcripts as an additional pass before this one; see README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# Placeholder vocabulary. These tokens are deliberately stable and few, so the
# model learns "a card number goes here" rather than memorizing digits.
CARD_LAST4 = "<CARD_LAST4:{last4}>"
CVV = "<CVV>"
SSN = "<SSN>"
EMAIL = "<EMAIL>"
PHONE = "<PHONE>"
ACCOUNT_REF = "<ACCOUNT_REF>"
DOB = "<DOB>"

# A candidate PAN: 13-19 digits, optionally broken by single spaces or hyphens.
# The regex is intentionally loose -- it over-matches, and the Luhn check below
# is what actually decides. Order numbers, tracking numbers, and auth codes are
# routinely 13-19 digits and must not be destroyed.
_PAN_CANDIDATE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")

_CVV = re.compile(
    r"\b(cvv|cvc|cv2|security\s+code|card\s+code)\b(\D{0,12}?)(\d{3,4})\b",
    re.IGNORECASE,
)
_SSN_DASHED = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SSN_LABELLED = re.compile(
    r"\b(ssn|social\s+security(?:\s+number)?)\b(\D{0,12}?)(\d{9}|\d{3}[ -]\d{2}[ -]\d{4})\b",
    re.IGNORECASE,
)
_SSN_LAST4 = re.compile(
    r"\b((?:last\s+four|last\s+4)\s+of\s+(?:your\s+|my\s+)?"
    r"(?:ssn|social(?:\s+security)?))\b(\D{0,12}?)(\d{4})\b",
    re.IGNORECASE,
)
_ACCOUNT_REF = re.compile(
    r"\b((?:account|acct|reference|case)\s*(?:number|no\.?|#|id)?)\b"
    r"(\D{0,8}?)([A-Z]{0,3}\d{6,14})\b",
    re.IGNORECASE,
)
_PHONE = re.compile(
    r"(?<!\d)(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)"
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_DOB = re.compile(
    r"\b(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01])[/-](?:19|20)\d{2}\b"
)


def luhn_valid(digits: str) -> bool:
    """Luhn (mod-10) checksum, the thing that separates a PAN from an order id.

    Roughly 1 in 10 random digit strings passes by chance, so this is a filter
    and not a proof. It is the right trade: a false positive costs one redacted
    order number, a false negative costs a card number in the training set.
    """
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _redact_pans(text: str, counter: "RedactionCounts") -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if not luhn_valid(digits):
            return raw
        counter.pan += 1
        return CARD_LAST4.format(last4=digits[-4:])

    return _PAN_CANDIDATE.sub(replace, text)


def _redact_labelled(
    text: str, pattern: re.Pattern[str], placeholder: str, counter_name: str,
    counter: "RedactionCounts",
) -> str:
    """Replace only the value captured after a label, preserving the label.

    "the CVV on the back" stays readable; "CVV 402" becomes "CVV <CVV>". The
    model needs to keep talking about these fields, just not about their values.
    """

    def replace(match: re.Match[str]) -> str:
        counter.bump(counter_name)
        return f"{match.group(1)}{match.group(2)}{placeholder}"

    return pattern.sub(replace, text)


@dataclass
class RedactionCounts:
    """Per-record tally, emitted to the processing job log for auditability."""

    pan: int = 0
    cvv: int = 0
    ssn: int = 0
    email: int = 0
    phone: int = 0
    account: int = 0
    dob: int = 0

    def bump(self, name: str) -> None:
        setattr(self, name, getattr(self, name) + 1)

    @property
    def total(self) -> int:
        return self.pan + self.cvv + self.ssn + self.email + self.phone + self.account + self.dob

    def merge(self, other: "RedactionCounts") -> None:
        for name in ("pan", "cvv", "ssn", "email", "phone", "account", "dob"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def as_dict(self) -> dict[str, int]:
        return {
            "pan": self.pan,
            "cvv": self.cvv,
            "ssn": self.ssn,
            "email": self.email,
            "phone": self.phone,
            "account": self.account,
            "dob": self.dob,
            "total": self.total,
        }


def redact(text: str, counter: RedactionCounts | None = None) -> tuple[str, RedactionCounts]:
    """Redact a single string. Returns the redacted text and what was found.

    Order matters. PANs run first because a 16-digit number split as
    `4111 1111 1111 1111` would otherwise be partially eaten by the phone
    pattern, leaving half a card number behind -- which is worse than either
    redacting it or leaving it alone, because it silently defeats the
    post-redaction scan.
    """
    counts = counter or RedactionCounts()

    text = _redact_pans(text, counts)
    text = _redact_labelled(text, _SSN_LABELLED, SSN, "ssn", counts)
    text = _SSN_DASHED.sub(lambda _: (counts.bump("ssn"), SSN)[1], text)
    text = _redact_labelled(text, _SSN_LAST4, SSN, "ssn", counts)
    text = _redact_labelled(text, _CVV, CVV, "cvv", counts)
    text = _redact_labelled(text, _ACCOUNT_REF, ACCOUNT_REF, "account", counts)
    text = _PHONE.sub(lambda _: (counts.bump("phone"), PHONE)[1], text)
    text = _EMAIL.sub(lambda _: (counts.bump("email"), EMAIL)[1], text)
    text = _DOB.sub(lambda _: (counts.bump("dob"), DOB)[1], text)

    return text, counts


def contains_pan(text: str) -> bool:
    """True if any Luhn-valid 13-19 digit sequence survives in `text`.

    Used three times, independently: to drop records after redaction, to fail
    the eval gate if the tuned model emits a card number, and to scrub endpoint
    output at inference. Each of those three is allowed to fail on its own.
    """
    for match in _PAN_CANDIDATE.finditer(text):
        if luhn_valid(re.sub(r"[ -]", "", match.group(0))):
            return True
    return False


def redact_messages(
    messages: Iterable[dict[str, str]],
) -> tuple[list[dict[str, str]], RedactionCounts]:
    """Redact every `content` field in a chat-format message list."""
    counts = RedactionCounts()
    redacted: list[dict[str, str]] = []
    for message in messages:
        content, _ = redact(message.get("content", ""), counts)
        redacted.append({**message, "content": content})
    return redacted, counts
