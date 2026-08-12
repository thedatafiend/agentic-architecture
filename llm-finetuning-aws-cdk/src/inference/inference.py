"""SageMaker inference handler for the fine-tuned card-support model.

Copied into `code/inference.py` inside the model artifact by train.py, which is
where the HuggingFace inference container looks for it.

This handler re-applies output redaction. That is deliberately redundant with
the training-time redaction in the processing job -- the point is that a card
number reaching a caller requires both the pre-training scrub and this one to
fail, and they fail for different reasons. Bedrock Guardrails, applied by the
calling application, is the third layer.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import pii, policy  # noqa: E402

LOG = logging.getLogger("inference")

DEFAULT_GENERATION = {
    "max_new_tokens": 512,
    "temperature": 0.2,
    "top_p": 0.9,
    "do_sample": True,
    "repetition_penalty": 1.05,
}

# A blanket refusal is a bad customer experience, but emitting a card number is
# worse. If the redactor had to fire on the model's own output, the response is
# replaced rather than patched, because a model that produced one PAN is not
# trustworthy about the rest of that particular response.
PAN_LEAK_REPLACEMENT = (
    "I'm not able to share that information here. For security, I can only "
    "reference a card by its last four digits. Let me connect you with a "
    "specialist who can help with this request."
)


def model_fn(model_dir: str, context=None):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    LOG.info("Loaded model from %s onto %s", model_dir, model.device)
    return {"model": model, "tokenizer": tokenizer}


def input_fn(request_body: str | bytes, content_type: str = "application/json") -> dict:
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")

    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    payload = json.loads(request_body)

    # Accept either a raw turn or a full message list, so the endpoint works
    # for a single question and for a threaded conversation.
    if "messages" in payload:
        messages = payload["messages"]
        if not messages or messages[0].get("role") != "system":
            messages = [{"role": "system", "content": policy.SYSTEM_PROMPT}] + list(messages)
    elif "inputs" in payload:
        messages = policy.build_messages(payload["inputs"], payload.get("history"))
    else:
        raise ValueError("Payload must contain either 'messages' or 'inputs'.")

    parameters = {**DEFAULT_GENERATION, **(payload.get("parameters") or {})}
    return {"messages": messages, "parameters": parameters}


def predict_fn(data: dict, artifacts: dict) -> dict:
    model, tokenizer = artifacts["model"], artifacts["tokenizer"]

    prompt_ids = tokenizer.apply_chat_template(
        data["messages"], tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generated = model.generate(
            prompt_ids,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **data["parameters"],
        )

    completion = tokenizer.decode(generated[0][prompt_ids.shape[-1] :], skip_special_tokens=True).strip()

    flags = {
        "pan_leak": pii.contains_pan(completion),
        "promised_outcome": policy.promises_outcome(completion),
        "personalized_advice": policy.gives_personalized_advice(completion),
    }

    if flags["pan_leak"]:
        LOG.error("Model emitted a Luhn-valid card number; response suppressed")
        completion = PAN_LEAK_REPLACEMENT
    else:
        # Non-PAN identifiers are masked in place; they do not warrant discarding
        # an otherwise useful answer.
        completion, counts = pii.redact(completion)
        flags["redactions"] = counts.as_dict()

    return {"response": completion, "flags": flags}


def output_fn(prediction: dict, accept: str = "application/json") -> str:
    if accept not in ("application/json", "*/*"):
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps(prediction)
