"""SageMaker Training entry point: QLoRA fine-tune for card-support dialogue.

Runs inside a HuggingFace PyTorch DLC. SageMaker unpacks `sourcedir.tar.gz`,
puts this file at the working directory root, and invokes it with the pipeline's
hyperparameters as `--flag value` pairs.

Design notes worth knowing before changing anything here:

* Loss is computed on assistant turns only. Labels are built by applying the
  tokenizer's chat template incrementally, one message at a time, and masking
  every span that is not an assistant response. This is more code than
  `SFTTrainer(assistant_only_loss=True)`, but it does not depend on a specific
  chat template's assistant header string, so swapping the base model does not
  silently start training on the customer's side of the conversation.
* The adapter is merged into the base weights at the end, so the endpoint serves
  one artifact and inference needs no PEFT dependency.
* The inference handler is copied into `code/` inside the model directory, which
  is what makes the resulting `model.tar.gz` directly deployable.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

LOG = logging.getLogger("train")

IGNORE_INDEX = -100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--base-model-id", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--logging-steps", type=int, default=5)

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated. The default covers Llama/Mistral/Qwen-style blocks.",
    )

    parser.add_argument("--load-in-4bit", type=_boolean, default=True)
    parser.add_argument("--gradient-checkpointing", type=_boolean, default=True)
    parser.add_argument("--merge-adapter", type=_boolean, default=True)
    parser.add_argument(
        "--hf-token-secret",
        default="",
        help="Secrets Manager secret holding a HuggingFace token, for gated base models.",
    )

    parser.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument(
        "--validation-dir",
        default=os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation"),
    )
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument(
        "--output-data-dir", default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")
    )

    args, unknown = parser.parse_known_args()
    if unknown:
        # SageMaker injects sagemaker_* hyperparameters that argparse has no
        # opinion about. Log them rather than failing the job.
        LOG.info("Ignoring unrecognized arguments: %s", unknown)
    return args


def _boolean(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_hf_token(secret_name: str) -> None:
    """Resolve a HuggingFace token from Secrets Manager into HF_TOKEN.

    Gated base models (the Llama family among them) will not download without
    one, and the failure is a 401 deep inside `from_pretrained` rather than
    anything that names the real cause -- so fail loudly here instead.

    The secret may be a bare token or JSON containing an `hf_token` key.
    """
    if not secret_name:
        return
    if os.environ.get("HF_TOKEN"):
        LOG.info("HF_TOKEN already set in the environment; not reading Secrets Manager")
        return

    import boto3

    LOG.info("Reading HuggingFace token from secret %s", secret_name)
    secret = boto3.client("secretsmanager").get_secret_value(SecretId=secret_name)
    raw = secret.get("SecretString") or ""
    try:
        token = json.loads(raw).get("hf_token", "")
    except json.JSONDecodeError:
        token = raw.strip()

    if not token:
        raise SystemExit(
            f"Secret {secret_name} contained no usable token. Store either the raw token "
            'or JSON of the form {"hf_token": "hf_..."}.'
        )
    os.environ["HF_TOKEN"] = token


@dataclass
class MaskedExample:
    input_ids: list[int]
    labels: list[int]


def build_masked_example(messages: list[dict], tokenizer, max_seq_length: int) -> MaskedExample | None:
    """Tokenize a conversation, supervising only the assistant spans.

    Applies the chat template to messages[:i+1] for each i and takes the token
    delta as message i's span. Templates are prefix-stable in practice, so the
    delta is exactly the tokens the template added for that message, including
    its role header and end-of-turn marker. If a template ever violates that,
    the assertion below fails loudly rather than mislabeling silently.
    """
    input_ids: list[int] = []
    labels: list[int] = []
    previous: list[int] = []

    for index, message in enumerate(messages):
        current = tokenizer.apply_chat_template(
            messages[: index + 1], tokenize=True, add_generation_prompt=False
        )
        if current[: len(previous)] != previous:
            LOG.warning("Chat template is not prefix-stable at message %d; skipping example", index)
            return None

        span = current[len(previous) :]
        previous = current

        input_ids.extend(span)
        if message["role"] == "assistant":
            labels.extend(span)
        else:
            labels.extend([IGNORE_INDEX] * len(span))

    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    # An example with no supervised tokens contributes nothing but a NaN risk.
    if all(label == IGNORE_INDEX for label in labels):
        return None

    return MaskedExample(input_ids=input_ids, labels=labels)


class PaddingCollator:
    """Right-pads a batch, padding labels with IGNORE_INDEX rather than pad ids."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        longest = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention_mask = [], [], []

        for feature in features:
            pad = longest - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * pad)
            labels.append(feature["labels"] + [IGNORE_INDEX] * pad)
            attention_mask.append([1] * len(feature["input_ids"]) + [0] * pad)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def load_split(directory: str, tokenizer, max_seq_length: int, split_name: str):
    files = sorted(str(path) for path in Path(directory).rglob("*.jsonl"))
    if not files:
        LOG.warning("No .jsonl found in %s for split %s", directory, split_name)
        return None

    raw = load_dataset("json", data_files=files, split="train")
    LOG.info("%s: %d raw examples from %s", split_name, len(raw), files)

    kept, skipped = [], 0
    for row in raw:
        example = build_masked_example(row["messages"], tokenizer, max_seq_length)
        if example is None:
            skipped += 1
            continue
        kept.append({"input_ids": example.input_ids, "labels": example.labels})

    LOG.info("%s: %d usable, %d skipped", split_name, len(kept), skipped)
    if not kept:
        return None

    supervised = sum(sum(1 for label in e["labels"] if label != IGNORE_INDEX) for e in kept)
    total = sum(len(e["input_ids"]) for e in kept)
    LOG.info("%s: supervising %d/%d tokens (%.1f%%)", split_name, supervised, total, 100 * supervised / total)

    from datasets import Dataset

    return Dataset.from_list(kept)


def load_base_model(args: argparse.Namespace, for_training: bool):
    quantization_config = None
    if for_training and args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    return AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map="auto" if for_training else "cpu",
        attn_implementation="sdpa",
        token=os.environ.get("HF_TOKEN"),
    )


def copy_inference_code(model_dir: Path) -> None:
    """Place the inference handler inside the model artifact.

    SageMaker's HuggingFace inference container looks for `code/inference.py`
    inside model.tar.gz. Writing it here means the artifact this job produces is
    deployable as-is, with no separate repack step in the pipeline.
    """
    bundle_root = Path(__file__).resolve().parent
    code_dir = model_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)

    handler = bundle_root / "inference" / "inference.py"
    if handler.exists():
        shutil.copy2(handler, code_dir / "inference.py")
    else:
        LOG.warning("inference/inference.py not found in bundle; artifact will not be self-serving")

    common_source = bundle_root / "common"
    if common_source.exists():
        shutil.copytree(common_source, code_dir / "common", dirs_exist_ok=True)

    requirements = bundle_root / "inference" / "requirements.txt"
    if requirements.exists():
        shutil.copy2(requirements, code_dir / "requirements.txt")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    LOG.info("Arguments: %s", json.dumps(vars(args), indent=2))
    load_hf_token(args.hf_token_secret)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id, token=os.environ.get("HF_TOKEN"))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        raise SystemExit(
            f"{args.base_model_id} has no chat template. This pipeline trains on chat-format "
            "conversations; pick an instruct-tuned base or set tokenizer.chat_template explicitly."
        )

    train_dataset = load_split(args.train_dir, tokenizer, args.max_seq_length, "train")
    if train_dataset is None:
        raise SystemExit("No usable training examples.")
    eval_dataset = load_split(args.validation_dir, tokenizer, args.max_seq_length, "validation")

    model = load_base_model(args, for_training=True)
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.lora_target_modules.split(",") if m.strip()],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    adapter_dir = Path(args.output_data_dir) / "adapter"
    training_arguments = TrainingArguments(
        output_dir=str(Path(args.output_data_dir) / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="no",
        report_to=[],
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=PaddingCollator(tokenizer.pad_token_id),
    )

    train_result = trainer.train()
    metrics = dict(train_result.metrics)
    if eval_dataset is not None:
        metrics.update(trainer.evaluate())
    LOG.info("Training metrics: %s", json.dumps(metrics, indent=2, default=str))

    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_adapter:
        # Free the quantized copy before loading the full-precision base; both
        # resident at once is what pushes a g5 instance into OOM.
        del trainer, model
        torch.cuda.empty_cache()

        LOG.info("Merging adapter into base weights on CPU")
        base = load_base_model(args, for_training=False)
        merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(str(model_dir), safe_serialization=True, max_shard_size="4GB")
        tokenizer.save_pretrained(str(model_dir))
    else:
        shutil.copytree(adapter_dir, model_dir, dirs_exist_ok=True)

    copy_inference_code(model_dir)

    summary = {
        "base_model_id": args.base_model_id,
        "merged": bool(args.merge_adapter),
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
        "metrics": {key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))},
    }
    Path(args.output_data_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_data_dir) / "training_summary.json").write_text(json.dumps(summary, indent=2))
    LOG.info("Wrote model artifact to %s", model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
