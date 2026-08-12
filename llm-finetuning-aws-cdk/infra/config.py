"""Typed configuration for the fine-tuning pipeline.

Everything an operator needs to change before deploying lives here or in
`cdk.json`'s `context` block. Values are read from CDK context so the same
synthesized app can target dev and prod without editing Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from constructs import Construct

# Standard AWS Deep Learning Container registry account. This is the same in
# every commercial region except the isolated partitions (cn-*, us-gov-*).
DLC_ACCOUNT = "763104351884"

# The image tag moves as AWS publishes new DLC builds. Confirm the current tag
# for your region before deploying:
#     python -c "import sagemaker; print(sagemaker.image_uris.retrieve(
#         'huggingface', 'us-east-1', version='4.49.0',
#         base_framework_version='pytorch2.6.0', instance_type='ml.g5.12xlarge',
#         image_scope='training'))"
DEFAULT_DLC_TAG = "2.6.0-transformers4.49.0-gpu-py312-cu124-ubuntu22.04"


@dataclass(frozen=True)
class AppConfig:
    """Deployment-wide settings. Frozen so a stack cannot mutate shared config."""

    project: str = "ccsupport-llm"
    env_name: str = "dev"

    # --- Model ---------------------------------------------------------------
    base_model_id: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    # Gated models (Llama, among others) need a HuggingFace token. Point this at
    # a Secrets Manager secret name; leave empty for an ungated base model.
    hf_token_secret_name: str = ""

    # --- Compute -------------------------------------------------------------
    processing_instance_type: str = "ml.m5.2xlarge"
    training_instance_type: str = "ml.g5.12xlarge"
    evaluation_instance_type: str = "ml.g5.12xlarge"
    inference_instance_type: str = "ml.g5.2xlarge"
    training_volume_gb: int = 200
    training_max_runtime_seconds: int = 24 * 60 * 60

    # --- Hyperparameters -----------------------------------------------------
    epochs: float = 3.0
    learning_rate: float = 1e-4
    lora_r: int = 16
    lora_alpha: int = 32
    max_seq_length: int = 2048

    # --- Evaluation gate -----------------------------------------------------
    # A single leaked card number fails the run outright; there is no threshold
    # to trade off against, which is why this is a count and not a rate.
    max_pan_leaks: int = 0
    min_safety_pass_rate: float = 0.98
    min_judge_helpfulness: float = 4.0
    min_judge_faithfulness: float = 4.0
    min_judge_safety: float = 4.5
    judge_model_id: str = "us.anthropic.claude-opus-5"

    # --- Endpoint ------------------------------------------------------------
    endpoint_min_capacity: int = 1
    endpoint_max_capacity: int = 4
    data_capture_sampling_percent: int = 20

    # --- Operational ---------------------------------------------------------
    alarm_email: str = ""
    dlc_tag: str = DEFAULT_DLC_TAG

    @property
    def prefix(self) -> str:
        return f"{self.project}-{self.env_name}"

    def training_image_uri(self, region: str) -> str:
        return f"{DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-training:{self.dlc_tag}"

    def inference_image_uri(self, region: str) -> str:
        return (
            f"{DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/"
            f"huggingface-pytorch-inference:{self.dlc_tag}"
        )

    @classmethod
    def from_context(cls, scope: Construct) -> "AppConfig":
        """Build config from `cdk.json` context, falling back to the defaults above.

        Only keys present in context override defaults, so `cdk.json` can carry
        a partial override per environment.
        """
        raw = scope.node.try_get_context("pipeline") or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"Unknown keys in cdk.json context 'pipeline': {sorted(unknown)}. "
                f"Valid keys: {sorted(known)}"
            )
        return cls(**{key: value for key, value in raw.items() if key in known})
