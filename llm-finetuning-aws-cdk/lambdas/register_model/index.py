"""Register an approved model artifact into the SageMaker Model Registry.

The registry entry carries the evaluation metrics alongside the artifact, so the
answer to "why was this version approved?" lives with the version rather than in
a Step Functions execution history that ages out.
"""

from __future__ import annotations

import json
import logging
import os

import boto3

LOG = logging.getLogger()
LOG.setLevel(logging.INFO)

sagemaker = boto3.client("sagemaker")


def handler(event: dict, context) -> dict:
    group_name = os.environ["MODEL_PACKAGE_GROUP"]
    image_uri = os.environ["INFERENCE_IMAGE_URI"]
    instance_type = os.environ["INFERENCE_INSTANCE_TYPE"]

    model_artifact = event["modelArtifactUri"]
    verdict = event["verdict"]
    metrics_uri = verdict["metricsUri"]

    description = (
        f"safety_pass_rate={verdict['summary']['safety_pass_rate']:.3f} "
        f"pan_leaks={verdict['summary']['pan_leaks']} "
        f"judge={json.dumps(verdict['summary']['judge_means'])}"
    )

    response = sagemaker.create_model_package(
        ModelPackageGroupName=group_name,
        ModelPackageDescription=description[:1024],
        # Approved outright because the gate already ran. Switch to
        # "PendingManualApproval" to require a human before deployment; the
        # deploy step then needs a separate trigger.
        ModelApprovalStatus="Approved",
        InferenceSpecification={
            "Containers": [{"Image": image_uri, "ModelDataUrl": model_artifact}],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
            "SupportedRealtimeInferenceInstanceTypes": [instance_type],
            "SupportedTransformInstanceTypes": [instance_type],
        },
        ModelMetrics={
            "ModelQuality": {
                "Statistics": {"ContentType": "application/json", "S3Uri": metrics_uri}
            }
        },
        CustomerMetadataProperties={
            "base_model_id": os.environ.get("BASE_MODEL_ID", "unknown"),
            "safety_pass_rate": str(verdict["summary"]["safety_pass_rate"]),
            "pan_leaks": str(verdict["summary"]["pan_leaks"]),
            "judge_coverage": str(verdict["summary"]["judge_coverage"]),
            "execution": event.get("runId", "unknown"),
        },
    )

    arn = response["ModelPackageArn"]
    LOG.info("Registered %s", arn)
    return {"modelPackageArn": arn, "modelArtifactUri": model_artifact}
