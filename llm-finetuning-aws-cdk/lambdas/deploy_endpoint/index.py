"""Create or update the real-time endpoint from an approved model package.

Endpoint creation lives in a Lambda rather than in CDK because the model
artifact does not exist at synthesis time -- it is produced by the training job
earlier in this same execution. The deployment stack provisions everything
*around* the endpoint (role, guardrail, capture bucket, alarms); this function
provisions the endpoint itself.

The function is idempotent per execution: model and endpoint-config names are
derived from the run ID, so a retried Step Functions execution reuses them
instead of piling up orphaned configs.
"""

from __future__ import annotations

import logging
import os
import re

import boto3
from botocore.exceptions import ClientError

LOG = logging.getLogger()
LOG.setLevel(logging.INFO)

sagemaker = boto3.client("sagemaker")
autoscaling = boto3.client("application-autoscaling")


def _safe_name(prefix: str, run_id: str) -> str:
    """SageMaker names allow [a-zA-Z0-9-] and cap at 63 characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9-]", "-", run_id).strip("-")
    return f"{prefix}-{cleaned}"[:63].rstrip("-")


def _endpoint_exists(name: str) -> bool:
    try:
        sagemaker.describe_endpoint(EndpointName=name)
        return True
    except ClientError as error:
        if error.response["Error"]["Code"] in ("ValidationException", "ResourceNotFound"):
            return False
        raise


def handler(event: dict, context) -> dict:
    endpoint_name = os.environ["ENDPOINT_NAME"]
    execution_role = os.environ["INFERENCE_ROLE_ARN"]
    instance_type = os.environ["INFERENCE_INSTANCE_TYPE"]
    kms_key = os.environ["KMS_KEY_ARN"]
    capture_uri = os.environ["CAPTURE_S3_URI"]
    capture_percent = int(os.environ.get("CAPTURE_SAMPLING_PERCENT", "20"))
    min_capacity = int(os.environ.get("MIN_CAPACITY", "1"))
    max_capacity = int(os.environ.get("MAX_CAPACITY", "4"))
    subnets = [s for s in os.environ.get("SUBNET_IDS", "").split(",") if s]
    security_groups = [g for g in os.environ.get("SECURITY_GROUP_IDS", "").split(",") if g]

    run_id = event.get("runId", context.aws_request_id)
    model_package_arn = event["modelPackageArn"]

    model_name = _safe_name("mdl", run_id)
    config_name = _safe_name("cfg", run_id)

    LOG.info("Creating model %s from %s", model_name, model_package_arn)
    create_model_kwargs = {
        "ModelName": model_name,
        # Referencing the registered package rather than the raw artifact means
        # the endpoint is traceable back to a registry version that carries its
        # evaluation metrics.
        "Containers": [{"ModelPackageName": model_package_arn}],
        "ExecutionRoleArn": execution_role,
        "EnableNetworkIsolation": False,
    }
    # Omit VpcConfig entirely when unset -- boto3 rejects an explicit None.
    if subnets and security_groups:
        create_model_kwargs["VpcConfig"] = {
            "Subnets": subnets,
            "SecurityGroupIds": security_groups,
        }

    try:
        sagemaker.create_model(**create_model_kwargs)
    except ClientError as error:
        if "Cannot create already existing model" not in str(error):
            raise
        LOG.info("Model %s already exists; reusing", model_name)

    LOG.info("Creating endpoint config %s", config_name)
    try:
        sagemaker.create_endpoint_config(
            EndpointConfigName=config_name,
            KmsKeyId=kms_key,
            ProductionVariants=[
                {
                    "VariantName": "AllTraffic",
                    "ModelName": model_name,
                    "InitialInstanceCount": min_capacity,
                    "InstanceType": instance_type,
                    "InitialVariantWeight": 1.0,
                }
            ],
            DataCaptureConfig={
                "EnableCapture": True,
                "InitialSamplingPercentage": capture_percent,
                "DestinationS3Uri": capture_uri,
                "KmsKeyId": kms_key,
                "CaptureOptions": [{"CaptureMode": "Input"}, {"CaptureMode": "Output"}],
                "CaptureContentTypeHeader": {"JsonContentTypes": ["application/json"]},
            },
        )
    except ClientError as error:
        if "already existing endpoint configuration" not in str(error):
            raise
        LOG.info("Endpoint config %s already exists; reusing", config_name)

    if _endpoint_exists(endpoint_name):
        LOG.info("Updating endpoint %s", endpoint_name)
        sagemaker.update_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=config_name,
            # Blue/green with a canary: 10% of instances take traffic first and
            # bake for 10 minutes. Alarms on the endpoint (defined in the
            # deployment stack) roll the update back if they fire during the bake.
            DeploymentConfig={
                "BlueGreenUpdatePolicy": {
                    "TrafficRoutingConfiguration": {
                        "Type": "CANARY",
                        "CanarySize": {"Type": "CAPACITY_PERCENT", "Value": 10},
                        "WaitIntervalInSeconds": 600,
                    },
                    "TerminationWaitInSeconds": 600,
                },
                "AutoRollbackConfiguration": {
                    "Alarms": [
                        {"AlarmName": name}
                        for name in os.environ.get("ROLLBACK_ALARM_NAMES", "").split(",")
                        if name
                    ]
                },
            },
        )
        action = "updated"
    else:
        LOG.info("Creating endpoint %s", endpoint_name)
        sagemaker.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
        action = "created"

    _register_autoscaling(endpoint_name, min_capacity, max_capacity)

    return {
        "endpointName": endpoint_name,
        "endpointConfigName": config_name,
        "modelName": model_name,
        "action": action,
    }


def _register_autoscaling(endpoint_name: str, min_capacity: int, max_capacity: int) -> None:
    """Scale on invocations per instance.

    Application Auto Scaling registration has to happen after the endpoint
    exists, which is why it lives here rather than in the CDK stack. Registering
    is idempotent, so re-running on an update is harmless.
    """
    resource_id = f"endpoint/{endpoint_name}/variant/AllTraffic"
    try:
        autoscaling.register_scalable_target(
            ServiceNamespace="sagemaker",
            ResourceId=resource_id,
            ScalableDimension="sagemaker:variant:DesiredInstanceCount",
            MinCapacity=min_capacity,
            MaxCapacity=max_capacity,
        )
        autoscaling.put_scaling_policy(
            PolicyName=f"{endpoint_name}-invocations",
            ServiceNamespace="sagemaker",
            ResourceId=resource_id,
            ScalableDimension="sagemaker:variant:DesiredInstanceCount",
            PolicyType="TargetTrackingScaling",
            TargetTrackingScalingPolicyConfiguration={
                "TargetValue": 40.0,
                "PredefinedMetricSpecification": {
                    "PredefinedMetricType": "SageMakerVariantInvocationsPerInstance"
                },
                "ScaleInCooldown": 600,
                "ScaleOutCooldown": 120,
            },
        )
    except ClientError as error:
        # A newly created endpoint is still "Creating" here, and autoscaling
        # registration against it fails. Not fatal: the next run registers it,
        # and the endpoint serves at its initial capacity meanwhile.
        LOG.warning("Autoscaling registration deferred: %s", error)
