"""KMS key, buckets, and code upload.

Four buckets rather than one with prefixes, because they have genuinely
different access patterns and retention needs: raw transcripts are the most
sensitive and shortest-lived, curated data is derived and reproducible,
artifacts are large and versioned, capture is append-only monitoring output.
Separate buckets let each carry its own policy and lifecycle without a prefix
condition in every IAM statement.
"""

from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_kms as kms
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_deployment as s3deploy
from constructs import Construct

from . import bundling
from .config import AppConfig


class DataStack(cdk.Stack):
    def __init__(self, scope: Construct, construct_id: str, *, config: AppConfig, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.config = config

        # One customer-managed key for the whole pipeline. A single key keeps
        # grants manageable; separate keys per bucket would mean every role
        # needs a grant on each, with no real blast-radius benefit since the
        # same jobs touch all four buckets.
        self.key = kms.Key(
            self,
            "PipelineKey",
            alias=f"alias/{config.prefix}",
            description="Encrypts cardholder-derived training data and model artifacts",
            enable_key_rotation=True,
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        # SageMaker attaches EBS volumes and writes output using the job's
        # execution role, but the S3 and EBS services also need to use the key
        # on that role's behalf.
        self.key.add_to_resource_policy(
            statement=cdk.aws_iam.PolicyStatement(
                sid="AllowSageMakerServiceUse",
                principals=[cdk.aws_iam.ServicePrincipal("sagemaker.amazonaws.com")],
                actions=[
                    "kms:Encrypt",
                    "kms:Decrypt",
                    "kms:ReEncrypt*",
                    "kms:GenerateDataKey*",
                    "kms:DescribeKey",
                    "kms:CreateGrant",
                ],
                resources=["*"],
                conditions={"StringEquals": {"kms:ViaService": [
                    f"s3.{self.region}.amazonaws.com",
                    f"sagemaker.{self.region}.amazonaws.com",
                ]}},
            )
        )

        self.raw_bucket = self._bucket("Raw", "raw", expiration_days=90)
        self.curated_bucket = self._bucket("Curated", "curated", expiration_days=365)
        self.artifacts_bucket = self._bucket("Artifacts", "artifacts")
        self.capture_bucket = self._bucket("Capture", "capture", expiration_days=180)

        # Build the code bundles and upload them. BucketDeployment runs a Lambda
        # at deploy time, so the S3 contents are guaranteed to match the source
        # tree at the moment of deploy rather than whenever someone last ran a
        # build script.
        training_tarball, processing_dir = bundling.build_all()

        self.processing_code_prefix = "code/processing"
        self.training_code_prefix = "code/training"

        s3deploy.BucketDeployment(
            self,
            "ProcessingCode",
            sources=[s3deploy.Source.asset(str(processing_dir))],
            destination_bucket=self.artifacts_bucket,
            destination_key_prefix=self.processing_code_prefix,
            prune=True,
            retain_on_delete=False,
        )

        s3deploy.BucketDeployment(
            self,
            "TrainingCode",
            sources=[s3deploy.Source.asset(str(training_tarball.parent))],
            destination_bucket=self.artifacts_bucket,
            destination_key_prefix=self.training_code_prefix,
            prune=True,
            retain_on_delete=False,
        )

        self.training_sourcedir_uri = (
            f"s3://{self.artifacts_bucket.bucket_name}/{self.training_code_prefix}/"
            f"{training_tarball.name}"
        )
        self.processing_code_uri = (
            f"s3://{self.artifacts_bucket.bucket_name}/{self.processing_code_prefix}"
        )

        cdk.CfnOutput(self, "RawBucketName", value=self.raw_bucket.bucket_name)
        cdk.CfnOutput(self, "CuratedBucketName", value=self.curated_bucket.bucket_name)
        cdk.CfnOutput(self, "ArtifactsBucketName", value=self.artifacts_bucket.bucket_name)
        cdk.CfnOutput(self, "KeyArn", value=self.key.key_arn)

    def _bucket(self, construct_id: str, purpose: str, expiration_days: int | None = None) -> s3.Bucket:
        lifecycle_rules = [
            s3.LifecycleRule(
                id="AbortIncompleteUploads",
                abort_incomplete_multipart_upload_after=cdk.Duration.days(7),
            ),
            s3.LifecycleRule(
                id="ExpireOldVersions",
                noncurrent_version_expiration=cdk.Duration.days(30),
            ),
        ]
        if expiration_days is not None:
            lifecycle_rules.append(
                s3.LifecycleRule(id="ExpireObjects", expiration=cdk.Duration.days(expiration_days))
            )

        return s3.Bucket(
            self,
            construct_id,
            bucket_name=f"{self.config.prefix}-{purpose}-{self.account}-{self.region}",
            encryption=s3.BucketEncryption.KMS,
            encryption_key=self.key,
            bucket_key_enabled=True,  # cuts KMS request cost on high-object-count prefixes
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            versioned=True,
            lifecycle_rules=lifecycle_rules,
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )
