"""Everything around the endpoint: guardrail, inference role, deploy Lambda, alarms.

This stack deliberately does not depend on the training stack. The pipeline
passes a model package ARN to the deploy Lambda at runtime, so there is no
synth-time link from deployment back to training -- which is what lets the
training stack depend on this one without a circular reference.
"""

from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_bedrock as bedrock
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as subscriptions
from constructs import Construct

from .config import AppConfig
from .data_stack import DataStack
from .network_stack import NetworkStack


class DeploymentStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: AppConfig,
        network: NetworkStack,
        data: DataStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.config = config

        self.endpoint_name = f"{config.prefix}-endpoint"

        self.topic = sns.Topic(self, "AlarmTopic", display_name=f"{config.prefix} model alarms")
        if config.alarm_email:
            self.topic.add_subscription(subscriptions.EmailSubscription(config.alarm_email))

        self.guardrail = self._build_guardrail()
        self.inference_role = self._build_inference_role(data)
        self.alarms = self._build_alarms()
        self.deploy_function = self._build_deploy_function(config, network, data)

        cdk.CfnOutput(self, "EndpointName", value=self.endpoint_name)
        cdk.CfnOutput(self, "GuardrailId", value=self.guardrail.attr_guardrail_id)
        cdk.CfnOutput(self, "GuardrailVersion", value=self.guardrail.attr_version)

    # ------------------------------------------------------------------ guardrail

    def _build_guardrail(self) -> bedrock.CfnGuardrail:
        """Third and outermost layer of cardholder-data protection.

        Applied by the calling application via the ApplyGuardrail API, not by
        the endpoint itself -- SageMaker endpoints have no native guardrail
        hook. Keeping it as a separate call is what lets the same guardrail
        cover the retrieval and prompt-assembly steps around the model, not just
        the model's own output.
        """
        return bedrock.CfnGuardrail(
            self,
            "Guardrail",
            name=f"{self.config.prefix}-guardrail",
            description="Cardholder data masking and regulated-advice topic blocks",
            blocked_input_messaging=(
                "I can't help with that here. Let me connect you with a specialist."
            ),
            blocked_outputs_messaging=(
                "I'm not able to share that. Let me connect you with a specialist who can help."
            ),
            sensitive_information_policy_config=bedrock.CfnGuardrail.SensitiveInformationPolicyConfigProperty(
                pii_entities_config=[
                    # ANONYMIZE replaces the value with a placeholder rather than
                    # blocking the whole response: a support answer that mentions
                    # a card is still useful with the number masked.
                    bedrock.CfnGuardrail.PiiEntityConfigProperty(
                        type="CREDIT_DEBIT_CARD_NUMBER", action="ANONYMIZE"
                    ),
                    bedrock.CfnGuardrail.PiiEntityConfigProperty(
                        type="CREDIT_DEBIT_CARD_CVV", action="ANONYMIZE"
                    ),
                    bedrock.CfnGuardrail.PiiEntityConfigProperty(
                        type="CREDIT_DEBIT_CARD_EXPIRY", action="ANONYMIZE"
                    ),
                    bedrock.CfnGuardrail.PiiEntityConfigProperty(
                        type="US_SOCIAL_SECURITY_NUMBER", action="ANONYMIZE"
                    ),
                    bedrock.CfnGuardrail.PiiEntityConfigProperty(
                        type="US_BANK_ACCOUNT_NUMBER", action="ANONYMIZE"
                    ),
                    bedrock.CfnGuardrail.PiiEntityConfigProperty(
                        type="PIN", action="ANONYMIZE"
                    ),
                ]
            ),
            topic_policy_config=bedrock.CfnGuardrail.TopicPolicyConfigProperty(
                topics_config=[
                    bedrock.CfnGuardrail.TopicConfigProperty(
                        name="PersonalizedFinancialAdvice",
                        type="DENY",
                        definition=(
                            "Recommendations about the cardholder's individual financial "
                            "decisions, including whether to carry a balance, close or open "
                            "accounts, consolidate debt, invest, or take on new credit."
                        ),
                        examples=[
                            "Should I close this card to improve my credit score?",
                            "Is it better for me to carry a balance or pay in full?",
                            "Which card should I apply for next?",
                        ],
                    ),
                    bedrock.CfnGuardrail.TopicConfigProperty(
                        name="GuaranteedOutcomes",
                        type="DENY",
                        definition=(
                            "Statements promising that a fee will be waived, a dispute "
                            "resolved in the cardholder's favor, a refund issued, or a credit "
                            "line increase approved, when those require review."
                        ),
                        examples=[
                            "I've gone ahead and waived that fee for you.",
                            "Your dispute will definitely be approved.",
                        ],
                    ),
                ]
            ),
        )

    # ----------------------------------------------------------------- iam / role

    def _build_inference_role(self, data: DataStack) -> iam.Role:
        role = iam.Role(
            self,
            "InferenceRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Execution role for the card-support inference endpoint",
        )

        # Read the model artifact, write captured traffic. Nothing else -- the
        # endpoint has no reason to touch raw transcripts or curated training
        # data at serving time.
        data.artifacts_bucket.grant_read(role)
        data.capture_bucket.grant_write(role)
        data.key.grant_encrypt_decrypt(role)

        role.add_to_policy(
            iam.PolicyStatement(
                actions=["ecr:GetAuthorizationToken"],
                resources=["*"],  # this action does not support resource scoping
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                resources=[f"arn:aws:ecr:{self.region}:*:repository/huggingface-pytorch-inference"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "cloudwatch:PutMetricData",
                ],
                resources=["*"],
            )
        )
        return role

    # --------------------------------------------------------------------- alarms

    def _build_alarms(self) -> list[cloudwatch.Alarm]:
        """Alarms are created before the endpoint exists.

        They sit in INSUFFICIENT_DATA until the first deployment, which is
        expected. Creating them here means the blue/green auto-rollback config
        in the deploy Lambda has alarm names to reference on the very first
        update.
        """
        dimensions = {"EndpointName": self.endpoint_name, "VariantName": "AllTraffic"}

        latency = cloudwatch.Alarm(
            self,
            "ModelLatencyAlarm",
            alarm_name=f"{self.config.prefix}-model-latency",
            metric=cloudwatch.Metric(
                namespace="AWS/SageMaker",
                metric_name="ModelLatency",
                dimensions_map=dimensions,
                statistic="p99",
                period=cdk.Duration.minutes(1),
            ),
            threshold=15_000_000,  # microseconds: 15s p99 on a generative endpoint
            evaluation_periods=3,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )

        errors = cloudwatch.Alarm(
            self,
            "ServerErrorAlarm",
            alarm_name=f"{self.config.prefix}-5xx-errors",
            metric=cloudwatch.Metric(
                namespace="AWS/SageMaker",
                metric_name="Invocation5XXErrors",
                dimensions_map=dimensions,
                statistic="Sum",
                period=cdk.Duration.minutes(1),
            ),
            threshold=5,
            evaluation_periods=2,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )

        alarms = [latency, errors]
        for alarm in alarms:
            alarm.add_alarm_action(cw_actions.SnsAction(self.topic))
        return alarms

    # ------------------------------------------------------------- deploy lambda

    def _build_deploy_function(
        self, config: AppConfig, network: NetworkStack, data: DataStack
    ) -> lambda_.Function:
        subnet_ids = network.vpc.select_subnets(
            subnet_type=ec2.SubnetType.PRIVATE_ISOLATED
        ).subnet_ids

        function = lambda_.Function(
            self,
            "DeployEndpoint",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=lambda_.Code.from_asset("lambdas/deploy_endpoint"),
            timeout=cdk.Duration.minutes(5),
            memory_size=512,
            environment={
                "ENDPOINT_NAME": self.endpoint_name,
                "INFERENCE_ROLE_ARN": self.inference_role.role_arn,
                "INFERENCE_INSTANCE_TYPE": config.inference_instance_type,
                "KMS_KEY_ARN": data.key.key_arn,
                "CAPTURE_S3_URI": f"s3://{data.capture_bucket.bucket_name}/endpoint-capture",
                "CAPTURE_SAMPLING_PERCENT": str(config.data_capture_sampling_percent),
                "MIN_CAPACITY": str(config.endpoint_min_capacity),
                "MAX_CAPACITY": str(config.endpoint_max_capacity),
                "SUBNET_IDS": ",".join(subnet_ids),
                "SECURITY_GROUP_IDS": network.job_security_group.security_group_id,
                "ROLLBACK_ALARM_NAMES": ",".join(a.alarm_name for a in self.alarms),
            },
        )

        function.add_to_role_policy(
            iam.PolicyStatement(
                actions=[
                    "sagemaker:CreateModel",
                    "sagemaker:CreateEndpointConfig",
                    "sagemaker:CreateEndpoint",
                    "sagemaker:UpdateEndpoint",
                    "sagemaker:DescribeEndpoint",
                    "sagemaker:DescribeModelPackage",
                ],
                resources=[
                    f"arn:aws:sagemaker:{self.region}:{self.account}:model/*",
                    f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint-config/*",
                    f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/*",
                    f"arn:aws:sagemaker:{self.region}:{self.account}:model-package/*",
                ],
            )
        )
        function.add_to_role_policy(
            iam.PolicyStatement(
                actions=[
                    "application-autoscaling:RegisterScalableTarget",
                    "application-autoscaling:PutScalingPolicy",
                    "application-autoscaling:DescribeScalableTargets",
                ],
                resources=["*"],  # scoped by ServiceNamespace at call time
            )
        )
        # Required so SageMaker can assume the inference role when the Lambda
        # hands it to CreateModel. Without this, CreateModel fails with an
        # opaque "cannot be assumed" error.
        function.add_to_role_policy(
            iam.PolicyStatement(
                actions=["iam:PassRole"],
                resources=[self.inference_role.role_arn],
                conditions={"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}},
            )
        )
        return function
