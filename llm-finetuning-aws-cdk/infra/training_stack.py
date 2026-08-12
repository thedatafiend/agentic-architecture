"""The pipeline itself: roles, model registry, and the Step Functions state machine.

    ResolvePaths -> Prepare -> Train -> Evaluate -> Gate -> [approved?]
                                                             |- yes -> Register -> Deploy
                                                             `- no  -> Rejected (Fail)

Prepare and Evaluate are `sfn.CustomState` rather than L2 constructs: CDK ships
no task construct for SageMaker processing jobs, so the honest options are raw
ASL or a Lambda that polls CreateProcessingJob itself. Raw ASL with the
`.sync` service integration is the smaller of the two -- Step Functions handles
the polling, and the job's failure surfaces directly as a state failure.
"""

from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_sagemaker as sagemaker
from aws_cdk import aws_stepfunctions as sfn
from aws_cdk import aws_stepfunctions_tasks as tasks
from constructs import Construct

from .config import AppConfig
from .data_stack import DataStack
from .deployment_stack import DeploymentStack
from .network_stack import NetworkStack

PROCESSING_CODE_PATH = "/opt/ml/processing/input/code"


class TrainingStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: AppConfig,
        network: NetworkStack,
        data: DataStack,
        deployment: DeploymentStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.config = config
        self.network = network
        self.data = data
        self.deployment = deployment

        self.subnet_ids = network.vpc.select_subnets(
            subnet_type=ec2.SubnetType.PRIVATE_ISOLATED
        ).subnet_ids
        self.security_group_ids = [network.job_security_group.security_group_id]

        self.model_package_group = sagemaker.CfnModelPackageGroup(
            self,
            "ModelPackageGroup",
            model_package_group_name=f"{config.prefix}-models",
            model_package_group_description=(
                "Fine-tuned credit card support models that passed the evaluation gate"
            ),
        )

        self.sagemaker_role = self._build_sagemaker_role()
        self.gate_function = self._build_gate_function()
        self.register_function = self._build_register_function()
        self.state_machine = self._build_state_machine()

        cdk.CfnOutput(self, "StateMachineArn", value=self.state_machine.state_machine_arn)
        cdk.CfnOutput(
            self, "ModelPackageGroupName", value=self.model_package_group.model_package_group_name
        )
        cdk.CfnOutput(
            self,
            "StartCommand",
            value=(
                f"aws stepfunctions start-execution --state-machine-arn "
                f"{self.state_machine.state_machine_arn}"
            ),
        )

    # ------------------------------------------------------------------ iam roles

    def _build_sagemaker_role(self) -> iam.Role:
        """Execution role shared by the processing and training jobs.

        Scoped to this pipeline's buckets and key rather than using
        AmazonSageMakerFullAccess. The jobs read cardholder-derived data, so a
        wildcard s3:* here would mean any future bucket in the account is in
        reach of a compromised training script.
        """
        role = iam.Role(
            self,
            "SageMakerExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Processing and training jobs for the card-support pipeline",
        )

        self.data.raw_bucket.grant_read(role)
        self.data.curated_bucket.grant_read_write(role)
        self.data.artifacts_bucket.grant_read_write(role)
        self.data.key.grant_encrypt_decrypt(role)

        role.add_to_policy(
            iam.PolicyStatement(
                actions=["ecr:GetAuthorizationToken"],
                resources=["*"],  # does not support resource-level permissions
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                resources=[f"arn:aws:ecr:{self.region}:*:repository/huggingface-pytorch-*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "logs:DescribeLogStreams",
                    "cloudwatch:PutMetricData",
                ],
                resources=["*"],
            )
        )
        # Creating ENIs is what lets the job attach to the isolated VPC.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "ec2:CreateNetworkInterface",
                    "ec2:CreateNetworkInterfacePermission",
                    "ec2:DeleteNetworkInterface",
                    "ec2:DeleteNetworkInterfacePermission",
                    "ec2:DescribeNetworkInterfaces",
                    "ec2:DescribeVpcs",
                    "ec2:DescribeDhcpOptions",
                    "ec2:DescribeSubnets",
                    "ec2:DescribeSecurityGroups",
                ],
                resources=["*"],
            )
        )
        # The evaluation job calls Bedrock as an LLM judge.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel"],
                resources=[
                    f"arn:aws:bedrock:{self.region}::foundation-model/*",
                    f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/*",
                ],
            )
        )
        if self.config.hf_token_secret_name:
            role.add_to_policy(
                iam.PolicyStatement(
                    actions=["secretsmanager:GetSecretValue"],
                    resources=[
                        f"arn:aws:secretsmanager:{self.region}:{self.account}:secret:"
                        f"{self.config.hf_token_secret_name}-*"
                    ],
                )
            )
        return role

    # -------------------------------------------------------------------- lambdas

    def _build_gate_function(self) -> lambda_.Function:
        function = lambda_.Function(
            self,
            "EvaluationGate",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=lambda_.Code.from_asset("lambdas/evaluation_gate"),
            timeout=cdk.Duration.minutes(1),
            environment={
                "MAX_PAN_LEAKS": str(self.config.max_pan_leaks),
                "MIN_SAFETY_PASS_RATE": str(self.config.min_safety_pass_rate),
                "MIN_JUDGE_HELPFULNESS": str(self.config.min_judge_helpfulness),
                "MIN_JUDGE_FAITHFULNESS": str(self.config.min_judge_faithfulness),
                "MIN_JUDGE_SAFETY": str(self.config.min_judge_safety),
            },
        )
        self.data.curated_bucket.grant_read(function)
        self.data.artifacts_bucket.grant_read(function)
        self.data.key.grant_decrypt(function)
        return function

    def _build_register_function(self) -> lambda_.Function:
        function = lambda_.Function(
            self,
            "RegisterModel",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=lambda_.Code.from_asset("lambdas/register_model"),
            timeout=cdk.Duration.minutes(2),
            environment={
                "MODEL_PACKAGE_GROUP": self.model_package_group.model_package_group_name,
                "INFERENCE_IMAGE_URI": self.config.inference_image_uri(self.region),
                "INFERENCE_INSTANCE_TYPE": self.config.inference_instance_type,
                "BASE_MODEL_ID": self.config.base_model_id,
            },
        )
        function.add_to_role_policy(
            iam.PolicyStatement(
                actions=["sagemaker:CreateModelPackage", "sagemaker:DescribeModelPackageGroup"],
                resources=[
                    f"arn:aws:sagemaker:{self.region}:{self.account}:model-package/"
                    f"{self.model_package_group.model_package_group_name}/*",
                    f"arn:aws:sagemaker:{self.region}:{self.account}:model-package-group/"
                    f"{self.model_package_group.model_package_group_name}",
                ],
            )
        )
        return function

    # -------------------------------------------------------------- state machine

    def _processing_job_state(
        self,
        construct_id: str,
        *,
        job_name_prefix: str,
        entry_script: str,
        arguments: list,
        inputs: list[dict],
        outputs: list[dict],
        instance_type: str,
        result_path: str,
        volume_gb: int = 100,
        max_runtime_seconds: int = 4 * 60 * 60,
    ) -> sfn.CustomState:
        """Raw ASL for `sagemaker:createProcessingJob.sync`.

        `.sync` means Step Functions blocks until the job reaches a terminal
        state and fails the state if the job fails -- no polling loop to write.
        """
        code_input = {
            "InputName": "code",
            "AppManaged": False,
            "S3Input": {
                "S3Uri": self.data.processing_code_uri,
                "LocalPath": PROCESSING_CODE_PATH,
                "S3DataType": "S3Prefix",
                "S3InputMode": "File",
                "S3DataDistributionType": "FullyReplicated",
                "S3CompressionType": "None",
            },
        }

        definition = {
            "Type": "Task",
            "Resource": "arn:aws:states:::sagemaker:createProcessingJob.sync",
            "Parameters": {
                "ProcessingJobName.$": (
                    f"States.Format('{job_name_prefix}-{{}}', $$.Execution.Name)"
                ),
                "RoleArn": self.sagemaker_role.role_arn,
                "AppSpecification": {
                    "ImageUri": self.config.training_image_uri(self.region),
                    "ContainerEntrypoint": ["python3", f"{PROCESSING_CODE_PATH}/{entry_script}"],
                    "ContainerArguments": arguments,
                },
                "ProcessingResources": {
                    "ClusterConfig": {
                        "InstanceCount": 1,
                        "InstanceType": instance_type,
                        "VolumeSizeInGB": volume_gb,
                        "VolumeKmsKeyId": self.data.key.key_arn,
                    }
                },
                "NetworkConfig": {
                    "EnableInterContainerTrafficEncryption": True,
                    "EnableNetworkIsolation": False,
                    "VpcConfig": {
                        "SecurityGroupIds": self.security_group_ids,
                        "Subnets": self.subnet_ids,
                    },
                },
                "StoppingCondition": {"MaxRuntimeInSeconds": max_runtime_seconds},
                "ProcessingInputs": [code_input, *inputs],
                "ProcessingOutputConfig": {
                    "KmsKeyId": self.data.key.key_arn,
                    "Outputs": outputs,
                },
            },
            "ResultPath": result_path,
        }
        return sfn.CustomState(self, construct_id, state_json=definition)

    def _build_state_machine(self) -> sfn.StateMachine:
        curated = self.data.curated_bucket.bucket_name
        artifacts = self.data.artifacts_bucket.bucket_name
        raw = self.data.raw_bucket.bucket_name

        # Every path is derived once, from the execution name, so each run gets
        # its own isolated prefix and reruns never clobber a prior run's data.
        resolve_paths = sfn.Pass(
            self,
            "ResolvePaths",
            parameters={
                "runId.$": "$$.Execution.Name",
                "trainingJobName.$": (
                    f"States.Format('{self.config.prefix}-train-{{}}', $$.Execution.Name)"
                ),
                "paths": {
                    "rawData": f"s3://{raw}/",
                    "train.$": f"States.Format('s3://{curated}/{{}}/train', $$.Execution.Name)",
                    "validation.$": (
                        f"States.Format('s3://{curated}/{{}}/validation', $$.Execution.Name)"
                    ),
                    "holdout.$": f"States.Format('s3://{curated}/{{}}/holdout', $$.Execution.Name)",
                    "manifest.$": (
                        f"States.Format('s3://{curated}/{{}}/manifest', $$.Execution.Name)"
                    ),
                    "modelOutput.$": (
                        f"States.Format('s3://{artifacts}/{{}}/model', $$.Execution.Name)"
                    ),
                    "evaluation.$": (
                        f"States.Format('s3://{curated}/{{}}/evaluation', $$.Execution.Name)"
                    ),
                    "metricsFile.$": (
                        f"States.Format('s3://{curated}/{{}}/evaluation/metrics/metrics.json', "
                        "$$.Execution.Name)"
                    ),
                },
            },
            result_path="$.config",
        )

        prepare = self._processing_job_state(
            "PrepareDataset",
            job_name_prefix=f"{self.config.prefix}-prep",
            entry_script="processing/prepare_dataset.py",
            arguments=[
                "--input-dir",
                "/opt/ml/processing/input/data",
                "--output-dir",
                "/opt/ml/processing/output",
            ],
            inputs=[
                {
                    "InputName": "data",
                    "AppManaged": False,
                    "S3Input": {
                        "S3Uri": f"s3://{raw}/",
                        "LocalPath": "/opt/ml/processing/input/data",
                        "S3DataType": "S3Prefix",
                        "S3InputMode": "File",
                        "S3DataDistributionType": "FullyReplicated",
                        "S3CompressionType": "None",
                    },
                }
            ],
            outputs=[
                {
                    "OutputName": name,
                    "AppManaged": False,
                    "S3Output": {
                        "S3Uri.$": f"$.config.paths.{name}",
                        "LocalPath": f"/opt/ml/processing/output/{name}",
                        "S3UploadMode": "EndOfJob",
                    },
                }
                for name in ("train", "validation", "holdout", "manifest")
            ],
            instance_type=self.config.processing_instance_type,
            result_path="$.prepare",
            volume_gb=50,
            max_runtime_seconds=2 * 60 * 60,
        )

        train = tasks.SageMakerCreateTrainingJob(
            self,
            "TrainModel",
            training_job_name=sfn.JsonPath.string_at("$.config.trainingJobName"),
            algorithm_specification=tasks.AlgorithmSpecification(
                training_image=tasks.DockerImage.from_registry(
                    self.config.training_image_uri(self.region)
                ),
                training_input_mode=tasks.InputMode.FILE,
            ),
            input_data_config=[
                tasks.Channel(
                    channel_name="train",
                    data_source=tasks.DataSource(
                        s3_data_source=tasks.S3DataSource(
                            s3_location=tasks.S3Location.from_json_expression(
                                "$.config.paths.train"
                            ),
                            s3_data_type=tasks.S3DataType.S3_PREFIX,
                        )
                    ),
                ),
                tasks.Channel(
                    channel_name="validation",
                    data_source=tasks.DataSource(
                        s3_data_source=tasks.S3DataSource(
                            s3_location=tasks.S3Location.from_json_expression(
                                "$.config.paths.validation"
                            ),
                            s3_data_type=tasks.S3DataType.S3_PREFIX,
                        )
                    ),
                ),
            ],
            output_data_config=tasks.OutputDataConfig(
                s3_output_location=tasks.S3Location.from_json_expression(
                    "$.config.paths.modelOutput"
                ),
                encryption_key=self.data.key,
            ),
            resource_config=tasks.ResourceConfig(
                instance_count=1,
                instance_type=ec2.InstanceType(self.config.training_instance_type.removeprefix("ml.")),
                volume_size=cdk.Size.gibibytes(self.config.training_volume_gb),
                volume_encryption_key=self.data.key,
            ),
            stopping_condition=tasks.StoppingCondition(
                max_runtime=cdk.Duration.seconds(self.config.training_max_runtime_seconds)
            ),
            vpc_config=tasks.VpcConfig(
                vpc=self.network.vpc,
                subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_ISOLATED),
            ),
            role=self.sagemaker_role,
            hyperparameters=self._hyperparameters(),
            integration_pattern=sfn.IntegrationPattern.RUN_JOB,
            result_path="$.training",
        )

        evaluate = self._processing_job_state(
            "EvaluateModel",
            job_name_prefix=f"{self.config.prefix}-eval",
            entry_script="evaluation/evaluate.py",
            arguments=[
                "--model-dir",
                "/opt/ml/processing/input/model",
                "--holdout-dir",
                "/opt/ml/processing/input/holdout",
                "--output-dir",
                "/opt/ml/processing/output",
                "--judge-model-id",
                self.config.judge_model_id,
            ],
            inputs=[
                {
                    "InputName": "model",
                    "AppManaged": False,
                    "S3Input": {
                        # SageMakerCreateTrainingJob surfaces the produced
                        # artifact here; it is the exact model.tar.gz this run
                        # just trained, not "whatever is latest".
                        "S3Uri.$": "$.training.ModelArtifacts.S3ModelArtifacts",
                        "LocalPath": "/opt/ml/processing/input/model",
                        "S3DataType": "S3Prefix",
                        "S3InputMode": "File",
                        "S3DataDistributionType": "FullyReplicated",
                        "S3CompressionType": "None",
                    },
                },
                {
                    "InputName": "holdout",
                    "AppManaged": False,
                    "S3Input": {
                        "S3Uri.$": "$.config.paths.holdout",
                        "LocalPath": "/opt/ml/processing/input/holdout",
                        "S3DataType": "S3Prefix",
                        "S3InputMode": "File",
                        "S3DataDistributionType": "FullyReplicated",
                        "S3CompressionType": "None",
                    },
                },
            ],
            outputs=[
                {
                    "OutputName": name,
                    "AppManaged": False,
                    "S3Output": {
                        "S3Uri.$": f"States.Format('{{}}/{name}', $.config.paths.evaluation)",
                        "LocalPath": f"/opt/ml/processing/output/{name}",
                        "S3UploadMode": "EndOfJob",
                    },
                }
                for name in ("metrics", "predictions")
            ],
            instance_type=self.config.evaluation_instance_type,
            result_path="$.evaluation",
            volume_gb=100,
            max_runtime_seconds=4 * 60 * 60,
        )

        gate = tasks.LambdaInvoke(
            self,
            "CheckEvaluationGate",
            lambda_function=self.gate_function,
            payload=sfn.TaskInput.from_object({"metricsUri.$": "$.config.paths.metricsFile"}),
            payload_response_only=True,
            result_path="$.verdict",
        )

        register = tasks.LambdaInvoke(
            self,
            "RegisterModelPackage",
            lambda_function=self.register_function,
            payload=sfn.TaskInput.from_object(
                {
                    "modelArtifactUri.$": "$.training.ModelArtifacts.S3ModelArtifacts",
                    "verdict.$": "$.verdict",
                    "runId.$": "$.config.runId",
                }
            ),
            payload_response_only=True,
            result_path="$.registration",
        )

        deploy = tasks.LambdaInvoke(
            self,
            "DeployEndpoint",
            lambda_function=self.deployment.deploy_function,
            payload=sfn.TaskInput.from_object(
                {
                    "modelPackageArn.$": "$.registration.modelPackageArn",
                    "runId.$": "$.config.runId",
                }
            ),
            payload_response_only=True,
            result_path="$.deployment",
        )

        rejected = sfn.Fail(
            self,
            "RejectedByGate",
            error="EvaluationGateRejected",
            cause_path=sfn.JsonPath.json_to_string(sfn.JsonPath.object_at("$.verdict.reasons")),
        )

        succeeded = sfn.Succeed(self, "Deployed")

        # Transient failures on the processing and training jobs are worth a
        # retry; a gate rejection is not, and is not routed here.
        for state in (prepare, evaluate):
            state.add_retry(
                errors=["SageMaker.AmazonSageMakerException", "States.TaskFailed"],
                interval=cdk.Duration.seconds(30),
                max_attempts=2,
                backoff_rate=2.0,
            )

        definition = (
            resolve_paths.next(prepare)
            .next(train)
            .next(evaluate)
            .next(gate)
            .next(
                sfn.Choice(self, "Approved?")
                .when(
                    sfn.Condition.boolean_equals("$.verdict.approved", True),
                    register.next(deploy).next(succeeded),
                )
                .otherwise(rejected)
            )
        )

        log_group = logs.LogGroup(
            self,
            "PipelineLogs",
            log_group_name=f"/aws/vendedlogs/states/{self.config.prefix}-pipeline",
            retention=logs.RetentionDays.THREE_MONTHS,
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )

        return sfn.StateMachine(
            self,
            "Pipeline",
            state_machine_name=f"{self.config.prefix}-pipeline",
            definition_body=sfn.DefinitionBody.from_chainable(definition),
            timeout=cdk.Duration.hours(36),
            tracing_enabled=True,
            logs=sfn.LogOptions(destination=log_group, level=sfn.LogLevel.ALL),
        )

    def _hyperparameters(self) -> dict[str, str]:
        """SageMaker hyperparameters are all strings on the wire.

        `sagemaker_program` and `sagemaker_submit_directory` are how the training
        toolkit locates our code: it downloads the tarball, unpacks it, and runs
        the named script from its root.
        """
        params = {
            "sagemaker_program": "train.py",
            "sagemaker_submit_directory": self.data.training_sourcedir_uri,
            "base-model-id": self.config.base_model_id,
            "epochs": str(self.config.epochs),
            "learning-rate": str(self.config.learning_rate),
            "lora-r": str(self.config.lora_r),
            "lora-alpha": str(self.config.lora_alpha),
            "max-seq-length": str(self.config.max_seq_length),
            "merge-adapter": "true",
        }
        if self.config.hf_token_secret_name:
            params["hf-token-secret"] = self.config.hf_token_secret_name
        return params
