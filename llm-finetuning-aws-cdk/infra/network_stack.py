"""Isolated VPC for training, evaluation, and inference.

No NAT gateways and no internet gateway: every subnet is PRIVATE_ISOLATED, so
nothing in this VPC can reach the internet. Everything AWS-side is reached over
interface endpoints instead, which keeps cardholder-derived data on the AWS
network and gives a single place to see what the training job is allowed to
talk to.

The practical consequence is that the base model cannot be pulled from the
HuggingFace Hub at training time. That is the intended trade: stage the base
model into the artifacts bucket first (see README), or run this stack with a NAT
gateway in a non-regulated environment. Discovering this at deploy time is
better than discovering it after a training job has already been talking to the
public internet for an hour.
"""

from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_ec2 as ec2
from constructs import Construct

from .config import AppConfig

# Interface endpoints needed by SageMaker training/processing/hosting jobs
# running inside a VPC with no internet egress. Dropping one from this list
# produces a job that hangs and then times out rather than a clear error, so
# each entry notes why it is here.
INTERFACE_ENDPOINTS: dict[str, ec2.InterfaceVpcEndpointAwsService] = {
    "SageMakerApi": ec2.InterfaceVpcEndpointAwsService.SAGEMAKER_API,
    "SageMakerRuntime": ec2.InterfaceVpcEndpointAwsService.SAGEMAKER_RUNTIME,
    "EcrApi": ec2.InterfaceVpcEndpointAwsService.ECR,  # authorize + describe images
    "EcrDocker": ec2.InterfaceVpcEndpointAwsService.ECR_DOCKER,  # pull layers
    "CloudWatchLogs": ec2.InterfaceVpcEndpointAwsService.CLOUDWATCH_LOGS,
    "CloudWatchMonitoring": ec2.InterfaceVpcEndpointAwsService.CLOUDWATCH_MONITORING,
    "Sts": ec2.InterfaceVpcEndpointAwsService.STS,  # role assumption inside jobs
    "Kms": ec2.InterfaceVpcEndpointAwsService.KMS,  # envelope decrypt for S3 objects
    "SecretsManager": ec2.InterfaceVpcEndpointAwsService.SECRETS_MANAGER,
    "BedrockRuntime": ec2.InterfaceVpcEndpointAwsService.BEDROCK_RUNTIME,  # eval judge
}


class NetworkStack(cdk.Stack):
    def __init__(self, scope: Construct, construct_id: str, *, config: AppConfig, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.config = config

        self.vpc = ec2.Vpc(
            self,
            "Vpc",
            vpc_name=f"{config.prefix}-vpc",
            max_azs=2,
            nat_gateways=0,
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="Isolated",
                    subnet_type=ec2.SubnetType.PRIVATE_ISOLATED,
                    cidr_mask=24,
                )
            ],
        )

        # Security group for SageMaker jobs. No ingress rules -- jobs initiate
        # connections, nothing connects to them. Egress is left open because the
        # VPC itself has no route off-network; the isolation is topological, not
        # rule-based, which is harder to misconfigure.
        self.job_security_group = ec2.SecurityGroup(
            self,
            "JobSecurityGroup",
            vpc=self.vpc,
            description="SageMaker training, processing, and hosting jobs",
            allow_all_outbound=True,
        )

        # Distributed training on a multi-GPU instance needs the workers to talk
        # to each other. Without this the job hangs during NCCL rendezvous.
        self.job_security_group.add_ingress_rule(
            peer=self.job_security_group,
            connection=ec2.Port.all_traffic(),
            description="Inter-node traffic for distributed training",
        )

        # Gateway endpoint: no hourly cost, no ENI, and it covers the bulk of
        # the traffic (datasets and model artifacts).
        self.vpc.add_gateway_endpoint(
            "S3Endpoint",
            service=ec2.GatewayVpcEndpointAwsService.S3,
            subnets=[ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_ISOLATED)],
        )

        for name, service in INTERFACE_ENDPOINTS.items():
            self.vpc.add_interface_endpoint(
                f"{name}Endpoint",
                service=service,
                private_dns_enabled=True,
                security_groups=[self.job_security_group],
                subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_ISOLATED),
            )

        cdk.CfnOutput(self, "VpcId", value=self.vpc.vpc_id)
        cdk.CfnOutput(
            self,
            "SubnetIds",
            value=",".join(self.vpc.select_subnets(
                subnet_type=ec2.SubnetType.PRIVATE_ISOLATED
            ).subnet_ids),
        )
        cdk.CfnOutput(self, "JobSecurityGroupId", value=self.job_security_group.security_group_id)
