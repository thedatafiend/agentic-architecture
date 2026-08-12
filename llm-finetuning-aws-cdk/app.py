#!/usr/bin/env python3
"""CDK app entry point.

Stack order matters and is not arbitrary:

    Network -> Data -> Deployment -> Training

Training depends on Deployment because the pipeline's final step invokes the
deploy Lambda. Deployment deliberately knows nothing about Training -- it
receives a model package ARN at runtime -- which is what keeps the dependency
one-directional instead of circular.

Synthesizing runs the source bundling in infra/bundling.py, so `cdk deploy`
alone always ships the current contents of src/.
"""

from __future__ import annotations

import os

import aws_cdk as cdk

from infra.config import AppConfig
from infra.data_stack import DataStack
from infra.deployment_stack import DeploymentStack
from infra.network_stack import NetworkStack
from infra.training_stack import TrainingStack

app = cdk.App()
config = AppConfig.from_context(app)

env = cdk.Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
    region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1"),
)

network = NetworkStack(app, f"{config.prefix}-network", config=config, env=env)
data = DataStack(app, f"{config.prefix}-data", config=config, env=env)
deployment = DeploymentStack(
    app, f"{config.prefix}-deployment", config=config, network=network, data=data, env=env
)
training = TrainingStack(
    app,
    f"{config.prefix}-training",
    config=config,
    network=network,
    data=data,
    deployment=deployment,
    env=env,
)

for stack in (network, data, deployment, training):
    cdk.Tags.of(stack).add("Project", config.project)
    cdk.Tags.of(stack).add("Environment", config.env_name)
    # Tagged because these stacks process cardholder-derived data; scoping
    # questions ("what touches CHD?") should be answerable from tags.
    cdk.Tags.of(stack).add("DataClassification", "cardholder-derived")

app.synth()
