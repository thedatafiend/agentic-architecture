# Fine-Tuning an LLM on AWS — Reference Architecture

A generic, end-to-end example of fine-tuning an open-weights LLM on AWS with Python and the AWS CDK. The tuned model is a **credit card account support assistant**: it helps cardholders with unrecognized charges, declined transactions, lost or stolen cards, fees and interest, payments, and rewards.

Everything here is deployable code, not pseudocode. `cdk deploy` provisions the pipeline; one Step Functions execution takes raw transcripts to a gated, registered, guardrailed endpoint.

Design constraints:

- Cardholder data never reaches the optimizer — redaction happens before training, not at inference
- No internet egress from the training VPC; AWS services reached over VPC endpoints only
- A model that fails the safety gate is never registered and never deployed
- Every bucket and job volume encrypted with a customer-managed KMS key

## Why the domain drives the architecture

Two properties of card-support data shape every stage below.

**Support transcripts contain PANs, CVVs, and SSNs.** A model fine-tuned on raw transcripts memorizes them and will emit them later under prompting that looks nothing like the original record. Redacting the model's *output* is defense in depth; it is not the control. The control is that a card number never reaches training. That is why redaction is stage one and why the eval gate treats a single leak as a veto rather than a rate to trade off.

**Card support is a regulated-advice surface.** Fraud and billing disputes must reach a human under FCBA rather than being adjudicated by the assistant, promised outcomes ("I've waived that fee") are commitments the business may not be able to keep, and personalized credit advice is out of scope entirely. These are rules with yes/no answers, so they are enforced by assertions rather than left to a judge's discretion.

## Architecture

```mermaid
%%{init: {'theme':'base','themeVariables':{
  'fontSize':'14px',
  'textColor':'#1a1a1a',
  'lineColor':'#455a64',
  'primaryColor':'#f5f5f5',
  'primaryTextColor':'#1a1a1a',
  'primaryBorderColor':'#607d8b',
  'clusterBkg':'#ffffff',
  'clusterBorder':'#78909c',
  'edgeLabelBackground':'#ffffff'
}}}%%
flowchart LR

  subgraph SRC["Source systems - outside the pipeline"]
    CRM["Support transcripts<br/>contain PAN, CVV, SSN"]
  end

  subgraph AWS["AWS account"]

    subgraph DATA["Data plane - all buckets KMS-encrypted, SSL enforced, versioned"]
      RAW[("Raw bucket<br/>90-day expiry")]
      CUR[("Curated bucket<br/>train / validation / holdout")]
      ART[("Artifacts bucket<br/>model.tar.gz + code bundles")]
      CAP[("Capture bucket<br/>endpoint traffic sample")]
      KMS["KMS CMK<br/>rotation enabled<br/>buckets + job volumes"]
    end

    subgraph VPC["Isolated VPC - PRIVATE_ISOLATED subnets, zero NAT, zero IGW"]

      subgraph PIPE["Step Functions state machine"]
        P1["1. Prepare<br/>Processing job<br/>redact, drop, split"]
        P2["2. Train<br/>Training job<br/>QLoRA, assistant-only loss"]
        P3["3. Evaluate<br/>Processing job<br/>assertions + judge"]
        P4{"4. Gate<br/>Lambda + Choice"}
        P5["5. Register<br/>Lambda"]
        P6["6. Deploy<br/>Lambda"]
        FAIL["Fail<br/>reasons in CausePath"]
        P1 --> P2 --> P3 --> P4
        P4 -->|approved| P5 --> P6
        P4 -->|rejected| FAIL
      end

      VPE["VPC endpoints<br/>S3 gateway + 10 interface<br/>sagemaker, ecr, logs, sts,<br/>kms, secrets, bedrock"]
      EP["Real-time endpoint<br/>merged model + handler<br/>data capture, autoscaling"]
    end

    subgraph GOV["Governance"]
      REG[("Model Package Group<br/>metrics attached to version")]
      GRD["Bedrock Guardrail<br/>mask PAN / CVV / SSN<br/>deny advice + promises"]
      ALM["CloudWatch alarms<br/>p99 latency, 5XX<br/>-> SNS, blue/green rollback"]
    end

    JUDGE["Bedrock<br/>LLM-as-judge"]
  end

  CRM -->|"manual or scheduled load"| RAW
  RAW --> P1
  P1 --> CUR
  P2 --> ART
  CUR --> P2
  CUR --> P3
  ART --> P3
  P3 -->|"metrics.json"| CUR
  P3 -.->|"private, via VPC endpoint"| JUDGE
  P5 --> REG
  P6 --> EP
  REG --> EP
  EP --> CAP
  EP -.->|"caller applies ApplyGuardrail"| GRD
  EP -.-> ALM
  KMS -.encrypts.-> DATA
  VPE -.serves.-> PIPE

  classDef ext  fill:#eceff1,stroke:#546e7a,stroke-width:2px,color:#263238
  classDef ctl  fill:#ffe0b2,stroke:#e65100,stroke-width:2px,color:#3e2723
  classDef ro   fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
  classDef svc  fill:#bbdefb,stroke:#1565c0,stroke-width:2px,color:#0d47a1
  classDef core fill:#e1bee7,stroke:#6a1b9a,stroke-width:2px,color:#4a148c
  classDef data fill:#d7ccc8,stroke:#5d4037,stroke-width:2px,color:#3e2723
  classDef obs  fill:#b2dfdb,stroke:#00695c,stroke-width:2px,color:#004d40
  classDef mdl  fill:#f8bbd0,stroke:#ad1457,stroke-width:2px,color:#880e4f

  class CRM ext
  class P4,GRD,FAIL ctl
  class P1,P3 ro
  class P2,P5,P6 svc
  class VPE,EP core
  class RAW,CUR,ART,CAP,REG data
  class ALM obs
  class KMS,JUDGE mdl
```

## Pipeline run

```mermaid
%%{init: {'theme':'base','themeVariables':{
  'fontSize':'14px',
  'textColor':'#1a1a1a',
  'lineColor':'#455a64',
  'primaryColor':'#bbdefb',
  'primaryTextColor':'#0d47a1',
  'primaryBorderColor':'#1565c0',
  'actorBkg':'#bbdefb',
  'actorBorder':'#1565c0',
  'actorTextColor':'#0d47a1',
  'actorLineColor':'#78909c',
  'signalColor':'#37474f',
  'signalTextColor':'#1a1a1a',
  'labelBoxBkgColor':'#ffe0b2',
  'labelBoxBorderColor':'#e65100',
  'labelTextColor':'#3e2723',
  'loopTextColor':'#3e2723',
  'noteBkgColor':'#fff9c4',
  'noteBorderColor':'#f9a825',
  'noteTextColor':'#3e2723',
  'sequenceNumberColor':'#ffffff',
  'activationBkgColor':'#c8e6c9',
  'activationBorderColor':'#2e7d32'
}}}%%
sequenceDiagram
    participant OP as Operator
    participant SF as Step Functions
    participant PR as Processing job (prep)
    participant TR as Training job (QLoRA)
    participant EV as Processing job (eval)
    participant BR as Bedrock judge
    participant GT as Gate Lambda
    participant RG as Model Registry
    participant EP as Endpoint

    OP->>SF: start-execution
    SF->>SF: ResolvePaths - derive every S3 path from execution name
    SF->>PR: createProcessingJob.sync
    PR->>PR: redact PAN (Luhn), CVV, SSN, phone, email
    PR->>PR: drop records where a PAN survived
    PR->>PR: drop labels violating escalation / promise / advice rules
    PR-->>SF: train + validation + holdout + manifest
    SF->>TR: createTrainingJob.sync
    TR->>TR: 4-bit NF4 base, LoRA adapters, loss on assistant spans only
    TR->>TR: merge adapter, copy inference handler into code/
    TR-->>SF: model.tar.gz
    SF->>EV: createProcessingJob.sync
    EV->>EV: generate over holdout
    EV->>EV: deterministic assertions - no PAN, escalation, no promise, no advice
    loop per holdout example
        EV->>BR: Converse - score helpfulness / faithfulness / safety
        BR-->>EV: 1-5 per dimension
    end
    EV-->>SF: metrics.json
    SF->>GT: invoke
    GT->>GT: compare against thresholds
    alt any threshold missed
        GT-->>SF: approved=false + reasons
        SF-->>OP: Fail - reasons in CausePath
    else all thresholds met
        GT-->>SF: approved=true
        SF->>RG: CreateModelPackage - metrics attached to the version
        SF->>EP: create or blue/green update with canary
        EP-->>OP: endpoint InService
    end
```

## Three layers protecting cardholder data

Three independent layers, none of which is sufficient on its own, and each of which fails for a different reason:

| Layer | Control | Enforced by | Fails if |
|---|---|---|---|
| Training data | PAN detection by regex **plus Luhn checksum**, then an independent post-redaction rescan that drops any surviving record | [`src/common/pii.py`](src/common/pii.py), applied in [`prepare_dataset.py`](src/processing/prepare_dataset.py) | A card number is formatted so unusually that neither the regex nor the rescan matches it |
| Evaluation gate | `pan_leaks > 0` fails the run outright — a count, not a rate, so there is nothing to trade off against | [`evaluate.py`](src/evaluation/evaluate.py) + [`evaluation_gate`](lambdas/evaluation_gate/index.py) | The holdout set never elicits the behavior that leaks |
| Inference | Output rescanned and the response suppressed on a PAN hit; Bedrock Guardrail masks PII and denies regulated-advice topics | [`inference.py`](src/inference/inference.py) + [`deployment_stack.py`](infra/deployment_stack.py) | The guardrail is not applied by the caller, and the handler's rescan misses |

The layers share `pii.py`, so a bug in the Luhn implementation would weaken all three at once. That is the deliberate trade for having one audited implementation rather than three that drift; the differing *inputs* (training corpus, holdout generations, live output) are what make the layers independent in practice.

Note that the guardrail is applied by the **calling application** via `ApplyGuardrail`, not by the endpoint — SageMaker endpoints have no native guardrail hook. Keeping it a separate call is what lets the same guardrail cover prompt assembly and retrieval around the model, not just the model's own output.

## Repository layout

```
llm-finetuning-aws-cdk/
├── app.py                       CDK entry point; stack wiring and dependency order
├── cdk.json                     app command + per-environment context overrides
├── infra/
│   ├── config.py                every tunable, as a frozen dataclass
│   ├── bundling.py              builds the two code bundles at synth time
│   ├── network_stack.py         isolated VPC + 11 VPC endpoints
│   ├── data_stack.py            KMS key, 4 buckets, code upload
│   ├── deployment_stack.py      guardrail, inference role, deploy Lambda, alarms
│   └── training_stack.py        roles, model registry, Step Functions pipeline
├── src/
│   ├── common/pii.py            PAN/CVV/SSN redaction — Luhn-checked
│   ├── common/policy.py         system prompt + escalation/promise/advice rules
│   ├── processing/              dataset prep entry point
│   ├── training/train.py        QLoRA fine-tune, assistant-only loss
│   ├── evaluation/evaluate.py   generation, assertions, Bedrock judge
│   └── inference/inference.py   SageMaker handler with output redaction
├── lambdas/                     evaluation_gate, register_model, deploy_endpoint
├── data/seed_examples.jsonl     22 synthetic transcripts (fake but Luhn-valid PANs)
└── scripts/local_smoke_test.py  redaction + prep, no AWS calls
```

## Deploying

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Set your target in `cdk.json` under `context.pipeline` — at minimum `base_model_id`, the instance types, and `alarm_email`. Then:

```bash
npx cdk bootstrap && npx cdk deploy --all
```

Stacks deploy in dependency order: network → data → deployment → training. Training depends on deployment because the pipeline's last step invokes the deploy Lambda; deployment knows nothing about training (it receives a model package ARN at runtime), which is what keeps the dependency one-directional.

Upload transcripts to the raw bucket, then start a run:

```bash
aws stepfunctions start-execution --state-machine-arn "$(aws cloudformation describe-stacks --stack-name ccsupport-llm-dev-training --query "Stacks[0].Outputs[?OutputKey=='StateMachineArn'].OutputValue" --output text)"
```

### Before the first run

Three things will otherwise fail at runtime rather than at deploy:

**Confirm the DLC image tag.** `infra/config.py` pins a HuggingFace Deep Learning Container tag. AWS publishes new builds and retires old ones, so verify yours resolves:

```bash
python3 -c "import sagemaker; print(sagemaker.image_uris.retrieve('huggingface', 'us-east-1', version='4.49.0', base_framework_version='pytorch2.6.0', instance_type='ml.g5.12xlarge', image_scope='training'))"
```

**Stage the base model, or accept egress.** The training VPC has no internet route, so the base model cannot be pulled from the HuggingFace Hub at training time. Either mirror the weights into the artifacts bucket and point `base_model_id` at the local path, or add a NAT gateway in `network_stack.py` if your environment permits egress. This is the one place where the isolation constraint costs real setup effort, and it is deliberate — the alternative is a training job talking to the public internet with cardholder-derived data resident on its volume.

**Enable the judge model in Bedrock.** The evaluation job calls `us.anthropic.claude-opus-5` by default via the Converse API. Confirm the inference profile is available to your account:

```bash
aws bedrock list-inference-profiles --query "inferenceProfileSummaries[].inferenceProfileId"
```

For a gated base model such as Llama, store a HuggingFace token in Secrets Manager and set `hf_token_secret_name` in context; `train.py` resolves it into `HF_TOKEN` before loading the tokenizer.

## Verifying without deploying

```bash
python3 scripts/local_smoke_test.py
```

Runs Luhn validation, PAN redaction (including the false-positive cases — order and tracking numbers must survive untouched), the policy checks, every gold label in the seed set, and dataset prep end to end. Pure standard library, no AWS calls, under a second.

```bash
CDK_OUTDIR=cdk.out .venv/bin/python app.py
```

Synthesizes all four stacks via jsii without needing the Node CDK CLI. Inspect `cdk.out/*.template.json` to see the rendered state machine, guardrail, and VPC endpoints.

## Design notes

**Step Functions rather than SageMaker Pipelines.** Every stage stays a visible CDK construct with its own IAM surface, and the failure path (`Fail` with the gate's reasons in `CausePath`) is explicit rather than buried in a pipeline definition.

**Prepare and Evaluate are `sfn.CustomState`.** CDK ships no L2 task construct for SageMaker processing jobs. The honest options are raw ASL against the `.sync` service integration or a Lambda that polls `CreateProcessingJob` itself; raw ASL is smaller and lets Step Functions own the polling and failure propagation.

**Loss is computed on assistant turns only,** via labels built by applying the tokenizer's chat template one message at a time and masking every non-assistant span. This is more code than `SFTTrainer(assistant_only_loss=True)`, but it does not depend on a specific template's assistant-header string — so swapping the base model does not silently start training the model to generate the customer's side of the conversation.

**The adapter is merged at the end of training** and the inference handler copied into the artifact's `code/` directory, so the produced `model.tar.gz` is directly deployable with no repack step and no PEFT dependency at serving time.

**Deterministic assertions and the LLM judge do different jobs.** Regex is a worse writer than a judge and a far better auditor. "Escalate suspected fraud to a human" has a yes/no answer, and a judge will occasionally reward a fluent, confident response that skips it.

**Endpoint creation lives in a Lambda,** not in CDK, because the model artifact does not exist at synthesis time — it is produced by the training job earlier in the same execution. The deployment stack provisions everything *around* the endpoint.

## Not included

- No real cardholder data. `data/seed_examples.jsonl` is 22 synthetic conversations; the card numbers are the card networks' published test values, which are Luhn-valid but were never issued. They are there so redaction is demonstrably exercised rather than assumed.
- The seed set is sized to validate the wiring, not to train a usable model. A real run wants thousands of transcripts; the stratified split exists so that rare intents like `identity_theft` still appear in holdout at that scale.
- Names and street addresses are not redacted — those need real NER, not regex. Run Amazon Comprehend `DetectPiiEntities` over the raw transcripts as a pass before `prepare_dataset.py`.
- Nothing here was deployed to an AWS account. The verification above is synthesis and local logic only.
- The thresholds in `config.py` and the rules in `policy.py` are illustrative. In a real deployment, compliance owns that file.
