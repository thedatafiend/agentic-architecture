# kagent Slack Support Bot — Reference Architecture

A read-only user-support agent built on [kagent](https://kagent.dev) (CNCF), running in an isolated/regulated Kubernetes cluster, with Slack reached only through a managed API gateway.

Design constraints:

- Isolated / regulated cluster — no direct internet egress
- All Slack traffic mediated by a managed API gateway
- Agent is strictly read-only; no mutating action is permitted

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

  subgraph SLACK["Slack Workspace - external SaaS"]
    U["Support user<br/>#help-channel @mention or /ask"]
    EV["Slack Events API"]
    U --> EV
  end

  subgraph DMZ["Managed API Gateway - only trust boundary crossing"]
    GIN["Ingress policy<br/>HMAC signature verify<br/>timestamp replay window<br/>WAF + rate limit + IP allowlist"]
    GOUT["Egress policy<br/>ALLOWLIST: chat.postMessage only<br/>Slack bot token held here<br/>DLP / PII scan on outbound"]
  end

  subgraph K8S["Isolated / regulated Kubernetes cluster - default-deny NetworkPolicy, mTLS mesh"]

    subgraph NS1["ns: slack-bridge"]
      BR["Slack bridge service<br/>3s ack, event_id dedupe<br/>session key = thread_ts"]
      Q[["Durable queue<br/>backpressure + retry"]]
      WK["Worker<br/>A2A client"]
      BR --> Q --> WK
    end

    subgraph NS2["ns: kagent-system"]
      CTRL["kagent controller<br/>reconciles CRDs"]
      AG["Agent CRD -> engine pod<br/>ADK runtime, A2A endpoint<br/>maxIterations bounded"]
      MC["ModelConfig CRD"]
      PG[("Postgres<br/>session state, TTL + encrypted")]
      CTRL -.reconciles.-> AG
      CTRL -.reconciles.-> MC
      AG --- PG
      MC -.model binding.-> AG
    end

    subgraph NS3["ns: agent-tools - READ-ONLY MCP tool servers"]
      T1["Knowledge MCP<br/>kb_search over runbooks, docs, past tickets"]
      T2["Ticketing MCP<br/>get_ticket, search_tickets"]
      T3["Telemetry MCP<br/>query_metrics, get_logs"]
      VDB[("Vector index<br/>pgvector / OpenSearch")]
      T1 --- VDB
    end

    subgraph LLM["ns: inference"]
      MODEL["Private model endpoint<br/>self-hosted vLLM<br/>or Bedrock via VPC endpoint"]
    end

    subgraph GOV["ns: platform-governance"]
      GRD["Guardrails sidecar<br/>IN: prompt-injection + PII scrub<br/>OUT: citation required, grounding check"]
      OTEL["OTel collector<br/>span-level traces, token + cost"]
      AUD[("Immutable audit store<br/>WORM: prompt, tools, doc IDs, answer, model+prompt version")]
      EVAL["Eval harness<br/>golden set, LLM-as-judge, canary gate"]
      OTEL --> AUD
      AUD --> EVAL
    end

  end

  subgraph GITOPS["Control plane governance"]
    ARGO["Argo CD - GitOps<br/>Agent / ModelConfig / MCPServer manifests"]
    POL["Kyverno / OPA admission<br/>rejects Agent CRDs referencing<br/>non-allowlisted or write-capable tools"]
    ARGO --> POL
  end

  EV -->|"HTTPS event"| GIN
  GIN -->|"mTLS"| BR
  WK -->|"A2A POST /api/a2a/kagent/support-agent"| AG
  AG -->|"MCP over mTLS"| T1
  AG -->|"MCP over mTLS"| T2
  AG -->|"MCP over mTLS"| T3
  AG -->|"private, no internet egress"| MODEL
  AG --- GRD
  AG -->|"answer + citations"| WK
  WK --> GOUT
  GOUT -->|"post in thread"| U

  AG -.traces.-> OTEL
  T1 -.traces.-> OTEL
  GRD -.violations.-> OTEL
  POL -.admits.-> CTRL
  EVAL -.promotes prompt/model version.-> ARGO

  classDef ext  fill:#eceff1,stroke:#546e7a,stroke-width:2px,color:#263238
  classDef ctl  fill:#ffe0b2,stroke:#e65100,stroke-width:2px,color:#3e2723
  classDef ro   fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
  classDef svc  fill:#bbdefb,stroke:#1565c0,stroke-width:2px,color:#0d47a1
  classDef core fill:#e1bee7,stroke:#6a1b9a,stroke-width:2px,color:#4a148c
  classDef data fill:#d7ccc8,stroke:#5d4037,stroke-width:2px,color:#3e2723
  classDef obs  fill:#b2dfdb,stroke:#00695c,stroke-width:2px,color:#004d40
  classDef mdl  fill:#f8bbd0,stroke:#ad1457,stroke-width:2px,color:#880e4f

  class U,EV ext
  class GIN,GOUT,POL,GRD,ARGO ctl
  class T1,T2,T3 ro
  class BR,Q,WK svc
  class CTRL,AG,MC core
  class PG,VDB,AUD data
  class OTEL,EVAL obs
  class MODEL mdl
```

## Request flow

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
    participant U as Slack user
    participant GW as Managed API Gateway
    participant BR as Slack bridge
    participant AG as kagent Agent (ADK engine)
    participant T as Read-only MCP tools
    participant M as Private model endpoint
    participant O as OTel / audit

    U->>GW: @support-bot "why is my batch job failing?"
    GW->>GW: HMAC signature + timestamp replay check, WAF, rate limit
    GW->>BR: forward event over mTLS
    BR-->>U: 200 ACK within 3s (eyes emoji / "looking into it")
    BR->>BR: dedupe on event_id, session = thread_ts
    BR->>AG: A2A message
    AG->>AG: input guardrail - PII scrub, injection classifier
    loop bounded, maxIterations
        AG->>M: plan / tool selection
        AG->>T: kb_search / get_ticket / query_metrics
        T-->>AG: documents + IDs
    end
    AG->>AG: output guardrail - citations required, grounding check
    AG-->>BR: answer + source links + confidence
    BR->>GW: reply payload
    GW->>U: chat.postMessage in thread
    AG->>O: spans, tokens, cost, tool calls, doc IDs
    U->>O: reaction feedback feeds eval set
```

## Enforcing read-only

Three independent layers, none of which is sufficient on its own to permit a write:

| Layer | Control | Enforced by |
|---|---|---|
| Tool | `Agent` CRD `toolNames` allowlists query verbs only | kagent Agent spec, GitOps-reviewed |
| Identity | Per-tool ServiceAccount with read-only RBAC and read-only downstream credentials | Kubernetes RBAC + source-system IAM |
| Network | Default-deny NetworkPolicy; gateway egress allowlist permits only `chat.postMessage` | Mesh egress gateway + managed API gateway |

The Slack bot token is held at the gateway and never enters the cluster, so a compromised agent pod still cannot call the Slack API directly.
