# Oracle ERP Cloud Navigator Agent

Production-oriented LangGraph supervisor for Oracle ERP Cloud that routes user queries to six specialist agents, executes only official Oracle REST APIs, verifies every live result against the pod, and stores only high-confidence trajectories for replay.

## Modules

- AP: `invoices`, `invoiceHolds`, `paymentProcessRequests`, `paymentsExternalPayees`
- PO: `purchaseOrders`
- GL: `ledgers`, `journalBatches`, `journalHeaders`
- CM: `cashBankAccounts`, `cashBankAccountTransfers`
- FA: `assets`
- BIP: `/xmlpserver/services/rest/v1/reports`, report parameter inspection, and report execution hooks

## Core behavior

- Multi-resource execution through `multi_call_erp_rest`
- Live baseline refresh through `baseline_data_generator`
- Mandatory verifier node through `verify_against_live`
- Trajectory replay through ChromaDB
- Reflection and storage only when verification passes and user feedback is strong
- Strict JSON final outputs
- Optional BI Publisher report profiles for reporting-grade AP, GL, and trace questions

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Environment

Copy `.env.example` to `.env` and set the values.

Required:

- `ORACLE_ERP_BASE_URL`
- `ORACLE_USERNAME`
- `ORACLE_PASSWORD`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_DEPLOYMENT`

Optional:

- `AZURE_OPENAI_API_VERSION`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `ORACLE_VERIFY_SSL`
- `ORACLE_REQUEST_TIMEOUT`
- `ORACLE_UI_BASE_URL`
- `CHROMA_PERSIST_DIR`
- `ORACLE_DEEP_LINK_TEMPLATE_INVOICE`
- `ORACLE_DEEP_LINK_TEMPLATE_PURCHASE_ORDER`
- `ORACLE_DEEP_LINK_TEMPLATE_LEDGER`
- `ORACLE_DEEP_LINK_TEMPLATE_BANK_ACCOUNT`
- `ORACLE_DEEP_LINK_TEMPLATE_ASSET`
- `ORACLE_DEEP_LINK_TEMPLATE_BIP_REPORT`
- `ORACLE_BIP_DOUBLE_ENCODE_SLASH`
- `ORACLE_BIP_TEMP_ENABLED`
- `ORACLE_BIP_SOAP_VERIFIED`
- `ORACLE_BIP_TEMP_FOLDER`
- `ORACLE_BIP_HELPER_PATH`
- `ORACLE_BIP_TEMP_ARTIFACT_DIR`
- `ORACLE_BIP_REPORT_AP_AGING`
- `ORACLE_BIP_PARAMS_AP_AGING`
- `ORACLE_BIP_REPORT_AP_INVOICE_DETAILS`
- `ORACLE_BIP_PARAMS_AP_INVOICE_DETAILS`
- `ORACLE_BIP_REPORT_AP_SUPPLIER_MASTER`
- `ORACLE_BIP_PARAMS_AP_SUPPLIER_MASTER`
- `ORACLE_BIP_REPORT_SUPPLIER_SPEND`
- `ORACLE_BIP_PARAMS_SUPPLIER_SPEND`
- `ORACLE_BIP_REPORT_AP_PAYMENT_HISTORY`
- `ORACLE_BIP_PARAMS_AP_PAYMENT_HISTORY`
- `ORACLE_BIP_REPORT_AP_CREDIT_MEMO_ACTIVITY`
- `ORACLE_BIP_PARAMS_AP_CREDIT_MEMO_ACTIVITY`
- `ORACLE_BIP_REPORT_AP_TO_GL_TRACE`
- `ORACLE_BIP_PARAMS_AP_TO_GL_TRACE`
- `ORACLE_BIP_REPORT_SLA_TRACE`
- `ORACLE_BIP_PARAMS_SLA_TRACE`
- `ORACLE_BIP_REPORT_GL_JOURNAL_ACTIVITY`
- `ORACLE_BIP_PARAMS_GL_JOURNAL_ACTIVITY`
- `ORACLE_BIP_REPORT_GL_TRIAL_BALANCE`
- `ORACLE_BIP_PARAMS_GL_TRIAL_BALANCE`

## Run the UI

```bash
streamlit run app.py
```

The UI shows:

- live verification status
- last baseline refresh per module
- replay notices such as `Replaying verified path from query #...`
- the strict JSON payload returned by the supervisor

## Azure OpenAI

The planner uses Azure OpenAI automatically when these variables are present:

- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_DEPLOYMENT`

It falls back to standard OpenAI only if the Azure variables are absent and `OPENAI_API_KEY` is set.

## Scheduled baseline refresh

Refresh once:

```bash
python baseline_refresh.py --module all
```

Refresh on an interval:

```bash
python baseline_refresh.py --module GL --interval-minutes 60
```

## Self-learning design

The self-learning path is deliberately conservative.

1. The supervisor routes the query to a specialist module.
2. The baseline node loads or refreshes live reference data into ChromaDB.
3. The trajectory replayer searches the `oracle_trajectory_memory` collection for a verified match with similarity above 85%.
4. If a verified match exists, the exact stored plan is replayed.
5. If no match exists, the specialist planner produces a constrained plan using only official resources for that module.
6. `multi_call_erp_rest` executes the live REST calls.
7. The verifier node reruns the same calls and compares payloads. Confidence below 90% forces a retry and then a user-facing confirmation request.
8. The reflector scores reward and hallucination after the run. A trajectory is stored only when:
   - live verification confidence is at least 90
   - user feedback is present
   - reward is at least 90

This keeps the memory store limited to verified, user-confirmed runs rather than speculative plans.

## Zero-hallucination guardrails

- No final answer is produced from model text alone.
- Final JSON is built only from tool outputs, stored verified trajectories, or user-supplied identifiers.
- Deep links are generated either from explicit environment templates or from verified REST URLs.
- When the planner lacks enough identifiers, it asks the user instead of guessing.
- Verification always runs after live execution, and low-confidence runs are never stored as reusable trajectories.
- When a question requires audit history, security configuration, SLA traceability, or reporting datasets that are not configured, the planner returns an explicit capability gap instead of fabricating a partial answer.

## Reporting profiles

For reporting-grade questions such as supplier spend, AP aging, payment history, GL trial balance, or AP-to-GL trace, configure tenant-specific BI Publisher report paths in `.env`.

The planner will:

1. recognize the reporting intent
2. inspect the report parameter metadata endpoint
3. run the configured BI Publisher report
4. return a capability gap immediately if the report profile is not configured

If a persistent report profile is not configured and temporary SOAP mode is enabled, the agent can fall back to a temporary BI Publisher data-model extract for supported question classes. This path is intentionally gated behind:

- `ORACLE_BIP_TEMP_ENABLED=true`
- `ORACLE_BIP_SOAP_VERIFIED=true`
- a verified Fusion SaaS temp folder such as `/Custom/CodexTemp`
- the packaged helper at `scripts/bip_publisher_helper.py` or an override via `ORACLE_BIP_HELPER_PATH`

The temporary path:

1. generates a unique temporary `.xdm` package
2. uploads it through BI Publisher SOAP
3. runs the data model
4. converts XML to CSV locally
5. attempts cleanup in reverse order

## Main files

- `langgraph_agent.py`: supervisor graph with routing, replay, execution, verification, finalization, and reflection
- `tools.py`: Oracle REST tools, baseline refresh, verification, deep-link generation, and reflection storage
- `module_agents.py`: module-specific prompts, official resource catalog, and constrained planning
- `learning_layer.py`: ChromaDB baseline and trajectory memory
- `baseline_refresh.py`: repeatable baseline refresh job
- `app.py`: Streamlit UI
