from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from langchain_openai import AzureChatOpenAI, ChatOpenAI
from pydantic import BaseModel, Field


MODULES = ("AP", "PO", "GL", "CM", "FA", "BIP")
ENTITY_STOPWORDS = {
    "detail",
    "details",
    "for",
    "from",
    "with",
    "show",
    "find",
    "get",
    "list",
    "latest",
    "recent",
    "created",
    "create",
    "journal",
    "journals",
    "batch",
    "batches",
    "supplier",
    "invoice",
    "invoices",
    "payment",
    "payments",
    "status",
}


@dataclass(frozen=True)
class ResourceSpec:
    name: str
    path_template: str
    description: str
    object_type: str
    endpoint_type: str = "erp"
    default_fields: tuple[str, ...] = ()
    allowed_filters: tuple[str, ...] = ()
    identifier_field: str = "id"
    path_params: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModuleAgentSpec:
    module: str
    title: str
    description: str
    keywords: tuple[str, ...]
    baseline_resources: tuple[str, ...]
    resources: dict[str, ResourceSpec]
    system_prompt: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "system_prompt", self._build_system_prompt())

    def _build_system_prompt(self) -> str:
        resource_lines = []
        for resource in self.resources.values():
            resource_lines.append(
                f"- {resource.name}: {resource.description}; allowed filters: {', '.join(resource.allowed_filters) or 'none'}; "
                f"default fields: {', '.join(resource.default_fields) or 'server default'}"
            )
        return (
            f"You are the {self.title} specialist for Oracle ERP Cloud.\n"
            f"Module: {self.module}\n"
            f"Rules:\n"
            f"1. Use only the listed official Oracle REST resources.\n"
            f"2. Never invent IDs, names, deep links, or steps.\n"
            f"3. If the user did not supply enough identifiers, ask for them instead of guessing.\n"
            f"4. Use exact Oracle q filter values. Do not use SQL wildcards such as % or * unless the user explicitly asks for a literal value containing them.\n"
            f"5. Return planning JSON only. Do not include prose.\n"
            f"6. Prefer the minimum number of verified REST calls, but use multiple calls when the query explicitly spans resources.\n"
            f"Resources:\n" + "\n".join(resource_lines)
        )


class PlannedCall(BaseModel):
    resource: str
    method: str = Field(default="GET")
    fields: list[str] = Field(default_factory=list)
    filters: dict[str, str] = Field(default_factory=dict)
    limit: int = Field(default=5, ge=1, le=50)
    path_values: dict[str, str] = Field(default_factory=dict)
    query_params: dict[str, str] = Field(default_factory=dict)
    reason: str = ""


class PlannedQuery(BaseModel):
    summary: str
    calls: list[PlannedCall] = Field(default_factory=list)
    needs_user_input: bool = False
    missing_inputs: list[str] = Field(default_factory=list)
    user_prompt: str = ""


RESOURCE_SPECS = {
    "AP": ModuleAgentSpec(
        module="AP",
        title="Payables / Invoice",
        description="Invoices, invoice holds, and payables context.",
        keywords=("invoice", "payable", "supplier", "payment", "hold"),
        baseline_resources=("suppliers", "businessUnits", "invoices", "invoiceHolds", "paymentProcessRequests", "paymentsExternalPayees"),
        resources={
            "suppliers": ResourceSpec(
                name="suppliers",
                path_template="suppliers",
                description="Supplier master records used for exact-name resolution.",
                object_type="supplier",
                default_fields=("SupplierId", "SupplierNumber", "Supplier"),
                allowed_filters=("SupplierId", "SupplierNumber", "Supplier"),
                identifier_field="SupplierId",
            ),
            "businessUnits": ResourceSpec(
                name="businessUnits",
                path_template="businessUnitsLOV",
                description="Business unit lookup values.",
                object_type="business_unit",
                default_fields=("BusinessUnitId", "BusinessUnit", "Name"),
                allowed_filters=("BusinessUnitId", "BusinessUnit", "Name"),
                identifier_field="BusinessUnitId",
            ),
            "invoices": ResourceSpec(
                name="invoices",
                path_template="invoices",
                description="Invoice headers and attributes.",
                object_type="invoice",
                default_fields=("InvoiceId", "InvoiceNumber", "BusinessUnit", "Supplier", "InvoiceAmount", "InvoiceDate", "InvoiceCurrency", "ApprovalStatus"),
                allowed_filters=("InvoiceId", "InvoiceNumber", "BusinessUnit", "Supplier", "SupplierSite", "InvoiceDate", "InvoiceCurrency", "PayGroup"),
                identifier_field="InvoiceId",
            ),
            "invoiceHolds": ResourceSpec(
                name="invoiceHolds",
                path_template="invoiceHolds",
                description="Invoice hold details.",
                object_type="invoice_hold",
                default_fields=("InvoiceId", "InvoiceNumber", "HoldCode", "HoldReason"),
                allowed_filters=("InvoiceId", "InvoiceNumber", "HoldCode"),
                identifier_field="InvoiceId",
            ),
            "paymentProcessRequests": ResourceSpec(
                name="paymentProcessRequests",
                path_template="paymentProcessRequests",
                description="Payment process request headers used for payment-run monitoring.",
                object_type="payment_process_request",
                default_fields=(),
                allowed_filters=(),
                identifier_field="PaymentProcessRequestId",
            ),
            "paymentsExternalPayees": ResourceSpec(
                name="paymentsExternalPayees",
                path_template="paymentsExternalPayees",
                description="External payees and payee payment setup used for supplier payment routing.",
                object_type="external_payee",
                default_fields=(),
                allowed_filters=(),
                identifier_field="ExternalPayeeId",
            ),
        },
    ),
    "PO": ModuleAgentSpec(
        module="PO",
        title="Procurement",
        description="Purchase orders and procurement execution.",
        keywords=("purchase order", "po", "buyer", "procurement", "requisition"),
        baseline_resources=("suppliers", "purchaseOrders",),
        resources={
            "suppliers": ResourceSpec(
                name="suppliers",
                path_template="suppliers",
                description="Supplier master records used for exact-name resolution.",
                object_type="supplier",
                default_fields=("SupplierId", "SupplierNumber", "Supplier"),
                allowed_filters=("SupplierId", "SupplierNumber", "Supplier"),
                identifier_field="SupplierId",
            ),
            "purchaseOrders": ResourceSpec(
                name="purchaseOrders",
                path_template="purchaseOrders",
                description="Procurement purchase orders.",
                object_type="purchase_order",
                default_fields=("POHeaderId", "OrderNumber", "Supplier", "ProcurementBU", "Buyer", "Total", "CurrencyCode", "Status", "CreationDate"),
                allowed_filters=("POHeaderId", "OrderNumber", "Supplier", "Buyer", "Status", "CurrencyCode", "ProcurementBU", "CreationDate"),
                identifier_field="POHeaderId",
            ),
        },
    ),
    "GL": ModuleAgentSpec(
        module="GL",
        title="General Ledger",
        description="Ledgers, journal batches, and journal headers.",
        keywords=("ledger", "journal", "gl", "balance", "batch"),
        baseline_resources=("ledgerLookup", "journalBatches"),
        resources={
            "ledgerLookup": ResourceSpec(
                name="ledgerLookup",
                path_template="ledgersLOV",
                description="Ledger lookup values used for exact ledger resolution.",
                object_type="ledger",
                default_fields=("LedgerId", "Ledger", "Name"),
                allowed_filters=("LedgerId", "Ledger", "Name"),
                identifier_field="LedgerId",
            ),
            "ledgers": ResourceSpec(
                name="ledgers",
                path_template="ledgers",
                description="Ledger master data.",
                object_type="ledger",
                default_fields=("LedgerId", "Name", "ShortName", "ChartOfAccounts", "CurrencyCode"),
                allowed_filters=("LedgerId", "Name", "ShortName", "CurrencyCode"),
                identifier_field="LedgerId",
            ),
            "journalBatches": ResourceSpec(
                name="journalBatches",
                path_template="journalBatches",
                description="Journal batch headers.",
                object_type="journal_batch",
                default_fields=("JeBatchId", "BatchName", "LedgerId", "Status", "AccountingPeriod"),
                allowed_filters=("JeBatchId", "BatchName", "LedgerId", "Status", "AccountingPeriod"),
                identifier_field="JeBatchId",
            ),
            "journalHeaders": ResourceSpec(
                name="journalHeaders",
                path_template="journalBatches/{JeBatchId}/child/journalHeaders",
                description="Journal headers under a batch.",
                object_type="journal_header",
                default_fields=("JournalHeaderId", "Name", "LedgerId", "AccountingPeriod", "Status"),
                allowed_filters=("JournalHeaderId", "Name", "LedgerId", "AccountingPeriod", "Status"),
                identifier_field="JournalHeaderId",
                path_params=("JeBatchId",),
            ),
        },
    ),
    "CM": ModuleAgentSpec(
        module="CM",
        title="Cash Management",
        description="Bank accounts and cash bank transfers.",
        keywords=("cash", "bank", "reconciliation", "transfer", "bank account"),
        baseline_resources=("bankAccounts", "cashBankAccountTransfers"),
        resources={
            "bankAccounts": ResourceSpec(
                name="bankAccounts",
                path_template="cashBankAccounts",
                description="Cash management bank accounts.",
                object_type="bank_account",
                default_fields=("BankAccountId", "BankAccountName", "BankAccountNumber", "CurrencyCode", "BankName"),
                allowed_filters=("BankAccountId", "BankAccountName", "BankAccountNumber", "CurrencyCode", "BankName"),
                identifier_field="BankAccountId",
            ),
            "cashBankAccountTransfers": ResourceSpec(
                name="cashBankAccountTransfers",
                path_template="cashBankAccountTransfers",
                description="Cash bank account transfers.",
                object_type="cash_transfer",
                default_fields=("TransferId", "TransferStatus", "TransferDate", "BankAccountId", "Amount"),
                allowed_filters=("TransferId", "TransferStatus", "BankAccountId", "TransferDate"),
                identifier_field="TransferId",
            ),
        },
    ),
    "FA": ModuleAgentSpec(
        module="FA",
        title="Fixed Assets",
        description="Asset inquiry.",
        keywords=("asset", "fixed asset", "depreciation", "book"),
        baseline_resources=("assets",),
        resources={
            "assets": ResourceSpec(
                name="assets",
                path_template="assets",
                description="Fixed asset records.",
                object_type="asset",
                default_fields=("AssetId", "AssetNumber", "Description", "Book", "Category", "Cost"),
                allowed_filters=("AssetId", "AssetNumber", "Book", "Category", "Description"),
                identifier_field="AssetId",
            ),
        },
    ),
    "BIP": ModuleAgentSpec(
        module="BIP",
        title="BI Publisher",
        description="BI Publisher report discovery.",
        keywords=("bi publisher", "bip", "report", "xmlp", "data model"),
        baseline_resources=("reports",),
        resources={
            "reports": ResourceSpec(
                name="reports",
                path_template="reports",
                description="BI Publisher report catalog list.",
                object_type="bip_report",
                endpoint_type="bip",
                default_fields=(),
                allowed_filters=("path", "name", "description"),
                identifier_field="path",
            ),
            "reportDefinition": ResourceSpec(
                name="reportDefinition",
                path_template="reports/{reportPath}",
                description="BI Publisher report definition metadata for a specific report path.",
                object_type="bip_report",
                endpoint_type="bip",
                default_fields=(),
                allowed_filters=(),
                identifier_field="reportPath",
                path_params=("reportPath",),
            ),
            "reportParameters": ResourceSpec(
                name="reportParameters",
                path_template="reports/{reportPath}/parameters",
                description="BI Publisher report parameter metadata for a specific report path.",
                object_type="bip_report_parameters",
                endpoint_type="bip_parameters",
                default_fields=(),
                allowed_filters=(),
                identifier_field="reportPath",
                path_params=("reportPath",),
            ),
            "reportRun": ResourceSpec(
                name="reportRun",
                path_template="reports/{reportPath}/run",
                description="BI Publisher report execution endpoint for a specific report path.",
                object_type="bip_report_run",
                endpoint_type="bip_run",
                default_fields=(),
                allowed_filters=(),
                identifier_field="reportPath",
                path_params=("reportPath",),
            ),
            "temporaryExtract": ResourceSpec(
                name="temporaryExtract",
                path_template="temporaryExtract",
                description="Temporary BI Publisher SOAP data-model extract path.",
                object_type="bip_temp_extract",
                endpoint_type="bip_temp",
                default_fields=(),
                allowed_filters=(),
                identifier_field="tempObjectPath",
            ),
        },
    ),
}


def get_module_spec(module: str) -> ModuleAgentSpec:
    return RESOURCE_SPECS[module]


def guess_module_from_query(user_query: str) -> str:
    lowered = user_query.lower()
    if "supplier" in lowered and any(token in lowered for token in ("bank account", "bank accounts", "active sites", "tax registration")):
        return "AP"
    if any(token in lowered for token in ("journal", "journals", "batch", "batches")) and any(
        token in lowered for token in ("invoice", "invoices", "supplier", "payable", "ap ")
    ):
        return "GL"
    scores: dict[str, int] = {}
    for module, spec in RESOURCE_SPECS.items():
        scores[module] = sum(keyword in lowered for keyword in spec.keywords)
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "AP"
    return best


def _create_llm() -> ChatOpenAI:
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
    azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    if azure_endpoint and azure_api_key and azure_deployment:
        return AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            azure_deployment=azure_deployment,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            temperature=0,
        )

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            api_key=openai_api_key,
        )

    raise ValueError(
        "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT "
        "for Azure OpenAI, or OPENAI_API_KEY for standard OpenAI."
    )


def _resource_summary(module_spec: ModuleAgentSpec) -> list[dict[str, Any]]:
    summary = []
    for resource in module_spec.resources.values():
        summary.append(
            {
                "name": resource.name,
                "path_template": resource.path_template,
                "allowed_filters": list(resource.allowed_filters),
                "default_fields": list(resource.default_fields),
                "path_params": list(resource.path_params),
            }
        )
    return summary


def _heuristic_plan(user_query: str, module_spec: ModuleAgentSpec) -> PlannedQuery:
    lowered = user_query.lower()
    chosen_resource = next(iter(module_spec.resources.values()))

    for resource in module_spec.resources.values():
        if resource.name.lower() in lowered:
            chosen_resource = resource
            break
        if resource.object_type.replace("_", " ") in lowered:
            chosen_resource = resource
            break

    filters: dict[str, str] = {}
    for allowed_filter in chosen_resource.allowed_filters:
        pattern = rf"\b{re.escape(allowed_filter.lower())}\b\s*(?:is|=|named)?\s*['\"]?([A-Za-z0-9][A-Za-z0-9 _./-]+)"
        match = re.search(pattern, lowered, re.IGNORECASE)
        if not match:
            continue
        candidate = _trim_at_stop_words(match.group(1))
        if candidate and len(candidate.split()) <= 6:
            filters[allowed_filter] = candidate

    needs_input = not filters and "show all" not in lowered and "list all" not in lowered
    missing = []
    prompt = ""
    if needs_input:
        missing = list(chosen_resource.allowed_filters[:3])
        prompt = "Please provide one of these identifiers to keep the live lookup precise: " + ", ".join(missing)

    return PlannedQuery(
        summary=f"Retrieve {module_spec.module} data from {chosen_resource.name}.",
        calls=[
            PlannedCall(
                resource=chosen_resource.name,
                fields=list(chosen_resource.default_fields),
                filters=filters,
                reason="Fallback plan generated without LLM output.",
            )
        ],
        needs_user_input=needs_input,
        missing_inputs=missing,
        user_prompt=prompt,
    )


def _extract_limit(user_query: str, default: int = 10) -> int:
    top_match = re.search(r"\btop\s+(\d+)\b", user_query, re.IGNORECASE)
    if top_match:
        return max(1, min(50, int(top_match.group(1))))
    return default


def _trim_at_stop_words(value: str) -> str:
    return re.split(
        r"\b(invoice|invoices|show|find|get|for|with|where|status|amount|business unit|bu|latest|recent|today|yesterday|this week|this month|this quarter|this year|this fiscal year|last week|last month|last quarter|last year|last fiscal year|last \d+ days|next \d+ days)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ?.,")


def _extract_supplier_partial(user_query: str) -> str:
    patterns = [
        r"\bfor\s+([A-Za-z0-9][A-Za-z0-9 &._-]*?\s+supplier)\b",
        r"\bsupplier\s+name\s+starting\s+with\s+['\"]?([^'\",?.]+?)\s+ending\s+with\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+starting\s+with\s+['\"]?([^'\",?.]+?)\s+ending\s+with\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+name\s+ending\s+with\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+ending\s+with\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+name\s+starting\s+with\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+starting\s+with\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+begins?\s+with\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+contains?\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+like\s+['\"]?([^'\",?.]+)",
        r"\bsupplier\s+named\s+['\"]([^'\"]+)['\"]",
        r"\bsupplier\s+['\"]([^'\"]+)['\"]",
        r"\bsupplier\s+([A-Za-z0-9][A-Za-z0-9 _.-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if not match:
            continue
        if match.lastindex and match.lastindex >= 2:
            first = _trim_at_stop_words(match.group(1))
            second = _trim_at_stop_words(match.group(2))
            combined = f"{first} {second}".strip()
            if combined:
                return combined
        candidate = _trim_at_stop_words(match.group(1))
        if candidate:
            return candidate
    return ""


def _extract_invoice_number(user_query: str) -> str:
    patterns = [
        r"\binvoice\s+(?:number|num|no)\s*(?:is\s*)?['\"]?([A-Za-z0-9_.-]+)['\"]?",
        r"\binvoice\s*#\s*['\"]?([A-Za-z0-9_.-]+)['\"]?",
        r"\binvoice\s+['\"]([A-Za-z0-9_.-]+)['\"]",
        r"\binvoice\s+([A-Za-z0-9_.-]{4,})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1).strip()
        if candidate.lower() in ENTITY_STOPWORDS:
            continue
        return candidate
    return ""


def _extract_business_unit(user_query: str) -> str:
    patterns = [
        r"\bbusiness unit\s+name\s+['\"]?([^'\",?.]+)",
        r"\bbusiness unit\s+['\"]?([^'\",?.]+)",
        r"\bin\s+([A-Za-z0-9][A-Za-z0-9 &._-]+?)\s+bu\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            return _trim_at_stop_words(match.group(1))
    return ""


def _extract_purchase_order_number(user_query: str) -> str:
    match = re.search(r"\b(?:purchase order|po|order)\s+(?:number\s+)?['\"]?([A-Za-z0-9_.-]+)['\"]?", user_query, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _extract_buyer_partial(user_query: str) -> str:
    patterns = [
        r"\bbuyer\s+name\s+starting\s+with\s+['\"]?([^'\",?.]+)",
        r"\bbuyer\s+starting\s+with\s+['\"]?([^'\",?.]+)",
        r"\bbuyer\s+named\s+['\"]([^'\"]+)['\"]",
        r"\bbuyer\s+['\"]([^'\"]+)['\"]",
        r"\bbuyer\s+([A-Za-z0-9][A-Za-z0-9 _.-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            return _trim_at_stop_words(match.group(1))
    return ""


def _extract_ledger_partial(user_query: str) -> str:
    patterns = [
        r"\bfor\s+([A-Za-z0-9][A-Za-z0-9 _.-]+?)\s+ledger\b",
        r"\b([A-Za-z0-9][A-Za-z0-9 _.-]+?)\s+ledger\b",
        r"\bledger\s+name\s+starting\s+with\s+['\"]?([^'\",?.]+)",
        r"\bledger\s+starting\s+with\s+['\"]?([^'\",?.]+)",
        r"\bledger\s+named\s+['\"]([^'\"]+)['\"]",
        r"\bledger\s+['\"]([^'\"]+)['\"]",
        r"\bledger\s+([A-Za-z0-9][A-Za-z0-9 _.-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            return _trim_at_stop_words(match.group(1))
    return ""


def _extract_period(user_query: str) -> str:
    match = re.search(r"\b([A-Za-z]{3}-\d{2})\b", user_query)
    return match.group(1) if match else ""


def _extract_bank_account_partial(user_query: str) -> str:
    patterns = [
        r"\bbank account\s+name\s+starting\s+with\s+['\"]?([^'\",?.]+)",
        r"\bbank account\s+ending\s+with\s+['\"]?([^'\",?.]+)",
        r"\bbank account\s+['\"]([^'\"]+)['\"]",
        r"\bbank account\s+([A-Za-z0-9][A-Za-z0-9 _.-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            return _trim_at_stop_words(match.group(1))
    return ""


def _extract_asset_partial(user_query: str) -> str:
    patterns = [
        r"\basset\s+number\s+['\"]?([A-Za-z0-9_.-]+)",
        r"\basset\s+named\s+['\"]([^'\"]+)['\"]",
        r"\basset\s+['\"]([^'\"]+)['\"]",
        r"\basset\s+([A-Za-z0-9][A-Za-z0-9 _.-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            return _trim_at_stop_words(match.group(1))
    return ""


def _extract_report_partial(user_query: str) -> str:
    patterns = [
        r"\breport\s+named\s+['\"]([^'\"]+)['\"]",
        r"\breport\s+['\"]([^'\"]+)['\"]",
        r"\breport\s+([A-Za-z0-9][A-Za-z0-9 _./-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_query, re.IGNORECASE)
        if match:
            return _trim_at_stop_words(match.group(1))
    return ""


def _extract_status(user_query: str, allowed: tuple[str, ...]) -> str:
    lowered = user_query.lower()
    for candidate in allowed:
        if candidate.lower() in lowered:
            return candidate
    return ""


def _extract_relative_period_phrase(user_query: str) -> str:
    lowered = user_query.lower()
    for candidate in (
        "today",
        "yesterday",
        "this week",
        "this month",
        "this quarter",
        "this year",
        "last week",
        "last month",
        "last quarter",
        "last year",
        "last fiscal year",
        "this fiscal year",
        "next 7 days",
        "next seven days",
    ):
        if candidate in lowered:
            return candidate
    previous_match = re.search(r"\b(previous|past)\s+(\d+)\s+days\b", lowered)
    if previous_match:
        return f"last {previous_match.group(2)} days"
    last_days_match = re.search(r"\blast\s+(\d+)\s+days\b", lowered)
    if last_days_match:
        return f"last {last_days_match.group(1)} days"
    days_match = re.search(r"\bnext\s+(\d+)\s+days\b", lowered)
    if days_match:
        return f"next {days_match.group(1)} days"
    return ""


def _relative_date_window(period_phrase: str, today: date | None = None) -> tuple[date, date] | None:
    today = today or date.today()
    lowered = (period_phrase or "").strip().lower()
    if not lowered:
        return None
    if lowered == "today":
        return today, today
    if lowered == "yesterday":
        previous_day = today - timedelta(days=1)
        return previous_day, previous_day
    if lowered == "this week":
        start = today - timedelta(days=today.weekday())
        return start, today
    if lowered == "last week":
        end = today - timedelta(days=today.weekday() + 1)
        start = end - timedelta(days=6)
        return start, end
    if lowered == "this month":
        return today.replace(day=1), today
    if lowered == "last month":
        first_this_month = today.replace(day=1)
        end = first_this_month - timedelta(days=1)
        return end.replace(day=1), end
    if lowered == "this quarter":
        start_month = ((today.month - 1) // 3) * 3 + 1
        return date(today.year, start_month, 1), today
    if lowered == "last quarter":
        current_quarter_start_month = ((today.month - 1) // 3) * 3 + 1
        current_quarter_start = date(today.year, current_quarter_start_month, 1)
        end = current_quarter_start - timedelta(days=1)
        start_month = ((end.month - 1) // 3) * 3 + 1
        return date(end.year, start_month, 1), end
    if lowered in {"this year", "this fiscal year"}:
        return date(today.year, 1, 1), today
    if lowered in {"last year", "last fiscal year"}:
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    if lowered in {"next 7 days", "next seven days"}:
        return today, today + timedelta(days=7)
    next_days_match = re.fullmatch(r"next (\d+) days", lowered)
    if next_days_match:
        return today, today + timedelta(days=int(next_days_match.group(1)))
    last_days_match = re.fullmatch(r"last (\d+) days", lowered)
    if last_days_match:
        count = int(last_days_match.group(1))
        return today - timedelta(days=max(1, count) - 1), today
    return None


def _month_period_label(value: date) -> str:
    return value.strftime("%b-%y")


def _relative_gl_periods(period_phrase: str, today: date | None = None) -> list[str]:
    window = _relative_date_window(period_phrase, today=today)
    if not window:
        return []
    start, end = window
    current = date(start.year, start.month, 1)
    final = date(end.year, end.month, 1)
    periods: list[str] = []
    while current <= final:
        periods.append(_month_period_label(current))
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    return periods


def _iso_date(value: date) -> str:
    return value.isoformat()


def _apply_relative_time_filter(call: dict[str, Any], period_phrase: str) -> None:
    if not period_phrase:
        return

    resource = str(call.get("resource", ""))
    filters = call.setdefault("filters", {})

    if resource == "invoices" and "InvoiceDate" not in filters:
        window = _relative_date_window(period_phrase)
        if window:
            start_date, end_date = window
            filters["InvoiceDate"] = {
                "op": "between",
                "from": _iso_date(start_date),
                "to": _iso_date(end_date),
            }
    elif resource == "purchaseOrders" and "CreationDate" not in filters:
        window = _relative_date_window(period_phrase)
        if window:
            start_date, end_date = window
            filters["CreationDate"] = {
                "op": "between",
                "from": _iso_date(start_date),
                "to": _iso_date(end_date),
            }
    elif resource == "cashBankAccountTransfers" and "TransferDate" not in filters:
        window = _relative_date_window(period_phrase)
        if window:
            start_date, end_date = window
            filters["TransferDate"] = {
                "op": "between",
                "from": _iso_date(start_date),
                "to": _iso_date(end_date),
            }
    elif resource in {"journalBatches", "journalHeaders"} and "AccountingPeriod" not in filters:
        periods = _relative_gl_periods(period_phrase)
        if periods:
            filters["AccountingPeriod"] = {"op": "in", "values": periods}


def _apply_relative_time_filters(plan: dict[str, Any], user_query: str) -> dict[str, Any]:
    normalized_plan = dict(plan)
    period_phrase = _extract_relative_period_phrase(user_query)
    if not period_phrase:
        return normalized_plan

    for call in normalized_plan.get("calls", []) or []:
        _apply_relative_time_filter(call, period_phrase)

    report_context = normalized_plan.setdefault("report_context", {})
    report_context["relative_period"] = period_phrase
    window = _relative_date_window(period_phrase)
    if window:
        report_context["start_date"] = _iso_date(window[0])
        report_context["end_date"] = _iso_date(window[1])
    return normalized_plan


def _report_profile(profile_name: str) -> dict[str, Any]:
    path = os.getenv(f"ORACLE_BIP_REPORT_{profile_name}", "").strip()
    raw_map = os.getenv(f"ORACLE_BIP_PARAMS_{profile_name}", "").strip()
    param_map: dict[str, str] = {}
    if raw_map:
        try:
            loaded = json.loads(raw_map)
            if isinstance(loaded, dict):
                param_map = {str(key): str(value) for key, value in loaded.items()}
        except json.JSONDecodeError:
            param_map = {}
    return {"path": path, "param_map": param_map}


def _temporary_bip_enabled() -> bool:
    return os.getenv("ORACLE_BIP_TEMP_ENABLED", "false").lower() in {"1", "true", "yes"}


def _supports_temporary_bip_profile(profile_name: str) -> bool:
    return profile_name in {
        "SUPPLIER_SPEND",
        "AP_INVOICE_DETAILS",
        "AP_SUPPLIER_MASTER",
        "AP_AGING",
        "AP_PAYMENT_HISTORY",
        "AP_CREDIT_MEMO_ACTIVITY",
        "AP_TO_GL_TRACE",
        "SLA_TO_AP",
        "SLA_TO_GL",
        "SLA_TRACE",
        "GL_TRIAL_BALANCE",
        "GL_JOURNAL_ACTIVITY",
    }


def _build_temporary_bip_plan(
    profile_name: str,
    summary: str,
    reason: str,
    extracted_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not _temporary_bip_enabled():
        return _make_unsupported_plan(
            summary=summary,
            reason=f"{reason} Temporary BI Publisher mode is not enabled for this agent.",
            recommended_path="Set ORACLE_BIP_TEMP_ENABLED=true and configure the verified Fusion SaaS SOAP temp folder settings before retrying this question.",
            module="BIP",
        )
    if not _supports_temporary_bip_profile(profile_name):
        return _make_unsupported_plan(
            summary=summary,
            reason=f"{reason} No temporary BI Publisher SQL template is implemented yet for profile {profile_name}.",
            recommended_path="Add a verified temporary BI Publisher SQL template or configure a persistent BI Publisher report profile for this question.",
            module="BIP",
        )
    return {
        "summary": summary,
        "needs_user_input": False,
        "missing_inputs": [],
        "user_prompt": "",
        "calls": [
            {
                "module": "BIP",
                "resource": "temporaryExtract",
                "method": "POST",
                "fields": [],
                "filters": {},
                "limit": 1,
                "path_values": {},
                "query_params": {},
                "endpoint_type": "bip_temp",
                "reason": reason,
                "temp_bip_profile": profile_name,
                "temp_params": extracted_params or {},
                "report_output_format": "csv",
                "resolution_hints": {},
            }
        ],
        "report_profile": profile_name,
        "report_mode": "temporary",
    }


def _build_report_plan(
    profile_name: str,
    summary: str,
    reason: str,
    extracted_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    profile = _report_profile(profile_name)
    if not profile["path"]:
        return _build_temporary_bip_plan(
            profile_name=profile_name,
            summary=summary,
            reason=f"{reason} The BI Publisher report profile {profile_name} is not configured in the environment.",
            extracted_params=extracted_params,
        )

    param_values: dict[str, Any] = {}
    extracted_params = extracted_params or {}
    period_phrase = str(extracted_params.get("period", "") or "").strip()
    if period_phrase:
        window = _relative_date_window(period_phrase)
        if window:
            extracted_params.setdefault("start_date", _iso_date(window[0]))
            extracted_params.setdefault("end_date", _iso_date(window[1]))
    for logical_name, value in extracted_params.items():
        if value in ("", None, []):
            continue
        report_param_name = profile["param_map"].get(logical_name)
        if report_param_name:
            param_values[report_param_name] = value

    return {
        "summary": summary,
        "needs_user_input": False,
        "missing_inputs": [],
        "user_prompt": "",
        "calls": [
            {
                "module": "BIP",
                "resource": "reportParameters",
                "method": "GET",
                "fields": [],
                "filters": {},
                "limit": 1,
                "path_values": {"reportPath": profile["path"]},
                "query_params": {},
                "endpoint_type": "bip_parameters",
                "reason": f"Inspect BI Publisher report parameter metadata for profile {profile_name}.",
                "resolution_hints": {},
            },
            {
                "module": "BIP",
                "resource": "reportRun",
                "method": "POST",
                "fields": [],
                "filters": {},
                "limit": 1,
                "path_values": {"reportPath": profile["path"]},
                "query_params": {},
                "endpoint_type": "bip_run",
                "reason": reason,
                "report_output_format": "csv",
                "report_parameters": param_values,
                "resolution_hints": {},
            },
        ],
        "report_profile": profile_name,
    }


def _make_unsupported_plan(summary: str, reason: str, recommended_path: str, module: str) -> dict[str, Any]:
    return {
        "summary": summary,
        "needs_user_input": False,
        "missing_inputs": [],
        "user_prompt": "",
        "calls": [],
        "unsupported": True,
        "unsupported_reason": reason,
        "recommended_path": recommended_path,
        "unsupported_module": module,
    }


def _classify_capability_gap(user_query: str, module_spec: ModuleAgentSpec) -> dict[str, str] | None:
    lowered = user_query.lower()

    reporting_tokens = (
        "top 10 suppliers",
        "spend this quarter",
        "outstanding balance",
        "total volume",
        "credit memo",
        "credit memos",
        "aging breakdown",
        "trial balance",
        "reconcile",
        "income statement",
        "balance sheet",
        "cash flow",
        "variance",
        "year-to-date",
        "ytd",
        "projected balance",
        "average daily balance",
        "foreign exchange",
        "fx gain",
        "cta",
        "over-budget",
        "consolidated",
        "management reporting",
        "statutory",
        "segments",
        "most common",
        "most used",
        "used this month",
        "how many",
        "average time",
        "success rate",
        "processed per user",
    )
    audit_tokens = (
        "audit trail",
        "who created",
        "who approved",
        "who last modified",
        "adjusted after",
        "scanned via idr",
        "ocr",
        "idr",
        "journal approval rule changes",
    )
    security_tokens = (
        "general accountant role",
        "security rule",
        "cross-validation",
        "data access set",
        "ledger set",
        "functional currency",
        "reporting currency setup",
        "gl balances cube",
        "security rules",
        "accounting sequences",
    )
    cross_module_tokens = (
        "transferred to the general ledger",
        "subledger accounting",
        "sla",
        "ap trial balance to the gl",
        "manual journals were posted directly to the ap accrual account",
        "drill down from the gl balance to the ap invoice",
        "uninvoiced receipt",
        "out-of-balance entries in the ap subledger",
    )
    receiving_match_tokens = (
        "price variance",
        "quantity variance",
        "matched to a po",
        "matched to a receipt",
        "distribution set errors",
    )
    payment_tokens = (
        "scheduled for today",
        "due for payment",
        "check/eft",
        "eft number",
        "voided checks",
        "stop payment",
        "earned discounts",
        "in process",
        "issued",
        "payments made to",
        "payment methods",
        "payment process request",
        "cleared in the bank",
    )
    ap_workflow_tokens = (
        "awaiting my approval",
        "validated but not yet accounted",
        "duplicate invoice",
        "duplicate invoices",
        "purchasing hold",
        "missing or expired tax",
        "tax registration",
        "active bank accounts",
        "unused prepayments",
        "early payment discounts",
        "multiple active sites",
    )
    gl_workflow_tokens = (
        "funds check",
        "reversal flag",
        "deleted before posting",
        "recurring journals",
        "intercompany",
        "revaluation",
        "open journals preventing period close",
        "secondary ledger",
        "allocations",
        "invalid account combinations",
    )

    if any(token in lowered for token in audit_tokens):
        return {
            "summary": f"{module_spec.module} audit or productivity question requires audit-history or reporting sources that are not configured in this agent.",
            "reason": "The current verified stack has transactional REST lookups only. It does not yet include Oracle audit-history, approval-history, or IDR/OCR reporting feeds.",
            "recommended_path": "Add a verified audit/reporting path through BI Publisher, OTBI, or Oracle audit APIs for this tenant.",
        }

    if any(token in lowered for token in security_tokens):
        return {
            "summary": f"{module_spec.module} security or configuration question is outside the current verified operational REST catalog.",
            "reason": "The current agent does not have verified setup or security-administration endpoints for roles, CVRs, DAS, ledger sets, or accounting configuration.",
            "recommended_path": "Add verified setup/security sources or BI reports before answering these questions automatically.",
        }

    if any(token in lowered for token in cross_module_tokens):
        return {
            "summary": f"{module_spec.module} cross-module accounting trace requires a verified SLA or subledger-to-GL bridge.",
            "reason": "The current catalog does not expose a verified endpoint that links AP accounting events directly to GL journals or balances.",
            "recommended_path": "Add a verified Subledger Accounting or journal-reference endpoint, or expose the trace through BI Publisher/OTBI.",
        }

    if any(token in lowered for token in receiving_match_tokens):
        return {
            "summary": f"{module_spec.module} matching or variance question needs PO, receipt, and distribution data not present in the current verified catalog.",
            "reason": "The agent does not yet have verified receiving, matching, or invoice-distribution resources to prove price/quantity variance or PO-vs-receipt matching.",
            "recommended_path": "Add verified receiving, PO matching, and invoice distribution resources before automating these questions.",
        }

    if module_spec.module == "AP" and any(token in lowered for token in payment_tokens):
        return {
            "summary": "AP payment-analysis question requires additional payment execution resources or reporting datasets.",
            "reason": "The current AP implementation centers on invoices and holds. It does not yet include the full payment execution and bank-clearing data needed to answer this safely.",
            "recommended_path": "Add verified payment resources or a BIP/OTBI payment dataset for exact payment, clearing, and PPR analysis.",
        }

    if module_spec.module == "AP" and any(token in lowered for token in ap_workflow_tokens):
        return {
            "summary": "AP workflow or supplier-master question needs additional approval, supplier-site, tax, or payment sources.",
            "reason": "The current AP agent covers invoice headers and holds, but not the approval workflow, supplier compliance attributes, supplier-site topology, or prepayment/discount analytics required for this question.",
            "recommended_path": "Add verified approval, supplier-site, tax, and payment/prepayment datasets before answering this automatically.",
        }

    if module_spec.module == "GL" and any(token in lowered for token in gl_workflow_tokens):
        return {
            "summary": "GL workflow or close-management question needs additional journal-line, close, or configuration sources.",
            "reason": "The current GL coverage is limited to ledgers, journal batches, and journal headers. It does not yet include the close-management, revaluation, intercompany, allocation, or account-validation data needed here.",
            "recommended_path": "Add the required GL close, journal-line, or reporting/configuration sources before automating this question.",
        }

    if any(token in lowered for token in reporting_tokens):
        return {
            "summary": f"{module_spec.module} reporting or aggregation question requires a reporting-grade dataset, not only transactional REST lookups.",
            "reason": "The current agent executes operational REST calls and can verify records, but it is not yet configured with the reporting datasets needed for accurate enterprise totals, trends, and ranked analytics.",
            "recommended_path": "Add BI Publisher, OTBI, or SQL-backed reporting datasets for this question class.",
        }

    return None


def _is_ap_to_gl_trace_query(lowered: str) -> bool:
    has_journal_terms = any(token in lowered for token in ("journal", "journals", "batch", "batches"))
    has_ap_terms = any(token in lowered for token in ("invoice", "invoices", "supplier", "payable", "ap "))
    return has_journal_terms and has_ap_terms


def _build_deterministic_plan(user_query: str, module_spec: ModuleAgentSpec) -> dict[str, Any] | None:
    lowered = user_query.lower()
    limit = _extract_limit(user_query)
    supplier_partial = _extract_supplier_partial(user_query)
    invoice_number = _extract_invoice_number(user_query)
    business_unit = _extract_business_unit(user_query)
    ledger_partial = _extract_ledger_partial(user_query)
    period_phrase = _extract_relative_period_phrase(user_query)

    if "journals created from invoice" in lowered or "journal created from invoice" in lowered:
        return _build_report_plan(
            profile_name="AP_TO_GL_TRACE",
            summary="Run the configured AP-to-GL trace report for the requested invoice or supplier context.",
            reason="Use the tenant-configured BI Publisher AP-to-GL trace report to bridge AP invoice context to journal output without guessing an unsupported REST linkage.",
            extracted_params={
                "supplier": supplier_partial,
                "invoice_number": invoice_number,
                "business_unit": business_unit,
            },
        )

    if any(token in lowered for token in ("sla to ap", "sla to gl", "subledger accounting")):
        return _build_report_plan(
            profile_name="SLA_TRACE",
            summary="Run the configured SLA trace report for the requested transaction context.",
            reason="Use the tenant-configured or temporary SLA trace path to bridge subledger accounting to AP or GL without guessing unsupported joins in the planner.",
            extracted_params={
                "invoice_number": invoice_number,
                "supplier": supplier_partial,
                "business_unit": business_unit,
                "period": period_phrase,
            },
        )

    if module_spec.module == "AP":
        if any(token in lowered for token in ("invoice details", "invoice detail", "validated", "accounted", "credit memo", "credit memos")) and "hold" not in lowered:
            if "credit memo" not in lowered and "credit memos" not in lowered:
                return _build_report_plan(
                    profile_name="AP_INVOICE_DETAILS",
                    summary="Run the configured AP invoice details report.",
                    reason="Use the tenant-configured or temporary AP invoice details report for invoice status, validation, accounting, and payment analysis.",
                    extracted_params={
                        "supplier": supplier_partial,
                        "invoice_number": invoice_number,
                        "business_unit": business_unit,
                        "period": period_phrase,
                        "limit": limit,
                    },
                )
        if "credit memo" in lowered or "credit memos" in lowered:
            return _build_report_plan(
                profile_name="AP_CREDIT_MEMO_ACTIVITY",
                summary="Run the configured AP credit memo activity report.",
                reason="Use the tenant-configured BI Publisher AP credit memo report for applied-credit-memo totals and period analysis.",
                extracted_params={"business_unit": business_unit, "period": period_phrase, "supplier": supplier_partial},
            )
        if "top 10 suppliers" in lowered or ("supplier" in lowered and "spend" in lowered):
            return _build_report_plan(
                profile_name="SUPPLIER_SPEND",
                summary="Run the configured supplier-spend report for AP analysis.",
                reason="Use the tenant-configured BI Publisher supplier-spend report for ranked supplier spend analysis.",
                extracted_params={"supplier": supplier_partial, "period": period_phrase, "limit": limit},
            )
        if "aging breakdown" in lowered or "ageing breakdown" in lowered:
            return _build_report_plan(
                profile_name="AP_AGING",
                summary="Run the configured AP aging report.",
                reason="Use the tenant-configured BI Publisher AP aging report for aging-bucket analysis.",
                extracted_params={"supplier": supplier_partial, "business_unit": business_unit, "period": period_phrase},
            )
        if "payments made to" in lowered or ("payment" in lowered and supplier_partial):
            return _build_report_plan(
                profile_name="AP_PAYMENT_HISTORY",
                summary="Run the configured AP payment history report.",
                reason="Use the tenant-configured BI Publisher AP payment history report for supplier payment history and payment method analysis.",
                extracted_params={"supplier": supplier_partial, "period": period_phrase},
            )
        if any(token in lowered for token in ("supplier", "suppliers", "tax registration", "active sites", "bank accounts", "multiple active sites")) and "invoice" not in lowered:
            return _build_report_plan(
                profile_name="AP_SUPPLIER_MASTER",
                summary="Run the configured AP supplier master report.",
                reason="Use the tenant-configured or temporary AP supplier master report for supplier-site, bank-account, and registration analysis.",
                extracted_params={"supplier": supplier_partial, "business_unit": business_unit, "limit": limit},
            )
        if "payment process request" in lowered or re.search(r"\bppr\b", lowered):
            ppr_spec = module_spec.resources["paymentProcessRequests"]
            return {
                "summary": "Retrieve AP payment process request records.",
                "needs_user_input": False,
                "missing_inputs": [],
                "user_prompt": "",
                "calls": [
                    {
                        "module": "AP",
                        "resource": "paymentProcessRequests",
                        "method": "GET",
                        "fields": list(ppr_spec.default_fields),
                        "filters": {},
                        "limit": limit,
                        "path_values": {},
                        "query_params": {},
                        "endpoint_type": ppr_spec.endpoint_type,
                        "reason": "Deterministic AP planner matched a payment process request question and will query the live PPR resource.",
                        "resolution_hints": {},
                    }
                ],
            }
        if "active bank accounts" in lowered or "external payee" in lowered:
            payee_spec = module_spec.resources["paymentsExternalPayees"]
            return {
                "summary": "Retrieve AP external payee records for supplier payment setup analysis.",
                "needs_user_input": False,
                "missing_inputs": [],
                "user_prompt": "",
                "calls": [
                    {
                        "module": "AP",
                        "resource": "paymentsExternalPayees",
                        "method": "GET",
                        "fields": list(payee_spec.default_fields),
                        "filters": {},
                        "limit": limit,
                        "path_values": {},
                        "query_params": {},
                        "endpoint_type": payee_spec.endpoint_type,
                        "reason": "Deterministic AP planner matched an external-payee or active-bank-account question and will query the payee setup resource.",
                        "resolution_hints": {},
                    }
                ],
            }

    if module_spec.module == "GL":
        if any(token in lowered for token in ("journals", "journal batch", "journal batches", "unposted", "pending approval", "failed to post", "reversal", "manual journals", "system-generated", "journal source")):
            return _build_report_plan(
                profile_name="GL_JOURNAL_ACTIVITY",
                summary="Run the configured GL journal activity report.",
                reason="Use the tenant-configured or temporary GL journal activity report for journal status, source, and batch analysis.",
                extracted_params={"ledger": ledger_partial, "period": period_phrase, "limit": limit},
            )
        if "trial balance" in lowered:
            return _build_report_plan(
                profile_name="GL_TRIAL_BALANCE",
                summary="Run the configured GL trial balance report.",
                reason="Use the tenant-configured BI Publisher GL trial balance report for ledger-level reporting instead of guessing aggregate balances from operational REST calls.",
                extracted_params={"ledger": ledger_partial, "period": period_phrase},
            )

    if module_spec.module == "AP" and "hold" in lowered:
        holds_spec = module_spec.resources["invoiceHolds"]
        filters: dict[str, str] = {}
        if invoice_number:
            filters["InvoiceNumber"] = invoice_number
        return {
            "summary": "Retrieve AP invoice holds based on the parsed hold-related intent.",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "calls": [
                {
                    "module": "AP",
                    "resource": "invoiceHolds",
                    "method": "GET",
                    "fields": list(holds_spec.default_fields),
                    "filters": filters,
                    "limit": limit,
                    "path_values": {},
                    "query_params": {},
                    "endpoint_type": holds_spec.endpoint_type,
                    "reason": "Deterministic AP planner matched an invoice-hold question and will use the live hold records instead of the invoice header alone.",
                    "resolution_hints": {},
                }
            ],
        }

    capability_gap = _classify_capability_gap(user_query=user_query, module_spec=module_spec)
    if capability_gap:
        return _make_unsupported_plan(
            summary=capability_gap["summary"],
            reason=capability_gap["reason"],
            recommended_path=capability_gap["recommended_path"],
            module=module_spec.module,
        )

    if module_spec.module == "GL" and _is_ap_to_gl_trace_query(lowered):
        if not supplier_partial and not invoice_number:
            return {
                "summary": "Resolve AP invoice candidates before tracing to GL journals.",
                "needs_user_input": True,
                "missing_inputs": ["supplier or invoice number"],
                "user_prompt": "Provide the supplier name or invoice number so the agent can resolve the AP invoice candidates before tracing journals.",
                "calls": [],
                "cross_module_trace": {"type": "ap_invoice_to_gl_journal"},
            }

        invoices_spec = RESOURCE_SPECS["AP"].resources["invoices"]
        filters: dict[str, str] = {}
        resolution_hints: dict[str, Any] = {}
        if supplier_partial:
            filters["Supplier"] = supplier_partial
            resolution_hints["supplier_lookup"] = {
                "resource": "suppliers",
                "field_name": "Supplier",
                "mode": "token_ci",
                "value": supplier_partial,
                "resolved_filter_field": "Supplier",
                "fallback_sources": [
                    {
                        "resource": "invoices",
                        "field_name": "Supplier",
                        "mode": "token_ci",
                    }
                ],
            }
        if invoice_number:
            filters["InvoiceNumber"] = invoice_number
        if business_unit:
            filters["BusinessUnit"] = business_unit
            resolution_hints["business_unit_lookup"] = {
                "resource": "businessUnits",
                "field_name": "BusinessUnit",
                "mode": "token_ci",
                "value": business_unit,
                "resolved_filter_field": "BusinessUnit",
            }
        return {
            "summary": "Resolve live AP invoice candidates for a journal trace request. The current verified REST catalog does not expose a direct AP-to-GL trace endpoint, so the agent first narrows the invoice set using live Oracle data.",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "cross_module_trace": {"type": "ap_invoice_to_gl_journal"},
            "calls": [
                {
                    "module": "AP",
                    "resource": "invoices",
                    "method": "GET",
                    "fields": list(invoices_spec.default_fields),
                    "filters": filters,
                    "limit": limit,
                    "path_values": {},
                    "query_params": {},
                    "endpoint_type": invoices_spec.endpoint_type,
                    "reason": "Cross-module trace request: resolve AP invoices first, then ask for a narrower journal trace step if the current verified REST catalog still lacks a direct AP-to-GL linkage.",
                    "resolution_hints": resolution_hints,
                }
            ],
        }

    if module_spec.module == "AP":
        if supplier_partial or invoice_number or "invoice" in lowered:
            invoices_spec = module_spec.resources["invoices"]
            filters: dict[str, str] = {}
            resolution_hints: dict[str, Any] = {}
            if supplier_partial:
                filters["Supplier"] = supplier_partial
                resolution_hints["supplier_lookup"] = {
                    "resource": "suppliers",
                    "field_name": "Supplier",
                    "mode": "partial_ci",
                    "value": supplier_partial,
                    "resolved_filter_field": "Supplier",
                    "fallback_sources": [
                        {
                            "resource": "invoices",
                            "field_name": "Supplier",
                            "mode": "token_ci",
                        }
                    ],
                }
            if business_unit:
                filters["BusinessUnit"] = business_unit
                resolution_hints["business_unit_lookup"] = {
                    "resource": "businessUnits",
                    "field_name": "BusinessUnit",
                    "mode": "token_ci",
                    "value": business_unit,
                    "resolved_filter_field": "BusinessUnit",
                }
            if invoice_number:
                filters["InvoiceNumber"] = invoice_number
            return {
                "summary": "Retrieve AP invoices based on the parsed business intent.",
                "needs_user_input": False,
                "missing_inputs": [],
                "user_prompt": "",
                "calls": [
                    {
                        "module": "AP",
                        "resource": "invoices",
                        "method": "GET",
                        "fields": list(invoices_spec.default_fields),
                        "filters": filters,
                        "limit": limit,
                        "path_values": {},
                        "query_params": {},
                        "endpoint_type": invoices_spec.endpoint_type,
                        "reason": "Deterministic AP planner matched invoice intent and will resolve supplier names from live baseline data before querying invoices.",
                        "resolution_hints": resolution_hints,
                    }
                ],
            }

    if module_spec.module == "PO" and any(token in lowered for token in ("purchase order", "po ", "buyer", "procurement")):
        po_spec = module_spec.resources["purchaseOrders"]
        supplier_partial = _extract_supplier_partial(user_query)
        buyer_partial = _extract_buyer_partial(user_query)
        order_number = _extract_purchase_order_number(user_query)
        status = _extract_status(user_query, ("OPEN", "APPROVED", "INCOMPLETE", "CLOSED"))
        filters: dict[str, str] = {}
        resolution_hints: dict[str, Any] = {}
        if supplier_partial:
            filters["Supplier"] = supplier_partial
            resolution_hints["Supplier"] = {
                "resource": "suppliers",
                "field_name": "Supplier",
                "mode": "token_ci",
                "value": supplier_partial,
                "fallback_sources": [
                    {
                        "resource": "purchaseOrders",
                        "field_name": "Supplier",
                        "mode": "token_ci",
                    }
                ],
            }
        if buyer_partial:
            filters["Buyer"] = buyer_partial
            resolution_hints["Buyer"] = {"resource": "purchaseOrders", "field_name": "Buyer", "mode": "token_ci", "value": buyer_partial}
        if order_number:
            filters["OrderNumber"] = order_number
        if status:
            filters["Status"] = status
        return {
            "summary": "Retrieve procurement purchase orders based on deterministic intent routing.",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "calls": [
                {
                    "module": "PO",
                    "resource": "purchaseOrders",
                    "method": "GET",
                    "fields": list(po_spec.default_fields),
                    "filters": filters,
                    "limit": limit,
                    "path_values": {},
                    "query_params": {},
                    "endpoint_type": po_spec.endpoint_type,
                    "reason": "Deterministic PO planner matched procurement intent.",
                    "resolution_hints": resolution_hints,
                }
            ],
        }

    if module_spec.module == "GL" and any(token in lowered for token in ("ledger", "journal", "batch", "gl ")):
        ledger_partial = _extract_ledger_partial(user_query)
        period = _extract_period(user_query)
        status = _extract_status(user_query, ("POSTED", "UNPOSTED", "APPROVED"))
        if "journal" in lowered or "batch" in lowered:
            gl_spec = module_spec.resources["journalBatches"]
            filters: dict[str, str] = {}
            resolution_hints: dict[str, Any] = {}
            if ledger_partial:
                filters["LedgerId"] = ledger_partial
                resolution_hints["LedgerId"] = {"resource": "ledgerLookup", "field_name": "Name", "mode": "token_ci", "value": ledger_partial, "resolved_filter_field": "LedgerId", "resolved_value_field": "LedgerId"}
            if period:
                filters["AccountingPeriod"] = period
            if status:
                filters["Status"] = status
            return {
                "summary": "Retrieve general ledger journal batches based on deterministic intent routing.",
                "needs_user_input": False,
                "missing_inputs": [],
                "user_prompt": "",
                "calls": [
                    {
                        "module": "GL",
                        "resource": "journalBatches",
                        "method": "GET",
                        "fields": list(gl_spec.default_fields),
                        "filters": filters,
                        "limit": limit,
                        "path_values": {},
                        "query_params": {},
                        "endpoint_type": gl_spec.endpoint_type,
                        "reason": "Deterministic GL planner matched journal batch intent.",
                        "resolution_hints": resolution_hints,
                    }
                ],
            }
        ledger_spec = module_spec.resources["ledgers"]
        filters = {}
        resolution_hints = {}
        if ledger_partial:
            filters["Name"] = ledger_partial
            resolution_hints["Name"] = {"resource": "ledgerLookup", "field_name": "Name", "mode": "token_ci", "value": ledger_partial}
        return {
            "summary": "Retrieve ledgers based on deterministic intent routing.",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "calls": [
                {
                    "module": "GL",
                    "resource": "ledgers",
                    "method": "GET",
                    "fields": list(ledger_spec.default_fields),
                    "filters": filters,
                    "limit": limit,
                    "path_values": {},
                    "query_params": {},
                    "endpoint_type": ledger_spec.endpoint_type,
                    "reason": "Deterministic GL planner matched ledger intent.",
                    "resolution_hints": resolution_hints,
                }
            ],
        }

    if module_spec.module == "CM" and any(token in lowered for token in ("bank account", "cash", "transfer")):
        if "transfer" in lowered:
            cm_spec = module_spec.resources["cashBankAccountTransfers"]
            bank_account_partial = _extract_bank_account_partial(user_query)
            filters = {}
            resolution_hints = {}
            if bank_account_partial:
                filters["BankAccountId"] = bank_account_partial
                resolution_hints["BankAccountId"] = {"resource": "bankAccounts", "field_name": "BankAccountName", "mode": "token_ci", "value": bank_account_partial, "resolved_filter_field": "BankAccountId", "resolved_value_field": "BankAccountId"}
            return {
                "summary": "Retrieve cash management transfers based on deterministic intent routing.",
                "needs_user_input": False,
                "missing_inputs": [],
                "user_prompt": "",
                "calls": [
                    {
                        "module": "CM",
                        "resource": "cashBankAccountTransfers",
                        "method": "GET",
                        "fields": list(cm_spec.default_fields),
                        "filters": filters,
                        "limit": limit,
                        "path_values": {},
                        "query_params": {},
                        "endpoint_type": cm_spec.endpoint_type,
                        "reason": "Deterministic CM planner matched transfer intent.",
                        "resolution_hints": resolution_hints,
                    }
                ],
            }
        bank_spec = module_spec.resources["bankAccounts"]
        bank_account_partial = _extract_bank_account_partial(user_query)
        filters = {}
        resolution_hints = {}
        if bank_account_partial:
            filters["BankAccountName"] = bank_account_partial
            resolution_hints["BankAccountName"] = {"resource": "bankAccounts", "field_name": "BankAccountName", "mode": "token_ci", "value": bank_account_partial}
        return {
            "summary": "Retrieve bank accounts based on deterministic intent routing.",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "calls": [
                {
                    "module": "CM",
                    "resource": "bankAccounts",
                    "method": "GET",
                    "fields": list(bank_spec.default_fields),
                    "filters": filters,
                    "limit": limit,
                    "path_values": {},
                    "query_params": {},
                    "endpoint_type": bank_spec.endpoint_type,
                    "reason": "Deterministic CM planner matched bank account intent.",
                    "resolution_hints": resolution_hints,
                }
            ],
        }

    if module_spec.module == "FA" and "asset" in lowered:
        fa_spec = module_spec.resources["assets"]
        asset_partial = _extract_asset_partial(user_query)
        filters = {}
        resolution_hints = {}
        if asset_partial:
            if re.fullmatch(r"[A-Za-z0-9_.-]+", asset_partial):
                filters["AssetNumber"] = asset_partial
            else:
                filters["Description"] = asset_partial
                resolution_hints["Description"] = {"resource": "assets", "field_name": "Description", "mode": "token_ci", "value": asset_partial}
        return {
            "summary": "Retrieve fixed assets based on deterministic intent routing.",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "calls": [
                {
                    "module": "FA",
                    "resource": "assets",
                    "method": "GET",
                    "fields": list(fa_spec.default_fields),
                    "filters": filters,
                    "limit": limit,
                    "path_values": {},
                    "query_params": {},
                    "endpoint_type": fa_spec.endpoint_type,
                    "reason": "Deterministic FA planner matched asset intent.",
                    "resolution_hints": resolution_hints,
                }
            ],
        }

    if module_spec.module == "BIP" and any(token in lowered for token in ("report", "bi publisher", "bip")):
        bip_spec = module_spec.resources["reports"]
        report_partial = _extract_report_partial(user_query)
        return {
            "summary": "Retrieve BI Publisher reports based on deterministic intent routing.",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "calls": [
                {
                    "module": "BIP",
                    "resource": "reports",
                    "method": "GET",
                    "fields": [],
                    "filters": {},
                    "limit": limit,
                    "path_values": {},
                    "query_params": {},
                    "endpoint_type": bip_spec.endpoint_type,
                    "reason": "Deterministic BIP planner matched report intent.",
                    "resolution_hints": (
                        {"name": {"resource": "reports", "field_name": "name", "mode": "token_ci", "value": report_partial}}
                        if report_partial
                        else {}
                    ),
                }
            ],
        }

    return None


def plan_query_for_module(
    user_query: str,
    module_spec: ModuleAgentSpec,
    baseline_summary: dict[str, Any],
    retry_count: int = 0,
    previous_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    deterministic_plan = _build_deterministic_plan(user_query=user_query, module_spec=module_spec)
    if deterministic_plan:
        return _apply_relative_time_filters(deterministic_plan, user_query)

    llm = _create_llm()
    prompt = {
        "instruction": module_spec.system_prompt,
        "user_query": user_query,
        "baseline_summary": baseline_summary,
        "resources": _resource_summary(module_spec),
        "retry_count": retry_count,
        "previous_verification": previous_verification or {},
        "required_output": {
            "summary": "short summary",
            "needs_user_input": False,
            "missing_inputs": [],
            "user_prompt": "",
            "calls": [
                {
                    "resource": "resource name",
                    "method": "GET",
                    "fields": ["field1", "field2"],
                    "filters": {"FieldName": "Value"},
                    "limit": 5,
                    "path_values": {},
                    "query_params": {},
                    "reason": "why this call is needed",
                }
            ],
        },
    }

    try:
        response = llm.invoke(
            [
                {"role": "system", "content": module_spec.system_prompt},
                {"role": "user", "content": json.dumps(prompt)},
            ]
        )
        parsed = PlannedQuery.model_validate_json(response.content)
        cleaned_calls: list[dict[str, Any]] = []
        for call in parsed.calls:
            resource_spec = module_spec.resources.get(call.resource)
            if not resource_spec:
                continue
            cleaned_calls.append(
                {
                    "module": module_spec.module,
                    "resource": call.resource,
                    "method": call.method.upper(),
                    "fields": call.fields or list(resource_spec.default_fields),
                    "filters": call.filters,
                    "limit": call.limit,
                    "path_values": call.path_values,
                    "query_params": call.query_params,
                    "endpoint_type": resource_spec.endpoint_type,
                    "reason": call.reason,
                }
            )
        result = parsed.model_dump()
        result["calls"] = cleaned_calls
        return _apply_relative_time_filters(result, user_query)
    except Exception:
        return _apply_relative_time_filters(
            _heuristic_plan(user_query=user_query, module_spec=module_spec).model_dump(),
            user_query,
        )
