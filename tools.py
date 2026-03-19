from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from typing import Any
from urllib.parse import quote

import requests
from langchain.tools import tool
from dotenv import load_dotenv
from requests.auth import HTTPBasicAuth

from learning_layer import LearningLayer
from module_agents import MODULES, ResourceSpec, get_module_spec
from temporary_bip import run_temporary_bip_extract


ERP_API_VERSION = "11.13.18.05"
BIP_API_VERSION = "v1"

load_dotenv()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class OracleConnectionSettings:
    base_url: str
    username: str
    password: str
    verify_ssl: bool = True
    request_timeout: int = 60
    ui_base_url: str | None = None

    @classmethod
    def from_env(cls) -> "OracleConnectionSettings":
        base_url = os.getenv("ORACLE_ERP_BASE_URL", "").rstrip("/")
        username = os.getenv("ORACLE_USERNAME", "")
        password = os.getenv("ORACLE_PASSWORD", "")
        if not base_url or not username or not password:
            raise ValueError("Set ORACLE_ERP_BASE_URL, ORACLE_USERNAME, and ORACLE_PASSWORD.")
        lowered_url = base_url.lower()
        if ".login." in lowered_url or lowered_url.endswith("/login"):
            raise ValueError(
                "ORACLE_ERP_BASE_URL appears to be a login host. Use the Fusion application host, "
                "for example https://<pod>.fa.<region>.oraclecloud.com"
            )
        verify_ssl = os.getenv("ORACLE_VERIFY_SSL", "true").lower() not in {"0", "false", "no"}
        request_timeout = int(os.getenv("ORACLE_REQUEST_TIMEOUT", "60"))
        ui_base_url = os.getenv("ORACLE_UI_BASE_URL", "").rstrip("/") or None
        return cls(
            base_url=base_url,
            username=username,
            password=password,
            verify_ssl=verify_ssl,
            request_timeout=request_timeout,
            ui_base_url=ui_base_url,
        )


class OracleRESTClient:
    def __init__(self, settings: OracleConnectionSettings) -> None:
        self.settings = settings
        self.session = requests.Session()
        self.session.auth = HTTPBasicAuth(settings.username, settings.password)
        self.session.headers.update({"Accept": "application/json"})

    def _resource_spec(self, module: str, resource: str) -> ResourceSpec:
        spec = get_module_spec(module)
        return spec.resources[resource]

    def _build_url(self, module: str, resource: str, path_values: dict[str, str] | None = None) -> str:
        resource_spec = self._resource_spec(module, resource)
        endpoint_type = resource_spec.endpoint_type
        normalized_path_values = self._normalize_path_values(path_values or {}, endpoint_type)
        formatted_path = resource_spec.path_template.format(**normalized_path_values)
        if endpoint_type.startswith("bip"):
            return f"{self.settings.base_url}/xmlpserver/services/rest/{BIP_API_VERSION}/{formatted_path}"
        return f"{self.settings.base_url}/fscmRestApi/resources/{ERP_API_VERSION}/{formatted_path}"

    def _normalize_path_values(self, path_values: dict[str, str], endpoint_type: str) -> dict[str, str]:
        normalized = dict(path_values)
        if endpoint_type.startswith("bip") and "reportPath" in normalized:
            normalized["reportPath"] = self._encode_bip_report_path(normalized["reportPath"])
        return normalized

    @staticmethod
    def _encode_bip_report_path(report_path: str) -> str:
        normalized = str(report_path).strip()
        if not normalized.startswith("/"):
            normalized = f"/{normalized}"
        encoded = quote(normalized, safe="")
        if os.getenv("ORACLE_BIP_DOUBLE_ENCODE_SLASH", "true").lower() not in {"0", "false", "no"}:
            encoded = encoded.replace("%2F", "%252F")
        return encoded

    def _build_params(self, call: dict[str, Any]) -> dict[str, Any]:
        params = dict(call.get("query_params", {}))
        endpoint_type = call.get("endpoint_type", "erp")
        if call.get("fields"):
            params["fields"] = ",".join(call["fields"])
        if call.get("filters"):
            filter_parts = []
            for key, value in call["filters"].items():
                if str(key).startswith("_"):
                    continue
                filter_parts.extend(self._build_filter_expression(key, value))
            params["q"] = " and ".join(filter_parts)
        if call.get("limit") and endpoint_type not in {"bip_run", "bip_parameters"}:
            params["limit"] = int(call["limit"])
        if endpoint_type == "erp":
            params.setdefault("onlyData", "true")
        return params

    def execute_call(self, call: dict[str, Any]) -> dict[str, Any]:
        resource_spec = self._resource_spec(call["module"], call["resource"])
        endpoint_type = call.get("endpoint_type") or resource_spec.endpoint_type
        if endpoint_type == "bip_temp":
            payload = run_temporary_bip_extract(
                profile_name=str(call.get("temp_bip_profile", "")),
                params=call.get("temp_params", {}) or {},
                base_url=self.settings.base_url,
                username=self.settings.username,
                password=self.settings.password,
                verify_ssl=self.settings.verify_ssl,
                output_format=str(call.get("report_output_format", "csv")),
            )
            items = payload.get("items", []) if isinstance(payload, dict) else []
            return {
                "module": call["module"],
                "resource": call["resource"],
                "method": call.get("method", "POST"),
                "status": "ok",
                "status_code": 200,
                "url": f"{self.settings.base_url}/xmlpserver/services/v2/ReportService",
                "fields": call.get("fields", []),
                "filters": call.get("filters", {}),
                "payload": payload,
                "item_count": len(items),
                "first_item": items[0] if items else {},
            }
        url = self._build_url(
            module=call["module"],
            resource=call["resource"],
            path_values=call.get("path_values"),
        )
        params = self._build_params(call)
        request_kwargs: dict[str, Any] = {
            "method": call.get("method", "GET"),
            "url": url,
            "params": params,
            "timeout": self.settings.request_timeout,
            "verify": self.settings.verify_ssl,
        }
        if endpoint_type == "bip_run":
            request_kwargs.update(self._build_bip_run_request(call))
        else:
            request_kwargs["json"] = call.get("body")

        response = self.session.request(
            **request_kwargs,
        )
        status = "ok" if response.ok else "error"
        if endpoint_type == "bip_run":
            payload = self._parse_bip_run_response(response)
        else:
            try:
                payload = response.json()
            except ValueError:
                payload = {"raw": response.text}

        items: list[dict[str, Any]]
        if isinstance(payload, dict) and isinstance(payload.get("items"), list):
            items = [item for item in payload["items"] if isinstance(item, dict)]
        elif isinstance(payload, list):
            items = [item for item in payload if isinstance(item, dict)]
        else:
            items = [payload] if isinstance(payload, dict) else []

        return {
            "module": call["module"],
            "resource": call["resource"],
            "method": call.get("method", "GET"),
            "status": status,
            "status_code": response.status_code,
            "url": response.url,
            "fields": call.get("fields", []),
            "filters": call.get("filters", {}),
            "payload": payload,
            "item_count": len(items),
            "first_item": items[0] if items else {},
        }

    def _build_bip_run_request(self, call: dict[str, Any]) -> dict[str, Any]:
        report_request = dict(call.get("body") or {})
        report_request.setdefault("attributeFormat", call.get("report_output_format", "csv"))
        report_parameters = call.get("report_parameters") or {}
        if report_parameters:
            report_request["parameterNameValues"] = {
                "listOfParamNameValues": [
                    {
                        "name": str(name),
                        "values": [str(item) for item in value] if isinstance(value, list) else [str(value)],
                    }
                    for name, value in report_parameters.items()
                ]
            }
        return {
            "files": {
                "ReportRequest": (None, json.dumps(report_request), "application/json"),
            }
        }

    def _parse_bip_run_response(self, response: requests.Response) -> dict[str, Any] | list[Any]:
        content_type = response.headers.get("Content-Type", "")
        if "multipart/" not in content_type.lower():
            try:
                return response.json()
            except ValueError:
                return {"raw": response.text}

        mime_blob = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
            + response.content
        )
        message = BytesParser(policy=policy.default).parsebytes(mime_blob)

        payload: dict[str, Any] = {"items": []}
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            part_name = part.get_param("name", header="Content-Disposition") or part.get("Content-ID", "")
            part_type = part.get_content_type()
            raw = part.get_payload(decode=True) or b""
            text = ""
            if part_type.startswith("text/") or part_type in {"application/json", "application/xml"}:
                text = raw.decode(part.get_content_charset() or "utf-8", "replace")

            if str(part_name).lower() == "reportresponse" or part_type == "application/json":
                if text:
                    try:
                        payload["report_response"] = json.loads(text)
                    except json.JSONDecodeError:
                        payload["report_response"] = {"raw": text}
                continue

            if "csv" in part_type.lower() or (text and "," in text.splitlines()[0] if text.splitlines() else False):
                try:
                    rows = list(csv.DictReader(text.splitlines()))
                except csv.Error:
                    rows = []
                payload["items"] = rows
                payload["report_output"] = {"format": "csv", "row_count": len(rows)}
                if not rows and text:
                    payload["report_output"]["raw"] = text
                continue

            if text:
                payload["report_output"] = {"format": part_type, "raw": text}
            else:
                payload["report_output"] = {"format": part_type or "binary", "bytes": len(raw)}
        return payload

    @staticmethod
    def _normalize_filter_value(value: Any) -> str:
        text = str(value).strip()
        # Oracle REST q filters on these resources behave as exact matches on this pod.
        # Strip trailing wildcard characters that the planner might produce so we do not
        # silently query for a literal '%' suffix and return false negatives.
        while text.endswith("%") or text.endswith("*"):
            text = text[:-1].rstrip()
        return text

    def _build_filter_expression(self, key: str, value: Any) -> list[str]:
        if isinstance(value, dict):
            op = str(value.get("op", "eq")).strip().lower()
            if op == "between":
                expressions: list[str] = []
                lower = self._normalize_filter_value(value.get("from", ""))
                upper = self._normalize_filter_value(value.get("to", ""))
                if lower:
                    safe_lower = lower.replace("'", "''")
                    expressions.append(f"{key}>='{safe_lower}'")
                if upper:
                    safe_upper = upper.replace("'", "''")
                    expressions.append(f"{key}<='{safe_upper}'")
                return expressions
            if op == "in":
                values = value.get("values") or []
                normalized_values = []
                for item in values:
                    normalized = self._normalize_filter_value(item)
                    if normalized:
                        normalized_values.append(normalized.replace("'", "''"))
                if not normalized_values:
                    return []
                if len(normalized_values) == 1:
                    return [f"{key}='{normalized_values[0]}'"]
                return ["(" + " or ".join(f"{key}='{item}'" for item in normalized_values) + ")"]

            operator_map = {"eq": "=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
            normalized = self._normalize_filter_value(value.get("value", ""))
            if not normalized:
                return []
            safe_value = normalized.replace("'", "''")
            return [f"{key}{operator_map.get(op, '=')}'{safe_value}'"]

        normalized_value = self._normalize_filter_value(value)
        if not normalized_value:
            return []
        safe_value = normalized_value.replace("'", "''")
        return [f"{key}='{safe_value}'"]


def _get_client() -> OracleRESTClient:
    return OracleRESTClient(OracleConnectionSettings.from_env())


def _canonicalize(data: Any) -> Any:
    if isinstance(data, dict):
        return {key: _canonicalize(value) for key, value in sorted(data.items())}
    if isinstance(data, list):
        return [_canonicalize(value) for value in data[:10]]
    return data


def _compare_payloads(expected: Any, actual: Any) -> float:
    if expected == actual:
        return 100.0
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = set(expected) | set(actual)
        if not keys:
            return 100.0
        scores = [_compare_payloads(expected.get(key), actual.get(key)) for key in keys]
        return sum(scores) / len(scores)
    if isinstance(expected, list) and isinstance(actual, list):
        if not expected and not actual:
            return 100.0
        if not expected or not actual:
            return 0.0
        pair_scores = [_compare_payloads(left, right) for left, right in zip(expected[:10], actual[:10])]
        length_penalty = min(len(expected), len(actual)) / max(len(expected), len(actual))
        return (sum(pair_scores) / max(len(pair_scores), 1)) * length_penalty
    return 0.0


def _safe_call_value(call: dict[str, Any], key: str, default: Any = "") -> Any:
    value = call.get(key, default)
    return default if value in (None, "") else value


def multi_call_erp_rest(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Execute multiple Oracle ERP Cloud REST calls in parallel."""

    client = _get_client()
    results: list[dict[str, Any]] = []
    sources: list[str] = []

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(calls)))) as executor:
        future_map = {executor.submit(client.execute_call, call): call for call in calls}
        for future in as_completed(future_map):
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - live network path
                call = future_map[future]
                module = _safe_call_value(call, "module", "UNKNOWN")
                resource = _safe_call_value(call, "resource", "unknown_resource")
                path_values = call.get("path_values") if isinstance(call.get("path_values"), dict) else {}
                try:
                    url = client._build_url(module, resource, path_values)
                except Exception:
                    url = ""
                result = {
                    "module": module,
                    "resource": resource,
                    "method": call.get("method", "GET"),
                    "status": "error",
                    "status_code": 0,
                    "url": url,
                    "fields": call.get("fields", []),
                    "filters": call.get("filters", {}),
                    "payload": {"error": str(exc)},
                    "item_count": 0,
                    "first_item": {},
                }
            results.append(result)
            sources.append(result["url"])

    ordered_results = sorted(results, key=lambda item: (item["module"], item["resource"], item["url"]))
    status = "ok" if all(item["status"] == "ok" for item in ordered_results) else "error"
    return {
        "status": status,
        "calls": ordered_results,
        "sources": sources,
        "executed_at": _utc_now(),
    }


def baseline_data_generator(module: str = "all") -> dict[str, Any]:
    """Refresh live baseline data and store it in ChromaDB with timestamps."""

    client = _get_client()
    learning_layer = LearningLayer()
    target_modules = MODULES if module == "all" else (module,)
    summary_resources: list[dict[str, Any]] = []
    refreshed_at = _utc_now()

    for target_module in target_modules:
        spec = get_module_spec(target_module)
        for resource_name in spec.baseline_resources:
            resource_spec = spec.resources.get(resource_name)
            if not resource_spec:
                continue
            call = {
                "module": target_module,
                "resource": resource_name,
                "method": "GET",
                "fields": list(resource_spec.default_fields),
                "filters": {},
                "limit": _baseline_limit(target_module, resource_name),
                "path_values": {},
                "query_params": {},
                "endpoint_type": resource_spec.endpoint_type,
            }
            result = client.execute_call(call)
            learning_layer.store_baseline(
                module=target_module,
                resource=resource_name,
                source_url=result["url"],
                payload=result["payload"],
                status=result["status"],
            )
            summary_resources.append(
                {
                    "module": target_module,
                    "resource": resource_name,
                    "status": result["status"],
                    "source_url": result["url"],
                    "fetched_at": refreshed_at,
                }
            )

    latest_resources = summary_resources if module == "all" else [entry for entry in summary_resources if entry["module"] == module]
    return {
        "module": module,
        "last_refreshed": refreshed_at,
        "resources": latest_resources,
    }


def resolve_supplier_baseline_lookup(partial_name: str, refresh_if_missing: bool = True) -> dict[str, Any]:
    """Resolve a partial supplier name to exact live invoice supplier values from baseline cache."""
    result = resolve_reference_baseline_lookup(
        module="AP",
        resource="invoices",
        field_name="Supplier",
        partial_value=partial_name,
        match_mode="token_ci",
        refresh_if_missing=refresh_if_missing,
    )
    return {
        "status": result["status"],
        "exact_supplier": result.get("resolved_value", ""),
        "candidates": result.get("candidates", []),
        "baseline_used": result.get("baseline_used"),
    }


def resolve_reference_baseline_lookup(
    module: str,
    resource: str,
    field_name: str,
    partial_value: str,
    match_mode: str = "token_ci",
    refresh_if_missing: bool = True,
    fallback_sources: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Resolve a partial business value into exact live Oracle baseline candidates."""

    partial_value = str(partial_value).strip()
    learning_layer = LearningLayer()
    summary = learning_layer.get_latest_baseline_summary(module)
    if not summary and refresh_if_missing:
        summary = baseline_data_generator(module=module)

    sources_to_try = [{"resource": resource, "field_name": field_name, "mode": match_mode}]
    if fallback_sources:
        sources_to_try.extend(fallback_sources)

    best_candidates: list[dict[str, Any]] = []
    matched_source = {"resource": resource, "field_name": field_name, "mode": match_mode}

    for source in sources_to_try:
        candidates = learning_layer.resolve_baseline_candidates(
            module=module,
            resource=source["resource"],
            field_name=source["field_name"],
            partial_value=partial_value,
            match_mode=source.get("mode", "token_ci"),
            limit=10,
        )
        if candidates:
            best_candidates = candidates
            matched_source = source
            break

    if not best_candidates and refresh_if_missing:
        summary = baseline_data_generator(module=module)
        for source in sources_to_try:
            candidates = learning_layer.resolve_baseline_candidates(
                module=module,
                resource=source["resource"],
                field_name=source["field_name"],
                partial_value=partial_value,
                match_mode=source.get("mode", "token_ci"),
                limit=10,
            )
            if candidates:
                best_candidates = candidates
                matched_source = source
                break

    if len(best_candidates) == 1:
        return {
            "status": "resolved",
            "resolved_value": best_candidates[0]["value"],
            "resolved_record": best_candidates[0].get("item", {}),
            "candidates": [candidate["value"] for candidate in best_candidates],
            "scored_candidates": best_candidates,
            "matched_source": matched_source,
            "baseline_used": summary.get("last_refreshed"),
        }
    if len(best_candidates) > 1:
        return {
            "status": "multiple",
            "resolved_value": "",
            "resolved_record": {},
            "candidates": [candidate["value"] for candidate in best_candidates],
            "scored_candidates": best_candidates,
            "matched_source": matched_source,
            "baseline_used": summary.get("last_refreshed"),
        }
    return {
        "status": "not_found",
        "resolved_value": "",
        "resolved_record": {},
        "candidates": [],
        "scored_candidates": [],
        "matched_source": matched_source,
        "baseline_used": summary.get("last_refreshed"),
    }


def _baseline_limit(module: str, resource: str) -> int:
    if module == "AP" and resource == "invoices":
        return 200
    if module == "AP" and resource in {"suppliers", "businessUnits"}:
        return 200
    if module == "AP" and resource in {"paymentProcessRequests", "paymentsExternalPayees"}:
        return 100
    if module == "PO" and resource == "purchaseOrders":
        return 100
    if module == "PO" and resource == "suppliers":
        return 200
    if module == "GL" and resource == "ledgerLookup":
        return 100
    return 25


DEEP_LINK_RESOURCE_MAP = {
    "invoice": "invoices",
    "invoice_hold": "invoiceHolds",
    "purchase_order": "purchaseOrders",
    "ledger": "ledgers",
    "journal_batch": "journalBatches",
    "journal_header": "journalHeaders",
    "bank_account": "cashBankAccounts",
    "cash_transfer": "cashBankAccountTransfers",
    "asset": "assets",
    "bip_report": "reports",
}


def generate_deep_link(object_type: str, key: str, action: str = "edit", resource: str | None = None) -> dict[str, Any]:
    """Generate a conservative deep link using explicit templates or verified REST URLs."""

    settings = OracleConnectionSettings.from_env()
    env_key = f"ORACLE_DEEP_LINK_TEMPLATE_{object_type.upper()}"
    template = os.getenv(env_key)
    if template:
        deep_link = template.format(
            base_url=settings.ui_base_url or settings.base_url,
            key=quote(key),
            action=quote(action),
        )
        return {"deep_link": deep_link, "source": "env_template"}

    resolved_resource = resource or DEEP_LINK_RESOURCE_MAP.get(object_type, "")
    if object_type == "bip_report" or resolved_resource == "reports":
        return {
            "deep_link": f"{settings.base_url}/xmlpserver/services/rest/{BIP_API_VERSION}/reports/{quote(key, safe='/')}",
            "source": "verified_rest_url",
        }

    if not resolved_resource:
        return {"deep_link": "", "source": "unavailable"}

    return {
        "deep_link": f"{settings.base_url}/fscmRestApi/resources/{ERP_API_VERSION}/{resolved_resource}/{quote(key)}",
        "source": "verified_rest_url",
    }


def verify_against_live(query_plan: dict[str, Any], expected_data: dict[str, Any]) -> dict[str, Any]:
    """Re-query the live pod and compare payloads to produce a confidence score."""

    replay_result = multi_call_erp_rest(query_plan.get("calls", []))
    if expected_data.get("status") != "ok" or replay_result.get("status") != "ok":
        sources = list(expected_data.get("sources", []))
        for source in replay_result.get("sources", []):
            if source not in sources:
                sources.append(source)
        return {
            "status": "needs_review",
            "confidence": 0.0,
            "sources": sources,
            "executed_at": _utc_now(),
            "message": "Live verification failed because one or more REST calls returned an error status.",
        }

    expected_calls_list = expected_data.get("calls", [])
    replay_calls_list = replay_result.get("calls", [])
    if expected_calls_list and all(call.get("item_count", 0) == 0 for call in expected_calls_list) and all(
        call.get("item_count", 0) == 0 for call in replay_calls_list
    ):
        sources = list(expected_data.get("sources", []))
        for source in replay_result.get("sources", []):
            if source not in sources:
                sources.append(source)
        return {
            "status": "needs_review",
            "confidence": 0.0,
            "sources": sources,
            "executed_at": _utc_now(),
            "message": "Live verification confirmed zero matching records for the generated filters.",
        }

    expected_calls = {(call["resource"], call["url"]): call for call in expected_calls_list}
    scores: list[float] = []
    sources = list(replay_result.get("sources", []))

    for call in replay_result.get("calls", []):
        comparable = expected_calls.get((call["resource"], call["url"]))
        if not comparable:
            scores.append(0.0)
            continue
        expected_payload = _canonicalize(comparable["payload"])
        actual_payload = _canonicalize(call["payload"])
        scores.append(_compare_payloads(expected_payload, actual_payload))

    confidence = round(sum(scores) / len(scores), 2) if scores else 0.0
    return {
        "status": "ok" if confidence >= 90 else "needs_review",
        "confidence": confidence,
        "sources": sources,
        "executed_at": _utc_now(),
    }


def _score_feedback(feedback: str) -> int:
    if not feedback.strip():
        return 0
    lowered = feedback.lower()
    positive_tokens = ("accurate", "correct", "good", "great", "perfect", "works", "verified")
    negative_tokens = ("wrong", "incorrect", "bad", "hallucinated", "missing", "failed")
    score = 50
    score += sum(token in lowered for token in positive_tokens) * 12
    score -= sum(token in lowered for token in negative_tokens) * 20
    return max(0, min(100, score))


def reflect_and_store(
    user_query: str,
    module: str,
    plan: dict[str, Any],
    execution_result: dict[str, Any],
    final_response: dict[str, Any],
    verification_result: dict[str, Any],
    baseline_summary: dict[str, Any],
    feedback: str,
    replay_used: bool,
) -> dict[str, Any]:
    """Score the run and store high-confidence trajectories only."""

    feedback_score = _score_feedback(feedback)
    verification_confidence = int(round(verification_result.get("confidence", 0)))
    hallucination_score = max(0, 100 - verification_confidence)
    reward = min(100, int(round((verification_confidence * 0.75) + (feedback_score * 0.25))))
    should_store = bool(feedback.strip()) and verification_confidence >= 90 and reward >= 90

    result = {
        "reward": reward,
        "hallucination_score": hallucination_score,
        "stored": False,
    }
    if not should_store:
        return result

    learning_layer = LearningLayer()
    stored = learning_layer.store_trajectory(
        query=user_query,
        module=module,
        plan=plan,
        execution_result=execution_result,
        final_response=final_response,
        feedback=feedback,
        reward=reward,
        hallucination_score=hallucination_score,
        verification_confidence=verification_confidence,
        baseline_used=baseline_summary.get("last_refreshed"),
        replay_used=replay_used,
    )
    result.update({"stored": True, **stored})
    return result


@tool
def generate_purchase_order_filters(user_query: str) -> str:
    """Compatibility tool: return a JSON string with parsed PO filter intents."""

    hints = ["OrderNumber", "CurrencyCode", "Supplier", "Buyer", "Status", "ProcurementBU"]
    found = [hint for hint in hints if hint.lower() in user_query.lower()]
    payload = [{"name": hint, "value": user_query} for hint in found] or [{"name": "None", "value": "None"}]
    return json.dumps(payload)


@tool
def apply_purchase_order_filters(filters: list[dict[str, str]]) -> dict[str, Any]:
    """Compatibility tool: execute a verified purchase order lookup."""

    filtered = {item["name"]: item["value"] for item in filters if item["name"] != "None"}
    return multi_call_erp_rest(
        [
            {
                "module": "PO",
                "resource": "purchaseOrders",
                "method": "GET",
                "fields": list(get_module_spec("PO").resources["purchaseOrders"].default_fields),
                "filters": filtered,
                "limit": 5,
                "path_values": {},
                "query_params": {},
                "endpoint_type": "erp",
            }
        ]
    )


@tool
def generate_invoice_filters(user_query: str) -> str:
    """Compatibility tool: return a JSON string with parsed invoice filter intents."""

    hints = ["InvoiceId", "BusinessUnit", "Supplier", "SupplierSite", "InvoiceNumber", "InvoiceDate", "InvoiceCurrency", "PayGroup"]
    found = [hint for hint in hints if hint.lower() in user_query.lower()]
    payload = [{"name": hint, "value": user_query} for hint in found] or [{"name": "None", "value": "None"}]
    return json.dumps(payload)


@tool
def apply_invoice_filters(filters: list[dict[str, str]]) -> dict[str, Any]:
    """Compatibility tool: execute a verified invoice lookup."""

    filtered = {item["name"]: item["value"] for item in filters if item["name"] != "None"}
    return multi_call_erp_rest(
        [
            {
                "module": "AP",
                "resource": "invoices",
                "method": "GET",
                "fields": list(get_module_spec("AP").resources["invoices"].default_fields),
                "filters": filtered,
                "limit": 5,
                "path_values": {},
                "query_params": {},
                "endpoint_type": "erp",
            }
        ]
    )
