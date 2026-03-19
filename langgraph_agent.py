from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from learning_layer import LearningLayer
from module_agents import get_module_spec, guess_module_from_query, plan_query_for_module
from tools import (
    baseline_data_generator,
    generate_deep_link,
    multi_call_erp_rest,
    reflect_and_store,
    resolve_reference_baseline_lookup,
    verify_against_live,
)


class NavigatorState(TypedDict, total=False):
    user_query: str
    user_feedback: str
    module: str
    steps: list[dict[str, Any]]
    baseline: dict[str, Any]
    trajectory_match: dict[str, Any] | None
    replay_used: bool
    replay_message: str
    plan: dict[str, Any]
    entity_resolutions: list[dict[str, Any]]
    execution_result: dict[str, Any]
    verification_result: dict[str, Any]
    retry_count: int
    retry_requested: bool
    final_response: dict[str, Any]
    reflection_result: dict[str, Any]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_step(state: NavigatorState, step: dict[str, Any]) -> list[dict[str, Any]]:
    steps = list(state.get("steps", []))
    steps.append(step)
    return steps


def _find_resource_owner(resource: str) -> tuple[str, Any] | None:
    for module in ("AP", "PO", "GL", "CM", "FA", "BIP"):
        spec = get_module_spec(module)
        resource_spec = spec.resources.get(resource)
        if resource_spec:
            return module, resource_spec
    return None


def _normalize_plan_calls(plan: dict[str, Any], default_module: str) -> dict[str, Any]:
    normalized_plan = dict(plan)
    normalized_calls: list[dict[str, Any]] = []

    for raw_call in plan.get("calls", []) or []:
        call = dict(raw_call)
        resource = call.get("resource", "")
        owner = _find_resource_owner(resource) if resource else None
        module = call.get("module") or (owner[0] if owner else default_module)
        call["module"] = module

        spec = get_module_spec(module)
        resource_spec = spec.resources.get(resource) if resource else None
        if resource_spec is None and owner:
            module = owner[0]
            call["module"] = module
            resource_spec = owner[1]

        if resource_spec:
            call.setdefault("method", "GET")
            call.setdefault("fields", list(resource_spec.default_fields))
            call.setdefault("filters", {})
            call.setdefault("limit", 10)
            call.setdefault("path_values", {})
            call.setdefault("query_params", {})
            call.setdefault("endpoint_type", resource_spec.endpoint_type)
            call.setdefault("reason", "")
            call.setdefault("resolution_hints", {})
        normalized_calls.append(call)

    normalized_plan["calls"] = normalized_calls
    return normalized_plan


class OracleFusionNavigator:
    """Deterministic LangGraph supervisor for Oracle ERP Cloud navigation."""

    def __init__(self, baseline_ttl_hours: int = 24) -> None:
        self.learning_layer = LearningLayer()
        self.baseline_ttl = timedelta(hours=baseline_ttl_hours)
        self.graph = self._build_graph().compile()

    def _build_graph(self):
        graph = StateGraph(NavigatorState)
        graph.add_node("route_query", self.route_query)
        graph.add_node("ensure_baseline", self.ensure_baseline)
        graph.add_node("trajectory_replayer", self.trajectory_replayer)
        graph.add_node("replay_trajectory", self.replay_trajectory)
        graph.add_node("specialist_planner", self.specialist_planner)
        graph.add_node("resolve_reference_data", self.resolve_reference_data)
        graph.add_node("execute_tools", self.execute_tools)
        graph.add_node("verifier", self.verifier)
        graph.add_node("finalizer", self.finalizer)
        graph.add_node("reflector", self.reflector)

        graph.add_edge(START, "route_query")
        graph.add_edge("route_query", "ensure_baseline")
        graph.add_edge("ensure_baseline", "trajectory_replayer")
        graph.add_conditional_edges(
            "trajectory_replayer",
            self._choose_replay_path,
            {
                "replay_trajectory": "replay_trajectory",
                "specialist_planner": "specialist_planner",
            },
        )
        graph.add_edge("replay_trajectory", "resolve_reference_data")
        graph.add_edge("specialist_planner", "resolve_reference_data")
        graph.add_edge("resolve_reference_data", "execute_tools")
        graph.add_edge("execute_tools", "verifier")
        graph.add_conditional_edges(
            "verifier",
            self._choose_post_verify_path,
            {
                "retry": "specialist_planner",
                "finalizer": "finalizer",
            },
        )
        graph.add_edge("finalizer", "reflector")
        graph.add_edge("reflector", END)
        return graph

    def invoke(self, user_query: str, user_feedback: str | None = None) -> dict[str, Any]:
        state: NavigatorState = {
            "user_query": user_query,
            "user_feedback": user_feedback or "",
            "steps": [],
            "retry_count": 0,
            "retry_requested": False,
            "replay_used": False,
            "entity_resolutions": [],
        }
        result = self.graph.invoke(state)
        return result["final_response"]

    def refresh_baseline(self, module: str = "all") -> dict[str, Any]:
        return baseline_data_generator(module=module)

    def route_query(self, state: NavigatorState) -> NavigatorState:
        module = guess_module_from_query(state["user_query"])
        step = {
            "node": "Supervisor",
            "action": "route_query",
            "module": module,
            "timestamp": _utc_now(),
            "status": "ok",
        }
        return {"module": module, "steps": _append_step(state, step)}

    def ensure_baseline(self, state: NavigatorState) -> NavigatorState:
        module = state["module"]
        latest = self.learning_layer.get_latest_baseline_summary(module)
        refreshed = False
        if not latest:
            latest = baseline_data_generator(module=module)
            refreshed = True
        else:
            refreshed_at = latest.get("last_refreshed")
            if refreshed_at:
                parsed = datetime.fromisoformat(refreshed_at)
                if datetime.now(timezone.utc) - parsed > self.baseline_ttl:
                    latest = baseline_data_generator(module=module)
                    refreshed = True

        step = {
            "node": "Baseline",
            "action": "baseline_data_generator",
            "module": module,
            "timestamp": _utc_now(),
            "status": "refreshed" if refreshed else "cached",
            "last_refreshed": latest.get("last_refreshed"),
        }
        return {"baseline": latest, "steps": _append_step(state, step)}

    def trajectory_replayer(self, state: NavigatorState) -> NavigatorState:
        module = state["module"]
        match = self.learning_layer.find_similar_trajectory(
            query=state["user_query"],
            module=module,
            threshold=85.0,
        )
        replay_message = ""
        if match:
            replay_message = f"Replaying verified path from query #{match['trajectory_id']}"

        step = {
            "node": "TrajectoryReplayer",
            "action": "retrieve_similar_trajectory",
            "module": module,
            "timestamp": _utc_now(),
            "status": "hit" if match else "miss",
            "similarity": match.get("similarity") if match else None,
        }
        return {
            "trajectory_match": match,
            "replay_message": replay_message,
            "steps": _append_step(state, step),
        }

    def _choose_replay_path(self, state: NavigatorState) -> Literal["replay_trajectory", "specialist_planner"]:
        if state.get("trajectory_match"):
            return "replay_trajectory"
        return "specialist_planner"

    def replay_trajectory(self, state: NavigatorState) -> NavigatorState:
        match = state["trajectory_match"]
        normalized_plan = _normalize_plan_calls(dict(match["plan"]), default_module=state["module"])
        step = {
            "node": "TrajectoryReplayer",
            "action": "replay_verified_path",
            "timestamp": _utc_now(),
            "status": "ok",
            "trajectory_id": match["trajectory_id"],
        }
        return {
            "plan": normalized_plan,
            "replay_used": True,
            "steps": _append_step(state, step),
        }

    def specialist_planner(self, state: NavigatorState) -> NavigatorState:
        module = state["module"]
        spec = get_module_spec(module)
        plan = plan_query_for_module(
            user_query=state["user_query"],
            module_spec=spec,
            baseline_summary=state.get("baseline", {}),
            retry_count=state.get("retry_count", 0),
            previous_verification=state.get("verification_result"),
        )
        plan = _normalize_plan_calls(plan, default_module=module)
        step = {
            "node": f"{module}Specialist",
            "action": "plan_query",
            "timestamp": _utc_now(),
            "status": "ok" if not plan.get("needs_user_input") else "needs_user_input",
            "resources": [call["resource"] for call in plan.get("calls", [])],
        }
        return {"plan": plan, "steps": _append_step(state, step)}

    def execute_tools(self, state: NavigatorState) -> NavigatorState:
        plan = state["plan"]
        if plan.get("unsupported"):
            step = {
                "node": "ToolExecutor",
                "action": "skip_execution",
                "timestamp": _utc_now(),
                "status": "unsupported",
            }
            return {
                "execution_result": {"status": "unsupported", "calls": [], "sources": []},
                "steps": _append_step(state, step),
            }
        if plan.get("needs_user_input"):
            step = {
                "node": "ToolExecutor",
                "action": "skip_execution",
                "timestamp": _utc_now(),
                "status": "skipped",
            }
            return {
                "execution_result": {"status": "needs_user_input", "calls": [], "sources": []},
                "steps": _append_step(state, step),
            }

        execution_result = multi_call_erp_rest(plan["calls"])
        step = {
            "node": "ToolExecutor",
            "action": "multi_call_erp_rest",
            "timestamp": _utc_now(),
            "status": execution_result["status"],
            "call_count": len(plan["calls"]),
        }
        return {"execution_result": execution_result, "steps": _append_step(state, step)}

    def resolve_reference_data(self, state: NavigatorState) -> NavigatorState:
        plan = state["plan"]
        if plan.get("needs_user_input") or not plan.get("calls"):
            return {
                "entity_resolutions": [],
                "steps": _append_step(
                    state,
                    {
                        "node": "ReferenceResolver",
                        "action": "skip_reference_resolution",
                        "timestamp": _utc_now(),
                        "status": "skipped",
                    },
                ),
            }

        resolutions: list[dict[str, Any]] = []
        question_lines: list[str] = []
        for call in plan["calls"]:
            hints = call.get("resolution_hints", {}) or {}
            for filter_field, hint in hints.items():
                partial_value = hint.get("value")
                if not partial_value:
                    continue
                resolution = resolve_reference_baseline_lookup(
                    module=call["module"],
                    resource=hint.get("resource", call["resource"]),
                    field_name=hint.get("field_name", filter_field),
                    partial_value=partial_value,
                    match_mode=hint.get("mode", "token_ci"),
                    fallback_sources=hint.get("fallback_sources"),
                )
                resolution_record = {
                    "filter_field": filter_field,
                    "resource": call["resource"],
                    **resolution,
                }
                resolutions.append(resolution_record)

                if resolution["status"] == "resolved":
                    resolved_filter_field = hint.get("resolved_filter_field", filter_field)
                    resolved_value_field = hint.get("resolved_value_field")
                    if resolved_value_field:
                        resolved_record = resolution.get("resolved_record", {}) or {}
                        if resolved_value_field in resolved_record and resolved_record[resolved_value_field]:
                            call.setdefault("filters", {})[resolved_filter_field] = str(resolved_record[resolved_value_field])
                        else:
                            call.setdefault("filters", {})[resolved_filter_field] = resolution["resolved_value"]
                        if resolved_filter_field != filter_field and filter_field in call["filters"]:
                            del call["filters"][filter_field]
                    else:
                        call.setdefault("filters", {})[resolved_filter_field] = resolution["resolved_value"]
                elif resolution["status"] == "multiple":
                    plan["needs_user_input"] = True
                    plan["missing_inputs"] = plan.get("missing_inputs", []) + [filter_field]
                    question_lines.append(
                        f"{filter_field}: choose one of {', '.join(resolution['candidates'][:5])}"
                    )
                elif resolution["status"] == "not_found":
                    plan["needs_user_input"] = True
                    plan["missing_inputs"] = plan.get("missing_inputs", []) + [filter_field]
                    question_lines.append(
                        f"{filter_field}: no live baseline match found for '{partial_value}'."
                    )

        if question_lines:
            plan["missing_inputs"] = list(dict.fromkeys(plan.get("missing_inputs", [])))
            plan["user_prompt"] = "Clarify the unresolved Oracle values:\n" + "\n".join(question_lines)
        else:
            plan["missing_inputs"] = []
            plan["user_prompt"] = ""

        overall_status = "resolved"
        if any(item["status"] == "multiple" for item in resolutions):
            overall_status = "multiple"
        elif any(item["status"] == "not_found" for item in resolutions):
            overall_status = "not_found"
        elif not resolutions:
            overall_status = "skipped"

        step = {
            "node": "ReferenceResolver",
            "action": "resolve_reference_data",
            "timestamp": _utc_now(),
            "status": overall_status,
            "resolutions": [
                {
                    "filter_field": item["filter_field"],
                    "status": item["status"],
                    "candidates": item.get("candidates", [])[:5],
                }
                for item in resolutions
            ],
        }
        return {"plan": plan, "entity_resolutions": resolutions, "steps": _append_step(state, step)}

    def verifier(self, state: NavigatorState) -> NavigatorState:
        plan = state["plan"]
        retry_requested = False
        if plan.get("unsupported"):
            verification_result = {
                "confidence": 0,
                "status": "skipped",
                "message": plan.get(
                    "unsupported_reason",
                    "Verification skipped because the required Oracle source is not configured in this agent.",
                ),
                "sources": [],
            }
        elif plan.get("needs_user_input"):
            verification_result = {
                "confidence": 0,
                "status": "skipped",
                "message": "Verification skipped until the missing identifiers are supplied.",
                "sources": [],
            }
        else:
            verification_result = verify_against_live(
                query_plan=plan,
                expected_data=state["execution_result"],
            )
            retry_requested = verification_result["confidence"] < 90 and state.get("retry_count", 0) < 1
        step = {
            "node": "Verifier",
            "action": "verify_against_live",
            "timestamp": _utc_now(),
            "status": verification_result["status"],
            "confidence": verification_result["confidence"],
        }
        return {
            "verification_result": verification_result,
            "retry_requested": retry_requested,
            "retry_count": state.get("retry_count", 0) + (1 if retry_requested else 0),
            "steps": _append_step(state, step),
        }

    def _choose_post_verify_path(self, state: NavigatorState) -> Literal["retry", "finalizer"]:
        if state["plan"].get("unsupported"):
            return "finalizer"
        if state["plan"].get("needs_user_input"):
            return "finalizer"
        if state.get("retry_requested"):
            return "retry"
        return "finalizer"

    def finalizer(self, state: NavigatorState) -> NavigatorState:
        module = state["module"]
        plan = state["plan"]
        execution = state["execution_result"]
        verification = state["verification_result"]
        baseline = state.get("baseline", {})
        replay_message = state.get("replay_message", "")
        spec = get_module_spec(module)
        trace_context = plan.get("cross_module_trace", {}) or {}

        deep_link_value = ""
        if not plan.get("needs_user_input") and execution.get("calls"):
            first_call = execution["calls"][0]
            first_item = first_call.get("first_item") or {}
            owner = _find_resource_owner(first_call.get("resource", ""))
            if owner:
                call_module, call_resource_spec = owner
                key_field = call_resource_spec.identifier_field
                key_value = first_item.get(key_field)
                if key_value:
                    deep_link_value = generate_deep_link(
                        object_type=call_resource_spec.object_type,
                        key=str(key_value),
                        action="edit",
                        resource=first_call["resource"],
                    )["deep_link"]

        sources = []
        for candidate in execution.get("sources", []) + verification.get("sources", []):
            if candidate and candidate not in sources:
                sources.append(candidate)

        if plan.get("needs_user_input"):
            verification_text = "User confirmation required before live execution and verification."
            confidence = 0
        elif plan.get("unsupported"):
            verification_text = plan.get(
                "unsupported_reason",
                "The current agent cannot prove this answer with the verified Oracle sources it has configured.",
            )
            confidence = 0
        elif verification["confidence"] >= 90:
            verification_text = "All data cross-checked against live pod"
            confidence = int(round(verification["confidence"]))
        else:
            verification_text = verification.get(
                "message",
                "Verification below threshold. The path was retried and still requires user confirmation.",
            )
            confidence = int(round(verification["confidence"]))

        final_response = {
            "module": module,
            "steps": state["steps"],
            "deep_link": deep_link_value,
            "baseline_used": baseline.get("last_refreshed"),
            "sources": sources,
            "confidence": confidence,
            "verification": verification_text,
            "replay": replay_message,
            "entity_resolutions": state.get("entity_resolutions", []),
            "plan": {
                "summary": plan.get("summary", ""),
                "needs_user_input": plan.get("needs_user_input", False),
                "missing_inputs": plan.get("missing_inputs", []),
                "calls": plan.get("calls", []),
            },
            "data": execution.get("calls", []),
        }

        if plan.get("unsupported"):
            final_response["question"] = plan.get(
                "recommended_path",
                "Add the required Oracle source before retrying this question.",
            )
            final_response["capability_gap"] = {
                "reason": plan.get("unsupported_reason", ""),
                "recommended_path": plan.get("recommended_path", ""),
                "module": plan.get("unsupported_module", module),
            }
        elif plan.get("needs_user_input"):
            final_response["question"] = plan.get("user_prompt", "Please provide the missing identifiers to continue.")
        elif verification["confidence"] < 90:
            final_response["question"] = "Please confirm the key identifiers or rerun after checking the live pod response."

        if trace_context.get("type") == "ap_invoice_to_gl_journal":
            invoice_call = next(
                (
                    call
                    for call in execution.get("calls", [])
                    if call.get("module") == "AP" and call.get("resource") == "invoices"
                ),
                {},
            )
            payload = invoice_call.get("payload", {})
            items = payload.get("items", []) if isinstance(payload, dict) else []
            invoice_numbers = [
                item.get("InvoiceNumber")
                for item in items[:10]
                if isinstance(item, dict) and item.get("InvoiceNumber")
            ]
            if not items:
                final_response["confidence"] = 0
                final_response["verification"] = "No live AP invoices matched the generated supplier or invoice filters, so the GL trace was not attempted."
                final_response["question"] = "Provide a more precise supplier name or an invoice number to continue tracing journals from AP."
            else:
                final_response["confidence"] = min(final_response["confidence"], 70)
                final_response["verification"] = (
                    "Live AP invoice candidates were verified, but the current verified REST catalog does not expose a direct AP-to-GL journal trace endpoint."
                )
                if len(invoice_numbers) == 1:
                    final_response["question"] = (
                        f"I found invoice {invoice_numbers[0]}. To complete the journal trace, provide a GL batch or ledger hint, "
                        "or extend the catalog with a verified subledger-accounting endpoint."
                    )
                else:
                    preview = ", ".join(invoice_numbers[:5]) if invoice_numbers else "the returned invoice list"
                    final_response["question"] = (
                        f"I found multiple AP invoices ({preview}). Narrow to one invoice number to continue the journal trace without guessing."
                    )

        return {"final_response": final_response}

    def reflector(self, state: NavigatorState) -> NavigatorState:
        reflection_result = reflect_and_store(
            user_query=state["user_query"],
            module=state["module"],
            plan=state["plan"],
            execution_result=state["execution_result"],
            final_response=state["final_response"],
            verification_result=state["verification_result"],
            baseline_summary=state.get("baseline", {}),
            feedback=state.get("user_feedback", ""),
            replay_used=state.get("replay_used", False),
        )
        return {"reflection_result": reflection_result}


def get_navigator() -> OracleFusionNavigator:
    return OracleFusionNavigator()


def run_query(user_query: str, user_feedback: str | None = None) -> dict[str, Any]:
    navigator = get_navigator()
    return navigator.invoke(user_query=user_query, user_feedback=user_feedback)


if __name__ == "__main__":
    demo_result = run_query("Show the latest invoice for supplier Vision Corporation")
    print(json.dumps(demo_result, indent=2))
