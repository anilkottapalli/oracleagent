from __future__ import annotations

import json

import streamlit as st

from langgraph_agent import OracleFusionNavigator
from learning_layer import LearningLayer


st.set_page_config(page_title="Oracle ERP Cloud Navigator", page_icon=":material/account_tree:", layout="wide")

navigator = OracleFusionNavigator()
learning_layer = LearningLayer()

st.title("Oracle ERP Cloud Navigator Agent")
st.caption("Zero-hallucination Oracle ERP Cloud navigation with live verification, baseline refresh, and verified trajectory replay.")

with st.sidebar:
    st.subheader("Baseline")
    baseline_module = st.selectbox("Refresh module", ["all", "AP", "PO", "GL", "CM", "FA", "BIP"])
    if st.button("Refresh baseline now", use_container_width=True):
        refresh_result = navigator.refresh_baseline(module=baseline_module)
        st.success(f"Baseline refreshed at {refresh_result['last_refreshed']}")
        st.json(refresh_result)

    st.subheader("Latest refresh")
    for module in ["AP", "PO", "GL", "CM", "FA", "BIP"]:
        summary = learning_layer.get_latest_baseline_summary(module)
        st.write(f"{module}: {summary.get('last_refreshed', 'not yet refreshed')}")

query = st.text_area("Ask Oracle ERP Cloud", height=120, placeholder="Example: Show the latest journal batch for Vision Operations ledger")
feedback = st.text_input("Optional feedback for learning", placeholder="Example: Verified and accurate")

if st.button("Run Navigator", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Enter a query first.")
    else:
        with st.spinner("Running supervisor, live calls, and verification..."):
            result = navigator.invoke(user_query=query, user_feedback=feedback)
        col1, col2, col3 = st.columns(3)
        col1.metric("Live verification", result["verification"])
        col2.metric("Confidence", f"{result['confidence']}%")
        col3.metric("Baseline refreshed", result.get("baseline_used") or "n/a")

        if result.get("replay"):
            st.info(result["replay"])

        if result.get("question"):
            st.warning(result["question"])

        if result.get("capability_gap"):
            st.error("Capability gap detected for this question class.")
            st.json(result["capability_gap"])

        st.subheader("Strict JSON response")
        st.code(json.dumps(result, indent=2), language="json")

        with st.expander("Steps"):
            st.json(result["steps"])

        with st.expander("Data"):
            st.json(result["data"])
