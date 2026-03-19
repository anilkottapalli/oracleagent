from __future__ import annotations

import unittest
from datetime import date

from module_agents import _relative_date_window, get_module_spec, plan_query_for_module
from tools import OracleRESTClient


class TimeFilterTests(unittest.TestCase):
    def test_relative_date_window_last_month(self) -> None:
        start_date, end_date = _relative_date_window("last month", today=date(2026, 3, 17)) or (None, None)
        self.assertEqual(start_date, date(2026, 2, 1))
        self.assertEqual(end_date, date(2026, 2, 28))

    def test_ap_invoice_query_gets_invoice_date_range(self) -> None:
        plan = plan_query_for_module(
            user_query="show top 10 invoices for supplier Receiver General last month",
            module_spec=get_module_spec("AP"),
            baseline_summary={},
        )
        call = plan["calls"][0]
        self.assertEqual(call["resource"], "invoices")
        self.assertIn("InvoiceDate", call["filters"])
        self.assertEqual(call["filters"]["InvoiceDate"]["op"], "between")

    def test_gl_journal_query_carries_relative_period_context(self) -> None:
        plan = plan_query_for_module(
            user_query="show journals for vision ledger last year",
            module_spec=get_module_spec("GL"),
            baseline_summary={},
        )
        self.assertEqual(plan["report_context"]["relative_period"], "last year")
        self.assertEqual(plan["report_context"]["start_date"], "2025-01-01")
        self.assertEqual(plan["report_context"]["end_date"], "2025-12-31")

    def test_q_builder_supports_between_and_in(self) -> None:
        client = object.__new__(OracleRESTClient)
        call = {
            "filters": {
                "InvoiceDate": {"op": "between", "from": "2026-02-01", "to": "2026-02-28"},
                "AccountingPeriod": {"op": "in", "values": ["Jan-26", "Feb-26"]},
            },
            "query_params": {},
            "endpoint_type": "erp",
            "limit": 10,
        }
        params = OracleRESTClient._build_params(client, call)
        self.assertIn("InvoiceDate>='2026-02-01'", params["q"])
        self.assertIn("InvoiceDate<='2026-02-28'", params["q"])
        self.assertIn("(AccountingPeriod='Jan-26' or AccountingPeriod='Feb-26')", params["q"])

    def test_supplier_name_drops_relative_period_suffix(self) -> None:
        plan = plan_query_for_module(
            user_query="show me top 10 invoices for supplier Receiver General last year",
            module_spec=get_module_spec("AP"),
            baseline_summary={},
        )
        call = plan["calls"][0]
        self.assertEqual(call["filters"]["Supplier"], "Receiver General")
        self.assertEqual(call["filters"]["InvoiceDate"]["op"], "between")


if __name__ == "__main__":
    unittest.main()
