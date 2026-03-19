from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import requests
from requests.auth import HTTPBasicAuth


SOAPENV = "http://schemas.xmlsoap.org/soap/envelope/"
V2 = "http://xmlns.oracle.com/oxp/service/v2"


@dataclass
class TemporaryBIPSettings:
    base_url: str
    username: str
    password: str
    temp_folder: str
    helper_path: Path
    artifacts_dir: Path
    soap_verified: bool
    verify_ssl: bool


def _today() -> date:
    return date.today()


def _escape_sql(value: str) -> str:
    return value.replace("'", "''")


def _sql_string(value: str) -> str:
    return f"'{_escape_sql(value)}'"


def _date_literal(value: date) -> str:
    return f"DATE '{value.isoformat()}'"


def _range_from_period(period_phrase: str) -> tuple[date, date] | None:
    today = _today()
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
        start = today.replace(day=1)
        return start, today
    if lowered == "this quarter":
        start_month = ((today.month - 1) // 3) * 3 + 1
        start = today.replace(month=start_month, day=1)
        return start, today
    if lowered == "this year":
        return today.replace(month=1, day=1), today
    if lowered == "last quarter":
        current_quarter_start_month = ((today.month - 1) // 3) * 3 + 1
        current_quarter_start = date(today.year, current_quarter_start_month, 1)
        end = current_quarter_start - timedelta(days=1)
        start_month = ((end.month - 1) // 3) * 3 + 1
        return date(end.year, start_month, 1), end
    if lowered == "last month":
        first_this_month = today.replace(day=1)
        last_prev_month = first_this_month - timedelta(days=1)
        return last_prev_month.replace(day=1), last_prev_month
    if lowered in {"last year", "last fiscal year"}:
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    if lowered == "this fiscal year":
        return date(today.year, 1, 1), today
    if lowered in {"next 7 days", "next seven days"}:
        return today, today + timedelta(days=7)
    if lowered.startswith("next ") and lowered.endswith(" days"):
        try:
            count = int(lowered.split()[1])
        except ValueError:
            return None
        return today, today + timedelta(days=count)
    if lowered.startswith("last ") and lowered.endswith(" days"):
        try:
            count = int(lowered.split()[1])
        except ValueError:
            return None
        return today - timedelta(days=max(1, count) - 1), today
    return None


def _period_clause(column_sql: str, period_phrase: str) -> str:
    date_range = _range_from_period(period_phrase)
    if not date_range:
        return ""
    start_date, end_date = date_range
    return f" AND TRUNC({column_sql}) BETWEEN {_date_literal(start_date)} AND {_date_literal(end_date)}"


def _optional_upper_equals(column_sql: str, value: str) -> str:
    if not value:
        return ""
    return f" AND UPPER({column_sql}) = UPPER({_sql_string(value)})"


def _build_sql_template(profile_name: str, params: dict[str, Any]) -> tuple[str, list[tuple[str, str]], str, str]:
    supplier = str(params.get("supplier", "") or "").strip()
    business_unit = str(params.get("business_unit", "") or "").strip()
    invoice_number = str(params.get("invoice_number", "") or "").strip()
    ledger = str(params.get("ledger", "") or "").strip()
    period = str(params.get("period", "") or "").strip()
    limit = int(params.get("limit") or 10)

    if profile_name == "SUPPLIER_SPEND":
        sql = f"""
SELECT
    REPLACE(ps.vendor_name, ',', ' ') AS SUPPLIER_NAME,
    ROUND(SUM(aia.invoice_amount), 2) AS TOTAL_SPEND,
    COUNT(*) AS INVOICE_COUNT,
    MAX(TO_CHAR(aia.invoice_date, 'YYYY-MM-DD')) AS LAST_INVOICE_DATE
FROM ap_invoices_all aia
JOIN poz_suppliers_v ps
    ON ps.party_id = aia.party_id
LEFT JOIN hr_all_organization_units haou
    ON haou.organization_id = aia.org_id
WHERE 1 = 1
{_period_clause('aia.invoice_date', period)}
{_optional_upper_equals('ps.vendor_name', supplier)}
{_optional_upper_equals('haou.name', business_unit)}
GROUP BY REPLACE(ps.vendor_name, ',', ' ')
ORDER BY TOTAL_SPEND DESC, SUPPLIER_NAME
FETCH FIRST {max(1, min(limit, 50))} ROWS ONLY
""".strip()
        return sql, [("SUPPLIER_NAME", "xsd:string"), ("TOTAL_SPEND", "xsd:double"), ("INVOICE_COUNT", "xsd:double"), ("LAST_INVOICE_DATE", "xsd:string")], "supplier_spend", "Temporary supplier spend extract"

    if profile_name == "AP_INVOICE_DETAILS":
        sql = f"""
SELECT DISTINCT
    aia.invoice_num AS INVOICE_NUMBER,
    REPLACE(ps.vendor_name, ',', ' ') AS SUPPLIER_NAME,
    NVL(haou.name, 'UNKNOWN') AS BUSINESS_UNIT,
    TO_CHAR(aia.invoice_date, 'YYYY-MM-DD') AS INVOICE_DATE,
    TO_CHAR(aia.gl_date, 'YYYY-MM-DD') AS GL_DATE,
    aia.invoice_amount AS INVOICE_AMOUNT,
    aia.invoice_currency_code AS INVOICE_CURRENCY,
    aia.invoice_type_lookup_code AS INVOICE_TYPE,
    DECODE(aia.payment_status_flag, 'Y', 'Paid', 'Not Paid') AS PAYMENT_STATUS,
    DECODE(aida.posted_flag, 'Y', 'Posted', 'Not Posted') AS ACCOUNTING_STATUS,
    DECODE(aia.cancelled_date, NULL,
        DECODE(aida.match_status_flag, 'A', 'Validated', 'T', 'Needs revalidation', 'Not validated'),
        'Cancelled') AS VALIDATION_STATUS,
    DECODE(aia.wfapproval_status,
        'WFAPPROVED','Workflow approved',
        'MANUALLY APPROVED','Manually approved',
        'REQUIRED','Required',
        'INITIATED','Initiated',
        'NOT REQUIRED','Not required',
        'STOPPED','Withdrawn',
        'REJECTED','Rejected',
        aia.wfapproval_status) AS APPROVAL_STATUS
FROM ap_invoices_all aia
JOIN ap_invoice_distributions_all aida
    ON aida.invoice_id = aia.invoice_id
   AND NVL(aida.reversal_flag, 'N') <> 'Y'
LEFT JOIN poz_suppliers_v ps
    ON ps.party_id = aia.party_id
LEFT JOIN hr_all_organization_units haou
    ON haou.organization_id = aia.org_id
WHERE 1 = 1
{_period_clause('aia.invoice_date', period)}
{_optional_upper_equals('ps.vendor_name', supplier)}
{_optional_upper_equals('haou.name', business_unit)}
{_optional_upper_equals('aia.invoice_num', invoice_number)}
ORDER BY aia.invoice_date DESC, aia.invoice_num
FETCH FIRST {max(1, min(limit, 200))} ROWS ONLY
""".strip()
        return sql, [
            ("INVOICE_NUMBER", "xsd:string"),
            ("SUPPLIER_NAME", "xsd:string"),
            ("BUSINESS_UNIT", "xsd:string"),
            ("INVOICE_DATE", "xsd:string"),
            ("GL_DATE", "xsd:string"),
            ("INVOICE_AMOUNT", "xsd:double"),
            ("INVOICE_CURRENCY", "xsd:string"),
            ("INVOICE_TYPE", "xsd:string"),
            ("PAYMENT_STATUS", "xsd:string"),
            ("ACCOUNTING_STATUS", "xsd:string"),
            ("VALIDATION_STATUS", "xsd:string"),
            ("APPROVAL_STATUS", "xsd:string"),
        ], "ap_invoice_details", "Temporary AP invoice details extract"

    if profile_name == "AP_CREDIT_MEMO_ACTIVITY":
        sql = f"""
SELECT
    NVL(haou.name, 'UNKNOWN') AS BUSINESS_UNIT,
    COUNT(*) AS CREDIT_MEMO_COUNT,
    ROUND(SUM(aia.invoice_amount), 2) AS TOTAL_CREDIT_MEMO_AMOUNT
FROM ap_invoices_all aia
LEFT JOIN hr_all_organization_units haou
    ON haou.organization_id = aia.org_id
LEFT JOIN poz_suppliers_v ps
    ON ps.party_id = aia.party_id
WHERE UPPER(aia.invoice_type_lookup_code) LIKE 'CREDIT%'
{_period_clause('aia.invoice_date', period)}
{_optional_upper_equals('haou.name', business_unit)}
{_optional_upper_equals('ps.vendor_name', supplier)}
GROUP BY NVL(haou.name, 'UNKNOWN')
ORDER BY TOTAL_CREDIT_MEMO_AMOUNT DESC
""".strip()
        return sql, [("BUSINESS_UNIT", "xsd:string"), ("CREDIT_MEMO_COUNT", "xsd:double"), ("TOTAL_CREDIT_MEMO_AMOUNT", "xsd:double")], "credit_memo_activity", "Temporary AP credit memo extract"

    if profile_name == "AP_SUPPLIER_MASTER":
        sql = f"""
SELECT DISTINCT
    NVL(haou.name, 'UNKNOWN') AS BUSINESS_UNIT_NAME,
    aps.vendor_id AS VENDOR_ID,
    aps.segment1 AS SUPPLIER_NUMBER,
    REPLACE(aps.vendor_name, ',', ' ') AS SUPPLIER_NAME,
    REPLACE(pzss.vendor_site_code, ',', ' ') AS SUPPLIER_SITE_CODE,
    CASE
        WHEN SYSDATE > NVL(pzss.inactive_date, SYSDATE + 1)
          OR SYSDATE > NVL(aps.end_date_active, SYSDATE + 1) THEN 0
        ELSE 1
    END AS IS_ACTIVE,
    NVL(REPLACE(paymeth.payment_method_code, ',', ' '), '') AS PAYMENT_METHOD_CODE,
    ptp.rep_registration_number AS REGISTRATION_NUMBER,
    ieba.bank_account_num AS BANK_ACCOUNT_NO,
    ieba.iban AS IBAN
FROM poz_suppliers_v aps
JOIN poz_supplier_sites_v pzss
    ON aps.vendor_id = pzss.vendor_id
LEFT JOIN hr_all_organization_units haou
    ON pzss.prc_bu_id = haou.organization_id
LEFT JOIN iby_external_payees_all payee
    ON pzss.vendor_site_id = payee.supplier_site_id
   AND payee.payment_function = 'PAYABLES_DISB'
LEFT JOIN iby_pmt_instr_uses_all ipi
    ON ipi.ext_pmt_party_id = payee.ext_payee_id
   AND TRUNC(SYSDATE) < TRUNC(NVL(ipi.end_date, SYSDATE + 1))
   AND ipi.instrument_type = 'BANKACCOUNT'
LEFT JOIN iby_account_owners iao
    ON iao.ext_bank_account_id = ipi.instrument_id
   AND payee.payee_party_id = iao.account_owner_party_id
LEFT JOIN iby_ext_bank_accounts ieba
    ON ieba.ext_bank_account_id = iao.ext_bank_account_id
LEFT JOIN iby_ext_party_pmt_mthds paymeth
    ON pzss.party_site_id = payee.party_site_id
   AND payee.ext_payee_id = paymeth.ext_pmt_party_id
   AND paymeth.primary_flag = 'Y'
LEFT JOIN zx_party_tax_profile ptp
    ON aps.party_id = ptp.party_id
   AND ptp.party_type_code = 'THIRD_PARTY'
WHERE 1 = 1
{_optional_upper_equals('aps.vendor_name', supplier)}
{_optional_upper_equals('haou.name', business_unit)}
ORDER BY SUPPLIER_NAME, SUPPLIER_SITE_CODE
FETCH FIRST {max(1, min(limit, 200))} ROWS ONLY
""".strip()
        return sql, [
            ("BUSINESS_UNIT_NAME", "xsd:string"),
            ("VENDOR_ID", "xsd:double"),
            ("SUPPLIER_NUMBER", "xsd:string"),
            ("SUPPLIER_NAME", "xsd:string"),
            ("SUPPLIER_SITE_CODE", "xsd:string"),
            ("IS_ACTIVE", "xsd:double"),
            ("PAYMENT_METHOD_CODE", "xsd:string"),
            ("REGISTRATION_NUMBER", "xsd:string"),
            ("BANK_ACCOUNT_NO", "xsd:string"),
            ("IBAN", "xsd:string"),
        ], "ap_supplier_master", "Temporary AP supplier master extract"

    if profile_name == "AP_PAYMENT_HISTORY":
        sql = f"""
SELECT
    REPLACE(hp.party_name, ',', ' ') AS SUPPLIER_NAME,
    aia.invoice_num AS INVOICE_NUMBER,
    TO_CHAR(ipa.payment_date, 'YYYY-MM-DD') AS PAYMENT_DATE,
    aca.check_number AS PAYMENT_NUMBER,
    aipa.payment_currency_code AS PAYMENT_CURRENCY_CODE,
    aia.invoice_amount AS INVOICE_AMOUNT,
    aca.amount AS PAYMENT_AMOUNT
FROM ap_invoices_all aia
JOIN ap_invoice_payments_all aipa
    ON aipa.invoice_id = aia.invoice_id
   AND aipa.reversal_flag IS NULL
JOIN ap_checks_all aca
    ON aca.check_id = aipa.check_id
   AND aca.void_date IS NULL
JOIN iby_payments_all ipa
    ON ipa.payment_id = aca.payment_id
   AND ipa.payments_complete_flag = 'Y'
JOIN hz_parties hp
    ON hp.party_id = ipa.payee_party_id
LEFT JOIN hr_all_organization_units haou
    ON haou.organization_id = aia.org_id
WHERE 1 = 1
{_period_clause('ipa.payment_date', period)}
{_optional_upper_equals('hp.party_name', supplier)}
{_optional_upper_equals('haou.name', business_unit)}
{_optional_upper_equals('aia.invoice_num', invoice_number)}
ORDER BY ipa.payment_date DESC, aia.invoice_num
FETCH FIRST {max(1, min(limit, 200))} ROWS ONLY
""".strip()
        return sql, [("SUPPLIER_NAME", "xsd:string"), ("INVOICE_NUMBER", "xsd:string"), ("PAYMENT_DATE", "xsd:string"), ("PAYMENT_NUMBER", "xsd:string"), ("PAYMENT_CURRENCY_CODE", "xsd:string"), ("INVOICE_AMOUNT", "xsd:double"), ("PAYMENT_AMOUNT", "xsd:double")], "invoice_payment_history", "Temporary AP payment history extract"

    if profile_name == "AP_TO_GL_TRACE":
        sql = f"""
SELECT DISTINCT
    REPLACE(hp.party_name, ',', ' ') AS SUPPLIER_NAME,
    aia.invoice_num AS INVOICE_NUMBER,
    glb.name AS JOURNAL_BATCH_NAME,
    gjh.name AS JOURNAL_NAME,
    gjh.period_name AS ACCOUNTING_PERIOD,
    gjh.status AS JOURNAL_STATUS,
    TO_CHAR(gjh.date_created, 'YYYY-MM-DD') AS JOURNAL_CREATED_DATE
FROM ap_invoices_all aia
JOIN hz_parties hp
    ON hp.party_id = aia.party_id
JOIN xla_transaction_entities xte
    ON xte.source_id_int_1 = aia.invoice_id
   AND xte.entity_code = 'AP_INVOICES'
   AND xte.application_id = 200
JOIN xla_events xe
    ON xe.entity_id = xte.entity_id
   AND xe.application_id = xte.application_id
JOIN xla_ae_headers xah
    ON xah.event_id = xe.event_id
   AND xah.application_id = xe.application_id
JOIN xla_ae_lines xal
    ON xal.ae_header_id = xah.ae_header_id
   AND xal.application_id = xah.application_id
JOIN gl_import_references gir
    ON gir.gl_sl_link_id = xal.gl_sl_link_id
   AND gir.gl_sl_link_table = xal.gl_sl_link_table
JOIN gl_je_lines gjl
    ON gjl.je_header_id = gir.je_header_id
   AND gjl.je_line_num = gir.je_line_num
JOIN gl_je_headers gjh
    ON gjh.je_header_id = gjl.je_header_id
JOIN gl_je_batches glb
    ON glb.je_batch_id = gjh.je_batch_id
LEFT JOIN hr_all_organization_units haou
    ON haou.organization_id = aia.org_id
WHERE 1 = 1
{_optional_upper_equals('hp.party_name', supplier)}
{_optional_upper_equals('aia.invoice_num', invoice_number)}
{_optional_upper_equals('haou.name', business_unit)}
ORDER BY gjh.date_created DESC, aia.invoice_num
FETCH FIRST {max(1, min(limit, 100))} ROWS ONLY
""".strip()
        return sql, [("SUPPLIER_NAME", "xsd:string"), ("INVOICE_NUMBER", "xsd:string"), ("JOURNAL_BATCH_NAME", "xsd:string"), ("JOURNAL_NAME", "xsd:string"), ("ACCOUNTING_PERIOD", "xsd:string"), ("JOURNAL_STATUS", "xsd:string"), ("JOURNAL_CREATED_DATE", "xsd:string")], "ap_to_gl_trace", "Temporary AP-to-GL trace extract"

    if profile_name in {"SLA_TO_AP", "SLA_TO_GL", "SLA_TRACE"}:
        sql = f"""
SELECT DISTINCT
    xte.transaction_number AS SOURCE_TRANSACTION_NUMBER,
    xte.entity_code AS ENTITY_CODE,
    xah.ae_header_id AS AE_HEADER_ID,
    xah.accounting_entry_status_code AS ACCOUNTING_ENTRY_STATUS,
    xah.gl_transfer_status_code AS GL_TRANSFER_STATUS,
    gjh.name AS JOURNAL_NAME,
    glb.name AS JOURNAL_BATCH_NAME,
    gjh.period_name AS ACCOUNTING_PERIOD,
    TO_CHAR(gjh.date_created, 'YYYY-MM-DD') AS JOURNAL_CREATED_DATE
FROM xla_transaction_entities xte
JOIN xla_events xe
    ON xe.entity_id = xte.entity_id
   AND xe.application_id = xte.application_id
JOIN xla_ae_headers xah
    ON xah.event_id = xe.event_id
   AND xah.application_id = xe.application_id
JOIN xla_ae_lines xal
    ON xal.ae_header_id = xah.ae_header_id
   AND xal.application_id = xah.application_id
LEFT JOIN gl_import_references gir
    ON gir.gl_sl_link_id = xal.gl_sl_link_id
   AND gir.gl_sl_link_table = xal.gl_sl_link_table
LEFT JOIN gl_je_lines gjl
    ON gjl.je_header_id = gir.je_header_id
   AND gjl.je_line_num = gir.je_line_num
LEFT JOIN gl_je_headers gjh
    ON gjh.je_header_id = gjl.je_header_id
LEFT JOIN gl_je_batches glb
    ON glb.je_batch_id = gjh.je_batch_id
WHERE 1 = 1
{_optional_upper_equals('xte.transaction_number', invoice_number)}
ORDER BY gjh.date_created DESC NULLS LAST
FETCH FIRST {max(1, min(limit, 100))} ROWS ONLY
""".strip()
        return sql, [
            ("SOURCE_TRANSACTION_NUMBER", "xsd:string"),
            ("ENTITY_CODE", "xsd:string"),
            ("AE_HEADER_ID", "xsd:double"),
            ("ACCOUNTING_ENTRY_STATUS", "xsd:string"),
            ("GL_TRANSFER_STATUS", "xsd:string"),
            ("JOURNAL_NAME", "xsd:string"),
            ("JOURNAL_BATCH_NAME", "xsd:string"),
            ("ACCOUNTING_PERIOD", "xsd:string"),
            ("JOURNAL_CREATED_DATE", "xsd:string"),
        ], "sla_trace", "Temporary SLA trace extract"

    if profile_name == "AP_AGING":
        sql = f"""
SELECT
    CASE
        WHEN TRUNC(SYSDATE) - TRUNC(apsa.due_date) BETWEEN 0 AND 30 THEN '0-30'
        WHEN TRUNC(SYSDATE) - TRUNC(apsa.due_date) BETWEEN 31 AND 60 THEN '31-60'
        WHEN TRUNC(SYSDATE) - TRUNC(apsa.due_date) BETWEEN 61 AND 90 THEN '61-90'
        ELSE '90+'
    END AS AGE_BUCKET,
    COUNT(*) AS INVOICE_COUNT,
    ROUND(SUM(NVL(apsa.amount_remaining, 0)), 2) AS OUTSTANDING_AMOUNT
FROM ap_payment_schedules_all apsa
JOIN ap_invoices_all aia
    ON aia.invoice_id = apsa.invoice_id
LEFT JOIN poz_suppliers_v ps
    ON ps.party_id = aia.party_id
LEFT JOIN hr_all_organization_units haou
    ON haou.organization_id = aia.org_id
WHERE NVL(apsa.amount_remaining, 0) <> 0
{_optional_upper_equals('ps.vendor_name', supplier)}
{_optional_upper_equals('haou.name', business_unit)}
GROUP BY CASE
    WHEN TRUNC(SYSDATE) - TRUNC(apsa.due_date) BETWEEN 0 AND 30 THEN '0-30'
    WHEN TRUNC(SYSDATE) - TRUNC(apsa.due_date) BETWEEN 31 AND 60 THEN '31-60'
    WHEN TRUNC(SYSDATE) - TRUNC(apsa.due_date) BETWEEN 61 AND 90 THEN '61-90'
    ELSE '90+'
END
ORDER BY AGE_BUCKET
""".strip()
        return sql, [("AGE_BUCKET", "xsd:string"), ("INVOICE_COUNT", "xsd:double"), ("OUTSTANDING_AMOUNT", "xsd:double")], "ap_aging", "Temporary AP aging extract"

    if profile_name == "GL_TRIAL_BALANCE":
        sql = f"""
SELECT
    gl.name AS LEDGER_NAME,
    gb.period_name AS PERIOD_NAME,
    ROUND(SUM(NVL(gb.begin_balance_dr, 0) - NVL(gb.begin_balance_cr, 0)), 2) AS BEGINNING_BALANCE,
    ROUND(SUM(NVL(gb.period_net_dr, 0) - NVL(gb.period_net_cr, 0)), 2) AS PERIOD_BALANCE
FROM gl_balances gb
JOIN gl_ledgers gl
    ON gl.ledger_id = gb.ledger_id
WHERE gb.actual_flag = 'A'
  AND gb.currency_code = gl.currency_code
{_optional_upper_equals('gl.name', ledger)}
{_optional_upper_equals('gb.period_name', period)}
GROUP BY gl.name, gb.period_name
ORDER BY gl.name, gb.period_name
""".strip()
        return sql, [("LEDGER_NAME", "xsd:string"), ("PERIOD_NAME", "xsd:string"), ("BEGINNING_BALANCE", "xsd:double"), ("PERIOD_BALANCE", "xsd:double")], "gl_trial_balance", "Temporary GL trial balance extract"

    if profile_name == "GL_JOURNAL_ACTIVITY":
        sql = f"""
SELECT
    glb.name AS JOURNAL_BATCH_NAME,
    gjh.name AS JOURNAL_NAME,
    glb.default_period_name AS DEFAULT_PERIOD_NAME,
    gjh.status AS JOURNAL_STATUS,
    gjh.je_source AS JOURNAL_SOURCE,
    gjh.je_category AS JOURNAL_CATEGORY,
    gjh.created_by AS CREATED_BY,
    TO_CHAR(gjh.date_created, 'YYYY-MM-DD') AS DATE_CREATED,
    gjh.last_updated_by AS LAST_UPDATED_BY,
    TO_CHAR(gjh.last_update_date, 'YYYY-MM-DD') AS LAST_UPDATE_DATE
FROM gl_je_batches glb
JOIN gl_je_headers gjh
    ON glb.je_batch_id = gjh.je_batch_id
LEFT JOIN gl_ledgers gl
    ON gl.ledger_id = gjh.ledger_id
WHERE 1 = 1
{_optional_upper_equals('gl.name', ledger)}
{_optional_upper_equals('gjh.period_name', period)}
ORDER BY gjh.date_created DESC
FETCH FIRST {max(1, min(limit, 200))} ROWS ONLY
""".strip()
        return sql, [
            ("JOURNAL_BATCH_NAME", "xsd:string"),
            ("JOURNAL_NAME", "xsd:string"),
            ("DEFAULT_PERIOD_NAME", "xsd:string"),
            ("JOURNAL_STATUS", "xsd:string"),
            ("JOURNAL_SOURCE", "xsd:string"),
            ("JOURNAL_CATEGORY", "xsd:string"),
            ("CREATED_BY", "xsd:string"),
            ("DATE_CREATED", "xsd:string"),
            ("LAST_UPDATED_BY", "xsd:string"),
            ("LAST_UPDATE_DATE", "xsd:string"),
        ], "gl_journal_activity", "Temporary GL journal activity extract"

    raise ValueError(f"Unsupported temporary BI Publisher profile: {profile_name}")


def _render_datamodel(display_name: str, sql: str, columns: list[tuple[str, str]]) -> str:
    elements = []
    for index, (name, data_type) in enumerate(columns, start=1):
        elements.append(
            f'               <element name="{escape(name)}" value="{escape(name)}" label="{escape(name)}" dataType="{escape(data_type)}" fieldOrder="{index}"/>'
        )
    element_xml = "\n".join(elements)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<dataModel xmlns="http://xmlns.oracle.com/oxp/xmlp" version="2.0" xmlns:xdm="http://xmlns.oracle.com/oxp/xmlp" xmlns:xsd="http://wwww.w3.org/2001/XMLSchema" defaultDataSourceRef="ApplicationDB_FSCM">
   <description><![CDATA[{display_name}]]></description>
   <dataProperties>
      <property name="include_parameters" value="false"/>
      <property name="include_null_Element" value="true"/>
      <property name="include_rowsettag" value="false"/>
      <property name="xml_tag_case" value="upper"/>
      <property name="generate_output_format" value="xml"/>
   </dataProperties>
   <dataSets>
      <dataSet name="Q1" type="complex">
         <sql dataSourceRef="ApplicationDB_FSCM"><![CDATA[
{sql}
         ]]></sql>
      </dataSet>
   </dataSets>
   <output rootName="DATA_DS" uniqueRowName="false">
      <nodeList name="data-structure">
         <dataStructure tagName="DATA_DS">
            <group name="G_1" label="G_1" source="Q1">
{element_xml}
            </group>
         </dataStructure>
      </nodeList>
   </output>
   <eventTriggers/>
   <lexicals/>
   <parameters/>
   <valueSets/>
   <bursting/>
   <validations>
      <validation>N</validation>
   </validations>
   <display>
      <layouts>
         <layout name="Q1" left="240px" top="40px"/>
         <layout name="DATA_DS" left="0px" top="40px"/>
      </layouts>
      <groupLinks/>
   </display>
</dataModel>
"""


def _render_metadata(display_name: str, description: str, object_path: str) -> str:
    encoded_path = object_path.replace("/", "%2F").replace(" ", "+")
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<metadata>
  <entries>
    <entry>
      <key><![CDATA[bip:DisplayName]]></key>
      <value><![CDATA[{display_name}]]></value>
    </entry>
    <entry>
      <key><![CDATA[DESCRIPTION]]></key>
      <value><![CDATA[{description}]]></value>
    </entry>
    <entry>
      <key><![CDATA[propertyMap]]></key>
      <value><![CDATA[1]]></value>
    </entry>
    <entry>
      <key><![CDATA[path]]></key>
      <value><![CDATA[{encoded_path}]]></value>
    </entry>
  </entries>
</metadata>
"""


def _render_security(object_path: str) -> str:
    escaped_path = escape(object_path)
    return f"""<?xml version = '1.0' encoding = 'UTF-8'?>
<security>
   <policy rolename="BIAuthor" roleGUID="BIAuthor" roleDisplayName="BI Author Role">
      <folderPermission>
         <allow path="{escaped_path}" recursive="false" permissions="oracle.bi.publisher.fullControl,;&#x9; "/>
      </folderPermission>
   </policy>
   <policy rolename="BIAdministrator" roleGUID="BIAdministrator" roleDisplayName="BI Administrator Role">
      <folderPermission>
         <allow path="{escaped_path}" recursive="false" permissions="oracle.bi.publisher.fullControl,;&#x9; "/>
      </folderPermission>
   </policy>
   <policy rolename="BIConsumer" roleGUID="BIConsumer" roleDisplayName="BI Consumer Role">
      <folderPermission>
         <allow path="{escaped_path}" recursive="false" permissions="oracle.bi.publisher.read,;&#x9; oracle.bi.publisher.traverse,;&#x9; "/>
      </folderPermission>
   </policy>
</security>
"""


def _helper_command(settings: TemporaryBIPSettings, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(settings.helper_path), "--config", str(settings.artifacts_dir / "oracle-api.config.json"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _soap_envelope(inner: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<soapenv:Envelope xmlns:soapenv="{SOAPENV}" xmlns:v2="{V2}">'
        f"<soapenv:Body>{inner}</soapenv:Body>"
        "</soapenv:Envelope>"
    )


def _post_soap(settings: TemporaryBIPSettings, service_path: str, body: str) -> str:
    response = requests.post(
        f"{settings.base_url.rstrip('/')}{service_path}",
        data=body.encode("utf-8"),
        auth=HTTPBasicAuth(settings.username, settings.password),
        headers={"Content-Type": "text/xml; charset=utf-8", "SOAPAction": ""},
        timeout=300,
        verify=settings.verify_ssl,
    )
    response.raise_for_status()
    return response.text


def _delete_catalog_object(settings: TemporaryBIPSettings, object_path: str) -> None:
    inner = (
        "<v2:deleteObject>"
        f"<v2:objectAbsolutePath>{escape(object_path)}</v2:objectAbsolutePath>"
        f"<v2:userID>{escape(settings.username)}</v2:userID>"
        f"<v2:password>{escape(settings.password)}</v2:password>"
        "</v2:deleteObject>"
    )
    _post_soap(settings, "/xmlpserver/services/v2/CatalogService", _soap_envelope(inner))


def _write_helper_config(settings: TemporaryBIPSettings) -> None:
    config_path = settings.artifacts_dir / "oracle-api.config.json"
    config_path.write_text(
        json.dumps(
            {
                "baseUrl": settings.base_url,
                "authMethod": "basic",
                "username": settings.username,
                "password": settings.password,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _verify_soap_services(settings: TemporaryBIPSettings) -> None:
    if not settings.soap_verified:
        raise ValueError("Temporary BI Publisher mode requires ORACLE_BIP_SOAP_VERIFIED=true.")
    for service_path in (
        "/xmlpserver/services/v2/CatalogService?wsdl",
        "/xmlpserver/services/v2/ReportService?wsdl",
    ):
        response = requests.get(
            f"{settings.base_url.rstrip('/')}{service_path}",
            auth=HTTPBasicAuth(settings.username, settings.password),
            timeout=60,
            verify=settings.verify_ssl,
        )
        response.raise_for_status()


def _settings_from_env(base_url: str, username: str, password: str, verify_ssl: bool) -> TemporaryBIPSettings:
    helper_path = Path(
        "C:/Users/kottapan/.codex/skills/oracle-payables-rest-api/scripts/bip_publisher_helper.py"
    )
    temp_folder = os.getenv("ORACLE_BIP_TEMP_FOLDER", "").strip() or "/Custom/CodexTemp"
    artifacts_dir = Path("C:/oracleAgent/.bip_temp")
    helper_path = Path(os.getenv("ORACLE_BIP_HELPER_PATH", str(helper_path)))
    artifacts_dir = Path(os.getenv("ORACLE_BIP_TEMP_ARTIFACT_DIR", str(artifacts_dir)))
    soap_verified = os.getenv("ORACLE_BIP_SOAP_VERIFIED", "false").lower() in {"1", "true", "yes"}
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return TemporaryBIPSettings(
        base_url=base_url,
        username=username,
        password=password,
        temp_folder=temp_folder.rstrip("/"),
        helper_path=helper_path,
        artifacts_dir=artifacts_dir,
        soap_verified=soap_verified,
        verify_ssl=verify_ssl,
    )


def run_temporary_bip_extract(
    *,
    profile_name: str,
    params: dict[str, Any],
    base_url: str,
    username: str,
    password: str,
    verify_ssl: bool,
    output_format: str = "csv",
) -> dict[str, Any]:
    settings = _settings_from_env(base_url=base_url, username=username, password=password, verify_ssl=verify_ssl)
    if not settings.helper_path.exists():
        raise FileNotFoundError(f"BI Publisher helper not found: {settings.helper_path}")

    _verify_soap_services(settings)
    _write_helper_config(settings)

    list_result = _helper_command(settings, "list-folder", "--folder", settings.temp_folder)
    if list_result.returncode != 0:
        raise RuntimeError(f"Unable to inspect temporary BI Publisher folder {settings.temp_folder}: {list_result.stderr or list_result.stdout}")

    sql, columns, topic, description = _build_sql_template(profile_name, params)
    suffix = datetime.utcnow().strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    display_name = f"DM_CODEX_{topic}_{suffix}"
    object_path = f"{settings.temp_folder}/{display_name}.xdm"
    run_dir = settings.artifacts_dir / display_name
    run_dir.mkdir(parents=True, exist_ok=True)
    package_dir = run_dir / "package"
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "_datamodel.xdm").write_text(_render_datamodel(display_name, sql, columns), encoding="utf-8")
    (package_dir / "~metadata.meta").write_text(_render_metadata(display_name, description, object_path), encoding="utf-8")
    (package_dir / "~security.sec").write_text(_render_security(object_path), encoding="utf-8")

    upload_result = _helper_command(settings, "upload-xdmz", "--source-dir", str(package_dir), "--object-path", object_path)
    if upload_result.returncode != 0:
        raise RuntimeError(f"Temporary BI Publisher upload failed: {upload_result.stderr or upload_result.stdout}")

    xml_path = run_dir / "output.xml"
    csv_path = run_dir / "output.csv"
    cleanup_error = ""
    try:
        run_result = _helper_command(
            settings,
            "run-datamodel",
            "--object-path",
            object_path,
            "--output-xml",
            str(xml_path),
            "--attribute-format",
            "xml",
        )
        if run_result.returncode != 0:
            raise RuntimeError(f"Temporary BI Publisher execution failed: {run_result.stderr or run_result.stdout}")

        if output_format.lower() == "csv":
            csv_result = _helper_command(settings, "xml-to-csv", "--input-xml", str(xml_path), "--output-csv", str(csv_path))
            if csv_result.returncode != 0:
                raise RuntimeError(f"XML-to-CSV conversion failed: {csv_result.stderr or csv_result.stdout}")

        items: list[dict[str, Any]] = []
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                items = list(csv.DictReader(handle))

        return {
            "items": items,
            "count": len(items),
            "tempObjectPath": object_path,
            "localXmlPath": str(xml_path),
            "localCsvPath": str(csv_path) if csv_path.exists() else "",
            "rowCount": len(items),
            "source": "temporary_bip_soap",
        }
    finally:
        try:
            _delete_catalog_object(settings, object_path)
        except Exception as exc:  # pragma: no cover - cleanup path depends on pod behavior
            cleanup_error = str(exc)
        if cleanup_error:
            failure_log = run_dir / "cleanup_error.txt"
            failure_log.write_text(cleanup_error, encoding="utf-8")
