"""
Utility functions for the Comparative Financial Analysis Dashboard.

Three categories:
  1. SEC EDGAR helpers — download filings and XBRL data
  2. Financial calculations — derived metrics with full traceability
  3. Document processing — HTML parsing, chunking, citation formatting
"""

import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import requests
from bs4 import BeautifulSoup, Tag
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class FilingMetadata:
    """Metadata attached to every document chunk for traceability."""
    ticker: str
    company_name: str
    form_type: str          # "10-K" or "10-Q"
    fiscal_year: int
    fiscal_period: str      # "FY", "Q1", "Q2", "Q3"
    filing_date: str
    accession_number: str
    source_url: str
    section: str = ""       # e.g., "MD&A", "Risk Factors", "Financial Statements"
    is_table: bool = False
    page_hint: str = ""     # best-effort page/table reference

    def to_dict(self) -> dict:
        return asdict(self)

    def citation_string(self) -> str:
        period = f"FY{self.fiscal_year}" if self.fiscal_period == "FY" else f"FY{self.fiscal_year} {self.fiscal_period}"
        parts = [self.ticker, self.form_type, period]
        if self.section:
            parts.append(self.section)
        if self.page_hint:
            parts.append(self.page_hint)
        return f"[Source: {', '.join(parts)}]"


@dataclass
class FinancialMetricResult:
    """A computed financial metric with full traceability."""
    metric_name: str
    value: Optional[float]
    unit: str               # "percent", "USD", "ratio"
    formula: str            # human-readable formula
    inputs: dict            # {input_name: value} — the raw numbers used
    sources: list = field(default_factory=list)  # list of citation strings
    ticker: str = ""
    period: str = ""
    notes: str = ""         # any caveats, conflicts, or warnings

    def formatted_value(self) -> str:
        if self.value is None:
            return "N/A (insufficient data)"
        if self.unit == "percent":
            return f"{self.value:.2f}%"
        elif self.unit == "USD":
            return _format_currency(self.value)
        elif self.unit == "ratio":
            return f"{self.value:.2f}x"
        return f"{self.value:,.2f}"


# ---------------------------------------------------------------------------
# SEC EDGAR API Helpers
# ---------------------------------------------------------------------------

def _edgar_headers() -> dict:
    """SEC EDGAR requires a descriptive User-Agent header."""
    return {
        "User-Agent": config.EDGAR_USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    }


def _rate_limit():
    """Respect SEC's 10 requests/second limit."""
    time.sleep(config.EDGAR_RATE_LIMIT_DELAY)


def get_company_submissions(cik: str) -> dict:
    """Fetch the full filing index for a company from EDGAR."""
    url = config.EDGAR_SUBMISSIONS_URL.format(cik=cik)
    _rate_limit()
    resp = requests.get(url, headers=_edgar_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_company_facts_xbrl(cik: str) -> dict:
    """Fetch structured XBRL company facts (all historical financial data)."""
    url = config.EDGAR_XBRL_COMPANY_FACTS_URL.format(cik=cik)
    _rate_limit()
    resp = requests.get(url, headers=_edgar_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json()


def find_filing_url(submissions: dict, form_type: str, fiscal_year: int,
                    fiscal_period: str, cik: str) -> Optional[dict]:
    """
    Search the submissions index for a specific filing.
    Returns {accession_number, filing_date, primary_document, source_url} or None.
    """
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    accessions = recent.get("accessionNumber", [])
    filing_dates = recent.get("filingDate", [])
    primary_docs = recent.get("primaryDocument", [])
    report_dates = recent.get("reportDate", [])

    target_form = form_type  # "10-K" or "10-Q"

    candidates = []
    for i, form in enumerate(forms):
        if form != target_form:
            continue
        report_date = report_dates[i] if i < len(report_dates) else ""
        filing_date = filing_dates[i] if i < len(filing_dates) else ""

        # Match by report date year and approximate fiscal period
        if report_date:
            rd_year = int(report_date[:4])
            rd_month = int(report_date[5:7])
        else:
            continue

        # Determine the fiscal year this filing belongs to
        ticker = None
        for t, info in config.COMPANIES.items():
            if info["cik"] == cik:
                ticker = t
                break

        fy_end_month = config.COMPANIES.get(ticker, {}).get("fiscal_year_end_month", 12) if ticker else 12

        # For companies with non-December fiscal years (like NVIDIA ending in January):
        # FY2025 ends Jan 2025, so the 10-K report date would be around Jan 2025
        if fy_end_month != 12:
            # NVIDIA: FY2025 ends Jan 2025 → report_date ~ Jan 2025
            if fiscal_period == "FY":
                if rd_year == fiscal_year and rd_month == fy_end_month:
                    candidates.append(i)
                # Also check: sometimes report_date for the 10-K is the FY end date
                elif rd_year == fiscal_year and rd_month <= fy_end_month + 1:
                    candidates.append(i)
            elif fiscal_period == "Q1":
                # Q1 of FY2025 for NVIDIA ends ~Apr 2024
                expected_month = fy_end_month + 3
                expected_year = fiscal_year - 1
                if expected_month > 12:
                    expected_month -= 12
                    expected_year = fiscal_year
                if rd_year == expected_year and abs(rd_month - expected_month) <= 1:
                    candidates.append(i)
            elif fiscal_period == "Q2":
                expected_month = fy_end_month + 6
                expected_year = fiscal_year - 1
                if expected_month > 12:
                    expected_month -= 12
                    expected_year = fiscal_year
                if rd_year == expected_year and abs(rd_month - expected_month) <= 1:
                    candidates.append(i)
            elif fiscal_period == "Q3":
                expected_month = fy_end_month + 9
                expected_year = fiscal_year - 1
                if expected_month > 12:
                    expected_month -= 12
                    expected_year = fiscal_year
                if rd_year == expected_year and abs(rd_month - expected_month) <= 1:
                    candidates.append(i)
        else:
            # Standard calendar-year fiscal year (AMD, Intel)
            if fiscal_period == "FY":
                if rd_year == fiscal_year and rd_month == 12:
                    candidates.append(i)
                # Some 10-Ks have report date of Dec 31 or Dec 28
                elif rd_year == fiscal_year and rd_month >= 12:
                    candidates.append(i)
            elif fiscal_period == "Q1":
                if rd_year == fiscal_year and rd_month in (3, 4):
                    candidates.append(i)
            elif fiscal_period == "Q2":
                if rd_year == fiscal_year and rd_month in (6, 7):
                    candidates.append(i)
            elif fiscal_period == "Q3":
                if rd_year == fiscal_year and rd_month in (9, 10):
                    candidates.append(i)

    if not candidates:
        # Fallback: broader matching by year and form type
        for i, form in enumerate(forms):
            if form != target_form:
                continue
            report_date = report_dates[i] if i < len(report_dates) else ""
            filing_date = filing_dates[i] if i < len(filing_dates) else ""
            if report_date:
                rd_year = int(report_date[:4])
                if fiscal_period == "FY" and form_type == "10-K":
                    # For annual filings, match by year (allow ±1 for fiscal year differences)
                    if abs(rd_year - fiscal_year) <= 1:
                        candidates.append(i)
                elif form_type == "10-Q":
                    if rd_year == fiscal_year or rd_year == fiscal_year - 1:
                        candidates.append(i)

    if not candidates:
        return None

    # Take the best match (first candidate)
    idx = candidates[0]
    accession = accessions[idx].replace("-", "")
    accession_dashed = accessions[idx]
    cik_num = cik.lstrip("0")
    primary_doc = primary_docs[idx]
    source_url = f"{config.EDGAR_ARCHIVES_BASE}/{cik_num}/{accession}/{primary_doc}"

    return {
        "accession_number": accession_dashed,
        "filing_date": filing_dates[idx],
        "primary_document": primary_doc,
        "source_url": source_url,
        "report_date": report_dates[idx] if idx < len(report_dates) else "",
    }


def download_filing_html(url: str) -> str:
    """Download the HTML content of a filing from EDGAR."""
    _rate_limit()
    resp = requests.get(url, headers=_edgar_headers(), timeout=60)
    resp.raise_for_status()
    return resp.text


# ---------------------------------------------------------------------------
# XBRL Data Extraction
# ---------------------------------------------------------------------------

def extract_xbrl_metric(facts: dict, metric_name: str, form_filter: str = "10-K",
                        fiscal_period: str = "FY") -> list[dict]:
    """
    Extract values for a financial metric from XBRL company facts.

    Returns a list of dicts:
      [{val, fy, fp, form, filed, accn, start, end, unit}, ...]
    sorted by fiscal year descending.
    """
    concept_names = config.XBRL_CONCEPT_MAP.get(metric_name, [])
    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    results = []
    for concept_idx, concept in enumerate(concept_names):
        concept_data = us_gaap.get(concept, {})
        units = concept_data.get("units", {})

        # Financial data is typically in USD
        for unit_key in ["USD", "USD/shares", "shares"]:
            entries = units.get(unit_key, [])
            for entry in entries:
                form = entry.get("form", "")
                fp = entry.get("fp", "")

                # Filter by form type and fiscal period
                if form_filter and form != form_filter:
                    continue
                if fiscal_period and fp != fiscal_period:
                    continue

                results.append({
                    "val": entry.get("val"),
                    "fy": entry.get("fy"),
                    "fp": fp,
                    "form": form,
                    "filed": entry.get("filed", ""),
                    "accn": entry.get("accn", ""),
                    "start": entry.get("start", ""),
                    "end": entry.get("end", ""),
                    "unit": unit_key,
                    "concept": concept,
                    "concept_idx": concept_idx,
                })

    # Group by (fy, fp) and select the best entry for each group
    grouped = {}
    for r in results:
        key = (r["fy"], r["fp"])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(r)

    deduped = []
    for key, group in grouped.items():
        # Stable sorting:
        # 1. Sort by end date descending
        group.sort(key=lambda x: x.get("end", ""), reverse=True)
        # 2. Sort by filed date descending
        group.sort(key=lambda x: x.get("filed", ""), reverse=True)
        # 3. Sort by concept_idx ascending (highest priority concept first)
        group.sort(key=lambda x: x["concept_idx"])

        deduped.append(group[0])

    # Sort final deduped list by fiscal year descending
    deduped.sort(key=lambda x: (x.get("fy", 0), x.get("end", "")), reverse=True)

    return deduped


def extract_all_metrics_for_company(facts: dict, ticker: str) -> dict:
    """
    Extract all key financial metrics for a company across available years.

    Returns: {metric_name: [{val, fy, fp, ...}, ...], ...}
    """
    all_metrics = {}
    for metric_name in config.XBRL_CONCEPT_MAP:
        # Get annual data
        annual = extract_xbrl_metric(facts, metric_name, form_filter="10-K", fiscal_period="FY")
        # Also get quarterly data
        quarterly = []
        for q in ["Q1", "Q2", "Q3"]:
            q_data = extract_xbrl_metric(facts, metric_name, form_filter="10-Q", fiscal_period=q)
            quarterly.extend(q_data)

        all_metrics[metric_name] = {
            "annual": annual,
            "quarterly": quarterly,
        }

    return all_metrics


def build_financial_summary(all_company_metrics: dict) -> dict:
    """
    Build a structured financial summary from extracted XBRL data.

    Input: {ticker: {metric_name: {annual: [...], quarterly: [...]}, ...}, ...}
    Output: {ticker: {year: {metric: {value, source, ...}}, ...}, ...}
    """
    summary = {}
    for ticker, metrics in all_company_metrics.items():
        summary[ticker] = {}
        for metric_name, periods in metrics.items():
            for entry in periods.get("annual", []):
                fy = entry.get("fy")
                if fy is None:
                    continue
                fy_key = f"FY{fy}"
                if fy_key not in summary[ticker]:
                    summary[ticker][fy_key] = {}
                summary[ticker][fy_key][metric_name] = {
                    "value": entry["val"],
                    "unit": entry.get("unit", "USD"),
                    "concept": entry.get("concept", ""),
                    "filed": entry.get("filed", ""),
                    "accession": entry.get("accn", ""),
                    "period_start": entry.get("start", ""),
                    "period_end": entry.get("end", ""),
                    "form": entry.get("form", "10-K"),
                }
            for entry in periods.get("quarterly", []):
                fy = entry.get("fy")
                fp = entry.get("fp", "")
                if fy is None:
                    continue
                period_key = f"FY{fy}_{fp}"
                if period_key not in summary[ticker]:
                    summary[ticker][period_key] = {}
                summary[ticker][period_key][metric_name] = {
                    "value": entry["val"],
                    "unit": entry.get("unit", "USD"),
                    "concept": entry.get("concept", ""),
                    "filed": entry.get("filed", ""),
                    "accession": entry.get("accn", ""),
                    "period_start": entry.get("start", ""),
                    "period_end": entry.get("end", ""),
                    "form": entry.get("form", "10-Q"),
                }
    return summary


# ---------------------------------------------------------------------------
# Financial Calculations (Derived Metrics)
# Each function returns a FinancialMetricResult with full traceability.
# ---------------------------------------------------------------------------

def _format_currency(val: float) -> str:
    """Format large USD values with B/M suffixes."""
    if abs(val) >= 1e9:
        return f"${val / 1e9:,.2f}B"
    elif abs(val) >= 1e6:
        return f"${val / 1e6:,.2f}M"
    elif abs(val) >= 1e3:
        return f"${val / 1e3:,.2f}K"
    return f"${val:,.2f}"


def calc_revenue_growth_yoy(rev_current: Optional[float], rev_prior: Optional[float],
                            ticker: str = "", period: str = "",
                            sources: list = None) -> FinancialMetricResult:
    """Calculate Year-over-Year revenue growth percentage."""
    if rev_current is None or rev_prior is None or rev_prior == 0:
        return FinancialMetricResult(
            metric_name="Revenue Growth (YoY)",
            value=None,
            unit="percent",
            formula="(Revenue_Current - Revenue_Prior) / Revenue_Prior × 100",
            inputs={"revenue_current": rev_current, "revenue_prior": rev_prior},
            sources=sources or [],
            ticker=ticker,
            period=period,
            notes="Insufficient data to compute revenue growth.",
        )
    growth = ((rev_current - rev_prior) / abs(rev_prior)) * 100
    return FinancialMetricResult(
        metric_name="Revenue Growth (YoY)",
        value=round(growth, 2),
        unit="percent",
        formula="(Revenue_Current - Revenue_Prior) / Revenue_Prior × 100",
        inputs={"revenue_current": rev_current, "revenue_prior": rev_prior},
        sources=sources or [],
        ticker=ticker,
        period=period,
    )


def calc_cagr(begin_value: Optional[float], end_value: Optional[float],
              years: float, ticker: str = "", period: str = "",
              sources: list = None, metric_name: str = "CAGR") -> FinancialMetricResult:
    """Calculate Compound Annual Growth Rate."""
    if (begin_value is None or end_value is None or years <= 0
            or begin_value <= 0 or end_value <= 0):
        return FinancialMetricResult(
            metric_name=metric_name,
            value=None,
            unit="percent",
            formula="(End_Value / Begin_Value)^(1/Years) - 1",
            inputs={"begin_value": begin_value, "end_value": end_value, "years": years},
            sources=sources or [],
            ticker=ticker,
            period=period,
            notes="Insufficient or invalid data to compute CAGR.",
        )
    cagr = ((end_value / begin_value) ** (1.0 / years) - 1) * 100
    return FinancialMetricResult(
        metric_name=metric_name,
        value=round(cagr, 2),
        unit="percent",
        formula="(End_Value / Begin_Value)^(1/Years) - 1",
        inputs={"begin_value": begin_value, "end_value": end_value, "years": years},
        sources=sources or [],
        ticker=ticker,
        period=period,
    )


def calc_gross_margin(revenue: Optional[float], cogs: Optional[float],
                      ticker: str = "", period: str = "",
                      sources: list = None) -> FinancialMetricResult:
    """Calculate Gross Margin = (Revenue - COGS) / Revenue × 100."""
    if revenue is None or cogs is None or revenue == 0:
        return FinancialMetricResult(
            metric_name="Gross Margin",
            value=None,
            unit="percent",
            formula="(Revenue - COGS) / Revenue × 100",
            inputs={"revenue": revenue, "cost_of_revenue": cogs},
            sources=sources or [],
            ticker=ticker,
            period=period,
            notes="Insufficient data to compute gross margin.",
        )
    margin = ((revenue - cogs) / revenue) * 100
    return FinancialMetricResult(
        metric_name="Gross Margin",
        value=round(margin, 2),
        unit="percent",
        formula="(Revenue - COGS) / Revenue × 100",
        inputs={"revenue": revenue, "cost_of_revenue": cogs},
        sources=sources or [],
        ticker=ticker,
        period=period,
    )


def calc_operating_margin(operating_income: Optional[float], revenue: Optional[float],
                          ticker: str = "", period: str = "",
                          sources: list = None) -> FinancialMetricResult:
    """Calculate Operating Margin = Operating Income / Revenue × 100."""
    if operating_income is None or revenue is None or revenue == 0:
        return FinancialMetricResult(
            metric_name="Operating Margin",
            value=None,
            unit="percent",
            formula="Operating Income / Revenue × 100",
            inputs={"operating_income": operating_income, "revenue": revenue},
            sources=sources or [],
            ticker=ticker,
            period=period,
            notes="Insufficient data to compute operating margin.",
        )
    margin = (operating_income / revenue) * 100
    return FinancialMetricResult(
        metric_name="Operating Margin",
        value=round(margin, 2),
        unit="percent",
        formula="Operating Income / Revenue × 100",
        inputs={"operating_income": operating_income, "revenue": revenue},
        sources=sources or [],
        ticker=ticker,
        period=period,
    )


def calc_net_margin(net_income: Optional[float], revenue: Optional[float],
                    ticker: str = "", period: str = "",
                    sources: list = None) -> FinancialMetricResult:
    """Calculate Net Margin = Net Income / Revenue × 100."""
    if net_income is None or revenue is None or revenue == 0:
        return FinancialMetricResult(
            metric_name="Net Margin",
            value=None,
            unit="percent",
            formula="Net Income / Revenue × 100",
            inputs={"net_income": net_income, "revenue": revenue},
            sources=sources or [],
            ticker=ticker,
            period=period,
            notes="Insufficient data to compute net margin.",
        )
    margin = (net_income / revenue) * 100
    return FinancialMetricResult(
        metric_name="Net Margin",
        value=round(margin, 2),
        unit="percent",
        formula="Net Income / Revenue × 100",
        inputs={"net_income": net_income, "revenue": revenue},
        sources=sources or [],
        ticker=ticker,
        period=period,
    )


def calc_debt_to_equity(total_debt: Optional[float], stockholders_equity: Optional[float],
                        ticker: str = "", period: str = "",
                        sources: list = None) -> FinancialMetricResult:
    """Calculate Debt-to-Equity Ratio = Total Debt / Stockholders' Equity."""
    if total_debt is None or stockholders_equity is None or stockholders_equity == 0:
        return FinancialMetricResult(
            metric_name="Debt-to-Equity Ratio",
            value=None,
            unit="ratio",
            formula="Total Debt / Stockholders' Equity",
            inputs={"total_debt": total_debt, "stockholders_equity": stockholders_equity},
            sources=sources or [],
            ticker=ticker,
            period=period,
            notes="Insufficient data to compute debt-to-equity.",
        )
    ratio = total_debt / stockholders_equity
    return FinancialMetricResult(
        metric_name="Debt-to-Equity Ratio",
        value=round(ratio, 2),
        unit="ratio",
        formula="Total Debt / Stockholders' Equity",
        inputs={"total_debt": total_debt, "stockholders_equity": stockholders_equity},
        sources=sources or [],
        ticker=ticker,
        period=period,
    )


def calc_free_cash_flow(operating_cf: Optional[float], capex: Optional[float],
                        ticker: str = "", period: str = "",
                        sources: list = None) -> FinancialMetricResult:
    """Calculate Free Cash Flow = Operating Cash Flow - Capital Expenditures."""
    if operating_cf is None or capex is None:
        return FinancialMetricResult(
            metric_name="Free Cash Flow",
            value=None,
            unit="USD",
            formula="Operating Cash Flow - Capital Expenditures",
            inputs={"operating_cash_flow": operating_cf, "capital_expenditures": capex},
            sources=sources or [],
            ticker=ticker,
            period=period,
            notes="Insufficient data to compute free cash flow.",
        )
    # capex from XBRL is typically positive (payments), so we subtract
    fcf = operating_cf - abs(capex)
    return FinancialMetricResult(
        metric_name="Free Cash Flow",
        value=round(fcf, 2),
        unit="USD",
        formula="Operating Cash Flow - Capital Expenditures",
        inputs={"operating_cash_flow": operating_cf, "capital_expenditures": capex},
        sources=sources or [],
        ticker=ticker,
        period=period,
    )


def compute_all_derived_metrics(financial_summary: dict) -> dict:
    """
    Compute all derived metrics for all companies and periods.

    Input: output of build_financial_summary()
    Output: {ticker: {period: {metric_name: FinancialMetricResult, ...}, ...}, ...}
    """
    derived = {}

    for ticker, periods in financial_summary.items():
        derived[ticker] = {}

        # Sort periods for YoY calculations
        annual_periods = sorted(
            [p for p in periods if not any(q in p for q in ["_Q1", "_Q2", "_Q3"])],
        )

        for period_key, metrics in periods.items():
            derived[ticker][period_key] = {}

            # Helper to get a metric value
            def get_val(metric_name):
                m = metrics.get(metric_name)
                return m["value"] if m else None

            def get_source(metric_name):
                m = metrics.get(metric_name)
                if m:
                    return f"[Source: {ticker} {m.get('form', '')} {period_key}, XBRL concept: {m.get('concept', '')}]"
                return ""

            rev = get_val("revenue")
            cogs = get_val("cost_of_revenue")
            op_inc = get_val("operating_income")
            net_inc = get_val("net_income")
            equity = get_val("stockholders_equity")
            lt_debt = get_val("long_term_debt")
            st_debt = get_val("short_term_debt")
            op_cf = get_val("operating_cash_flow")
            capex = get_val("capital_expenditures")

            sources = [s for s in [get_source(m) for m in metrics] if s]

            # Gross Margin
            derived[ticker][period_key]["gross_margin"] = calc_gross_margin(
                rev, cogs, ticker, period_key, sources
            )

            # Operating Margin
            derived[ticker][period_key]["operating_margin"] = calc_operating_margin(
                op_inc, rev, ticker, period_key, sources
            )

            # Net Margin
            derived[ticker][period_key]["net_margin"] = calc_net_margin(
                net_inc, rev, ticker, period_key, sources
            )

            # Debt-to-Equity (combine long-term + short-term debt)
            total_debt = None
            if lt_debt is not None:
                total_debt = lt_debt + (st_debt or 0)
            elif st_debt is not None:
                total_debt = st_debt

            derived[ticker][period_key]["debt_to_equity"] = calc_debt_to_equity(
                total_debt, equity, ticker, period_key, sources
            )

            # Free Cash Flow
            derived[ticker][period_key]["free_cash_flow"] = calc_free_cash_flow(
                op_cf, capex, ticker, period_key, sources
            )

        # YoY Revenue Growth & CAGRs (annual periods only)
        for i in range(len(annual_periods)):
            current_key = annual_periods[i]
            if current_key not in derived[ticker]:
                derived[ticker][current_key] = {}

            # 1. YoY Revenue Growth
            if i > 0:
                prior_key = annual_periods[i - 1]
                rev_current = periods.get(current_key, {}).get("revenue", {})
                rev_prior = periods.get(prior_key, {}).get("revenue", {})

                rev_c = rev_current.get("value") if isinstance(rev_current, dict) else None
                rev_p = rev_prior.get("value") if isinstance(rev_prior, dict) else None

                sources = []
                if isinstance(rev_current, dict) and rev_current.get("concept"):
                    sources.append(f"[Source: {ticker} {current_key}, XBRL: {rev_current['concept']}]")
                if isinstance(rev_prior, dict) and rev_prior.get("concept"):
                    sources.append(f"[Source: {ticker} {prior_key}, XBRL: {rev_prior['concept']}]")

                derived[ticker][current_key]["revenue_growth_yoy"] = calc_revenue_growth_yoy(
                    rev_c, rev_p, ticker, f"{prior_key}→{current_key}", sources
                )

            # 2. 3-Year Revenue CAGR
            if i >= 3:
                prior_key = annual_periods[i - 3]
                rev_current = periods.get(current_key, {}).get("revenue", {})
                rev_prior = periods.get(prior_key, {}).get("revenue", {})

                rev_c = rev_current.get("value") if isinstance(rev_current, dict) else None
                rev_p = rev_prior.get("value") if isinstance(rev_prior, dict) else None

                sources = []
                if isinstance(rev_current, dict) and rev_current.get("concept"):
                    sources.append(f"[Source: {ticker} {current_key}, XBRL: {rev_current['concept']}]")
                if isinstance(rev_prior, dict) and rev_prior.get("concept"):
                    sources.append(f"[Source: {ticker} {prior_key}, XBRL: {rev_prior['concept']}]")

                derived[ticker][current_key]["revenue_cagr_3yr"] = calc_cagr(
                    rev_p, rev_c, 3.0, ticker, f"{prior_key}→{current_key} (3-Year)", sources, metric_name="3-Year Revenue CAGR"
                )

            # 3. 5-Year Revenue CAGR
            if i >= 5:
                prior_key = annual_periods[i - 5]
                rev_current = periods.get(current_key, {}).get("revenue", {})
                rev_prior = periods.get(prior_key, {}).get("revenue", {})

                rev_c = rev_current.get("value") if isinstance(rev_current, dict) else None
                rev_p = rev_prior.get("value") if isinstance(rev_prior, dict) else None

                sources = []
                if isinstance(rev_current, dict) and rev_current.get("concept"):
                    sources.append(f"[Source: {ticker} {current_key}, XBRL: {rev_current['concept']}]")
                if isinstance(rev_prior, dict) and rev_prior.get("concept"):
                    sources.append(f"[Source: {ticker} {prior_key}, XBRL: {rev_prior['concept']}]")

                derived[ticker][current_key]["revenue_cagr_5yr"] = calc_cagr(
                    rev_p, rev_c, 5.0, ticker, f"{prior_key}→{current_key} (5-Year)", sources, metric_name="5-Year Revenue CAGR"
                )

    return derived


# ---------------------------------------------------------------------------
# HTML Parsing & Document Chunking
# ---------------------------------------------------------------------------

# Section identifiers commonly found in 10-K and 10-Q filings
SECTION_PATTERNS = {
    "MD&A": [
        r"management.s discussion and analysis",
        r"management's discussion and analysis",
        r"item\s*7[.\s]",
        r"item\s*2[.\s]",  # Item 2 in 10-Q
    ],
    "Risk Factors": [
        r"risk\s+factors",
        r"item\s*1a[.\s]",
    ],
    "Financial Statements": [
        r"financial\s+statements",
        r"consolidated\s+statements?\s+of\s+(operations|income|comprehensive)",
        r"consolidated\s+balance\s+sheet",
        r"item\s*8[.\s]",
    ],
    "Business Overview": [
        r"item\s*1[.\s].*business",
        r"business\s+overview",
        r"overview\s+of\s+business",
    ],
    "Revenue Discussion": [
        r"revenue",
        r"net\s+revenue",
    ],
}


def _identify_section(text: str) -> str:
    """Try to identify which section of a filing a text chunk belongs to."""
    text_lower = text[:500].lower()  # Check first 500 chars
    for section_name, patterns in SECTION_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text_lower):
                return section_name
    return "General"


def _clean_html_text(html_content: str) -> str:
    """Extract clean text from HTML, preserving table structure where useful."""
    soup = BeautifulSoup(html_content, "lxml")

    # Remove script and style elements
    for tag in soup(["script", "style", "meta", "link"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    # Clean up excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text


def _extract_tables_from_html(html_content: str) -> list[dict]:
    """
    Extract tables from HTML filing and return as structured text chunks.
    Each table is kept intact as a single chunk with metadata.
    """
    soup = BeautifulSoup(html_content, "lxml")
    tables = []

    for table_tag in soup.find_all("table"):
        # Convert table to text representation
        rows = []
        for tr in table_tag.find_all("tr"):
            cells = []
            for td in tr.find_all(["td", "th"]):
                cell_text = td.get_text(strip=True)
                cells.append(cell_text)
            if any(cells):  # Skip empty rows
                rows.append(" | ".join(cells))

        table_text = "\n".join(rows)

        # Skip very small tables (likely formatting artifacts)
        if len(table_text) < 50 or len(rows) < 2:
            continue

        # Check if this looks like a financial table
        financial_keywords = [
            "revenue", "income", "loss", "assets", "liabilities",
            "equity", "cash", "shares", "earnings", "margin",
            "cost", "expense", "profit", "debt", "operating",
            "total", "net", "gross",
        ]
        text_lower = table_text.lower()
        is_financial = sum(1 for kw in financial_keywords if kw in text_lower) >= 2

        if is_financial or len(rows) >= 3:
            section = _identify_section(table_text)
            tables.append({
                "text": table_text[:config.TABLE_CHUNK_MAX_SIZE],
                "section": section,
                "is_table": True,
                "row_count": len(rows),
            })

    return tables


def _extract_narrative_sections(html_content: str) -> list[dict]:
    """
    Extract narrative sections (MD&A, Risk Factors, etc.) from HTML filing.
    Returns list of {text, section} dicts.
    """
    clean_text = _clean_html_text(html_content)

    # Split into rough sections using common filing section headers
    section_splits = re.split(
        r"(?i)(ITEM\s+\d+[A-Z]?\.\s+[A-Z][A-Z\s,&\']+)",
        clean_text,
    )

    sections = []
    current_section = "General"

    for i, part in enumerate(section_splits):
        if re.match(r"(?i)ITEM\s+\d+", part.strip()):
            current_section = _identify_section(part)
            continue
        if len(part.strip()) > 100:  # Skip tiny fragments
            sections.append({
                "text": part.strip(),
                "section": current_section,
                "is_table": False,
            })

    # If no sections found, treat entire text as one section
    if not sections:
        sections.append({
            "text": clean_text,
            "section": "General",
            "is_table": False,
        })

    return sections


def chunk_filing(html_content: str, metadata: FilingMetadata) -> list[dict]:
    """
    Chunk a filing into document chunks with rich metadata.

    Strategy:
      1. Extract financial tables → keep each as one chunk (tables must stay intact)
      2. Extract narrative sections → split with RecursiveCharacterTextSplitter
      3. Attach full metadata to every chunk
    """
    chunks = []

    # 1. Extract and keep tables intact
    tables = _extract_tables_from_html(html_content)
    for i, table in enumerate(tables):
        meta = FilingMetadata(**metadata.to_dict())
        meta.section = table["section"]
        meta.is_table = True
        meta.page_hint = f"Table {i + 1}"
        chunks.append({
            "text": table["text"],
            "metadata": meta.to_dict(),
        })

    # 2. Extract narrative sections and split them
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    narrative_sections = _extract_narrative_sections(html_content)
    for section in narrative_sections:
        text_chunks = splitter.split_text(section["text"])
        for j, chunk_text in enumerate(text_chunks):
            meta = FilingMetadata(**metadata.to_dict())
            meta.section = section["section"]
            meta.is_table = False
            meta.page_hint = f"Section chunk {j + 1}"
            chunks.append({
                "text": chunk_text,
                "metadata": meta.to_dict(),
            })

    return chunks


# ---------------------------------------------------------------------------
# Conflict / Restatement Detection
# ---------------------------------------------------------------------------

def detect_conflicts(facts: dict, ticker: str) -> list[str]:
    """
    Check for potential conflicts or restatements in financial data by inspecting
    the raw XBRL facts for the same company.
    Specifically checks if the same period (fy, fp) has different values for the same concept.
    """
    warnings = []
    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    # Check all concepts mapped in config
    for canonical_name, concept_list in config.XBRL_CONCEPT_MAP.items():
        for concept in concept_list:
            concept_data = us_gaap.get(concept, {})
            units = concept_data.get("units", {})
            for unit_key, entries in units.items():
                # Group entries by (fy, fp, form) to find restatements
                period_groups = {}
                for entry in entries:
                    fy = entry.get("fy")
                    fp = entry.get("fp")
                    form = entry.get("form")
                    val = entry.get("val")
                    filed = entry.get("filed", "")

                    if fy is None or fp is None or val is None:
                        continue

                    key = (fy, fp, form)
                    if key not in period_groups:
                        period_groups[key] = []
                    period_groups[key].append(entry)

                # Check for conflicts within each (fy, fp, form) group
                for key, group_entries in period_groups.items():
                    fy, fp, form = key
                    # Get unique values
                    vals = {e["val"] for e in group_entries}
                    if len(vals) > 1:
                        # Restatement detected!
                        sorted_entries = sorted(group_entries, key=lambda x: x.get("filed", ""))
                        original_val = sorted_entries[0]["val"]
                        latest_val = sorted_entries[-1]["val"]
                        original_filed = sorted_entries[0]["filed"]
                        latest_filed = sorted_entries[-1]["filed"]

                        warning = (
                            f"Restatement detected for {ticker} {form} {fp} {fy} on concept '{concept}': "
                            f"Originally reported as {_format_currency(original_val)} (filed {original_filed}), "
                            f"restated to {_format_currency(latest_val)} in subsequent filing (filed {latest_filed})."
                        )
                        warnings.append(warning)

    # De-duplicate warnings
    warnings = list(sorted(set(warnings)))
    return warnings


def check_unit_consistency(values: list[dict]) -> Optional[str]:
    """
    Check if values across entries use consistent units.
    Returns a warning string if inconsistency detected, None otherwise.
    """
    units = set()
    for v in values:
        if v.get("unit"):
            units.add(v["unit"])
    if len(units) > 1:
        return f"Warning: Mixed units detected: {units}. Values may not be directly comparable."
    return None


# ---------------------------------------------------------------------------
# Citation Formatting
# ---------------------------------------------------------------------------

def format_source_citation(ticker: str, form_type: str, fiscal_year: int,
                           fiscal_period: str, section: str = "",
                           detail: str = "") -> str:
    """Format a standardized source citation."""
    period = f"FY{fiscal_year}" if fiscal_period == "FY" else f"FY{fiscal_year} {fiscal_period}"
    parts = [ticker, form_type, period]
    if section:
        parts.append(section)
    if detail:
        parts.append(detail)
    return f"[Source: {', '.join(parts)}]"


def format_metric_for_display(result: FinancialMetricResult) -> str:
    """Format a FinancialMetricResult for chat display with traceability."""
    lines = [f"**{result.metric_name}**: {result.formatted_value()}"]
    lines.append(f"  Formula: `{result.formula}`")

    # Show inputs
    input_parts = []
    for k, v in result.inputs.items():
        if v is not None:
            if isinstance(v, (int, float)) and abs(v) >= 1e6:
                input_parts.append(f"{k} = {_format_currency(v)}")
            else:
                input_parts.append(f"{k} = {v}")
        else:
            input_parts.append(f"{k} = N/A")
    lines.append(f"  Inputs: {', '.join(input_parts)}")

    if result.sources:
        lines.append(f"  Sources: {'; '.join(result.sources[:3])}")
    if result.notes:
        lines.append(f"  ⚠️ {result.notes}")
    return "\n".join(lines)
