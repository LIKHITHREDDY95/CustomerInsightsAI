"""
Streamlit dashboard for Comparative Financial Analysis.

Two main sections:
  1. 📊 Dashboard — pre-computed comparative charts (revenue, margins, leverage, FCF)
  2. 💬 Analyst Chat — RAG-powered Q&A with source citations

Design note: The dashboard tab shows pre-computed metrics from XBRL data,
ensuring accuracy. The chat tab uses the full agentic RAG pipeline for
analytical questions, with explicit source citations and conflict warnings.
"""

import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Semiconductor Financial Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Dark-themed header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: #e0e0e0;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        color: #a0a0c0;
        font-size: 0.95rem;
    }

    /* Metric cards */
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card h3 {
        margin: 0;
        font-size: 0.85rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-card .value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1a1a2e;
        margin: 0.3rem 0;
    }

    /* Chat styling */
    .citation-box {
        background: #f0f7ff;
        border-left: 3px solid #3b82f6;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.85rem;
        color: #1e40af;
    }
    .conflict-box {
        background: #fff7ed;
        border-left: 3px solid #f59e0b;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.85rem;
        color: #92400e;
    }
    .refuse-box {
        background: #fef2f2;
        border-left: 3px solid #ef4444;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 6px 6px 0;
    }

    /* Status indicator */
    .status-ok { color: #22c55e; }
    .status-warn { color: #f59e0b; }
    .status-err { color: #ef4444; }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_financial_summary():
    """Load pre-computed financial summary from XBRL data."""
    path = os.path.join(config.FINANCIAL_DATA_DIR, "financial_summary.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_derived_metrics():
    """Load pre-computed derived metrics."""
    path = os.path.join(config.FINANCIAL_DATA_DIR, "derived_metrics.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_filing_manifest():
    """Load filing manifest for display."""
    path = os.path.join(config.DATA_DIR, "filing_manifest.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_conflicts():
    """Load pre-computed conflicts and restatements."""
    path = os.path.join(config.FINANCIAL_DATA_DIR, "conflicts.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def check_data_status() -> dict:
    """Check if all required data is available."""
    status = {
        "financial_data": os.path.exists(
            os.path.join(config.FINANCIAL_DATA_DIR, "financial_summary.json")
        ),
        "derived_metrics": os.path.exists(
            os.path.join(config.FINANCIAL_DATA_DIR, "derived_metrics.json")
        ),
        "vector_store": os.path.exists(config.CHROMA_PERSIST_DIR)
            and len(os.listdir(config.CHROMA_PERSIST_DIR)) > 0,
        "filings": os.path.exists(
            os.path.join(config.DATA_DIR, "filing_manifest.json")
        ),
        "openai_api_key": bool(config.OPENAI_API_KEY),
    }
    status["ready"] = all(status.values())
    return status


# ---------------------------------------------------------------------------
# Helper: Build DataFrames for charts
# ---------------------------------------------------------------------------

def build_revenue_df(financial_summary: dict) -> pd.DataFrame:
    """Build a DataFrame of annual revenue for charting."""
    rows = []
    for ticker, periods in financial_summary.items():
        for period_key, metrics in periods.items():
            if "_Q" in period_key:
                continue  # Skip quarterly for this chart
            rev = metrics.get("revenue", {})
            if rev and rev.get("value") is not None:
                fy = period_key.replace("FY", "")
                rows.append({
                    "Company": ticker,
                    "Fiscal Year": f"FY{fy}",
                    "FY_num": int(fy),
                    "Revenue ($B)": rev["value"] / 1e9,
                    "Source": f"{ticker} {rev.get('form', '10-K')} {period_key}",
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Company", "FY_num"])
    return df


def build_margin_df(derived_metrics: dict) -> pd.DataFrame:
    """Build a DataFrame of margins for charting."""
    rows = []
    for ticker, periods in derived_metrics.items():
        for period_key, metrics in periods.items():
            if "_Q" in period_key:
                continue
            fy = period_key.replace("FY", "")
            try:
                fy_num = int(fy)
            except ValueError:
                continue

            for metric_key in ["gross_margin", "operating_margin", "net_margin"]:
                m = metrics.get(metric_key, {})
                if m and m.get("value") is not None:
                    rows.append({
                        "Company": ticker,
                        "Fiscal Year": f"FY{fy}",
                        "FY_num": fy_num,
                        "Metric": m.get("metric_name", metric_key),
                        "Value (%)": m["value"],
                    })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Company", "FY_num"])
    return df


def build_leverage_df(derived_metrics: dict) -> pd.DataFrame:
    """Build a DataFrame of debt-to-equity for charting."""
    rows = []
    for ticker, periods in derived_metrics.items():
        for period_key, metrics in periods.items():
            if "_Q" in period_key:
                continue
            fy = period_key.replace("FY", "")
            try:
                fy_num = int(fy)
            except ValueError:
                continue
            m = metrics.get("debt_to_equity", {})
            if m and m.get("value") is not None:
                rows.append({
                    "Company": ticker,
                    "Fiscal Year": f"FY{fy}",
                    "FY_num": fy_num,
                    "Debt-to-Equity": m["value"],
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Company", "FY_num"])
    return df


def build_fcf_df(derived_metrics: dict) -> pd.DataFrame:
    """Build a DataFrame of Free Cash Flow for charting."""
    rows = []
    for ticker, periods in derived_metrics.items():
        for period_key, metrics in periods.items():
            if "_Q" in period_key:
                continue
            fy = period_key.replace("FY", "")
            try:
                fy_num = int(fy)
            except ValueError:
                continue
            m = metrics.get("free_cash_flow", {})
            if m and m.get("value") is not None:
                rows.append({
                    "Company": ticker,
                    "Fiscal Year": f"FY{fy}",
                    "FY_num": fy_num,
                    "Free Cash Flow ($B)": m["value"] / 1e9,
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Company", "FY_num"])
    return df


def build_growth_df(derived_metrics: dict) -> pd.DataFrame:
    """Build a DataFrame of YoY revenue growth for charting."""
    rows = []
    for ticker, periods in derived_metrics.items():
        for period_key, metrics in periods.items():
            if "_Q" in period_key:
                continue
            m = metrics.get("revenue_growth_yoy", {})
            if m and m.get("value") is not None:
                fy = period_key.replace("FY", "")
                try:
                    fy_num = int(fy)
                except ValueError:
                    continue
                rows.append({
                    "Company": ticker,
                    "Fiscal Year": f"FY{fy}",
                    "FY_num": fy_num,
                    "Revenue Growth (%)": m["value"],
                    "Period": m.get("period", ""),
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Company", "FY_num"])
    return df


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    """Render the sidebar with data status and filing browser."""
    with st.sidebar:
        st.markdown("### 🏢 Companies")
        for ticker, info in config.COMPANIES.items():
            st.markdown(f"**{ticker}** — {info['name']}")

        st.markdown("---")
        st.markdown("### 📋 Data Status")
        status = check_data_status()

        for key, label in [
            ("financial_data", "Financial Data (XBRL)"),
            ("derived_metrics", "Derived Metrics"),
            ("vector_store", "Vector Store (RAG)"),
            ("filings", "Filing Manifest"),
            ("openai_api_key", "OpenAI API Key (.env)"),
        ]:
            icon = "✅" if status[key] else "❌"
            st.markdown(f"{icon} {label}")

        if not status["ready"]:
            if not status["openai_api_key"]:
                st.warning("⚠️ OpenAI API key is missing. Set `OPENAI_API_KEY` in a `.env` file to build the Vector Store and enable the Analyst Chat tab.")
            else:
                st.warning("Run `python ingest.py` first to download data and build the vector store.")

        st.markdown("---")
        st.markdown("### 📁 Filed Documents")
        manifest = load_filing_manifest()
        if manifest:
            for filing in manifest:
                ticker = filing.get("ticker", "")
                form = filing.get("form_type", "")
                fy = filing.get("fiscal_year", "")
                fp = filing.get("fiscal_period", "")
                date = filing.get("filing_date", "")
                url = filing.get("source_url", "")
                label = f"{ticker} {form} FY{fy} {fp}"
                st.markdown(f"📄 [{label}]({url})  \n  <small>Filed: {date}</small>",
                           unsafe_allow_html=True)
        else:
            st.info("No filings downloaded yet.")

        st.markdown("---")
        st.markdown(
            "<small>Data source: SEC EDGAR<br>"
            "Built with LangGraph + ChromaDB</small>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Dashboard Tab
# ---------------------------------------------------------------------------

def render_dashboard():
    """Render the comparative dashboard with charts."""
    financial_summary = load_financial_summary()
    derived_metrics = load_derived_metrics()

    if not financial_summary:
        st.warning("No financial data available. Run `python ingest.py` first.")
        return

    # --- Key Metrics Summary Cards ---
    st.markdown("### Key Metrics (Latest Annual Filing)")

    # Get latest annual data for each company
    latest_data = {}
    for ticker, periods in financial_summary.items():
        annual_periods = sorted(
            [p for p in periods.keys() if "_Q" not in p],
            reverse=True,
        )
        if annual_periods:
            latest_data[ticker] = {
                "period": annual_periods[0],
                "data": periods[annual_periods[0]],
            }

    if latest_data:
        cols = st.columns(len(latest_data))
        for col, (ticker, info) in zip(cols, latest_data.items()):
            with col:
                period = info["period"]
                data = info["data"]
                rev = data.get("revenue", {}).get("value")
                ni = data.get("net_income", {}).get("value")

                st.markdown(f"#### {ticker}")
                st.markdown(f"*{period}*")

                if rev is not None:
                    st.metric("Revenue", f"${rev / 1e9:.1f}B")
                if ni is not None:
                    color = "normal" if ni >= 0 else "inverse"
                    st.metric("Net Income", f"${ni / 1e9:.1f}B")

                # Derived metrics
                dm = derived_metrics.get(ticker, {}).get(period, {})
                gm = dm.get("gross_margin", {}).get("value")
                om = dm.get("operating_margin", {}).get("value")
                if gm is not None:
                    st.metric("Gross Margin", f"{gm:.1f}%")
                if om is not None:
                    st.metric("Operating Margin", f"{om:.1f}%")

    st.markdown("---")

    # --- Programmatic Conflicts/Revisions ---
    conflicts = load_conflicts()
    if conflicts:
        with st.expander("⚠️ Programmatically Detected Restatements & Revisions", expanded=False):
            st.warning("The system programmatically scanned the SEC XBRL Company Facts database and detected the following metrics that were subsequently restated or revised in later filings:")
            cols = st.columns(3)
            for col, ticker in zip(cols, ["NVDA", "AMD", "INTC"]):
                with col:
                    st.markdown(f"**{ticker} Revisions ({len(conflicts.get(ticker, []))} instances)**")
                    ticker_conflicts = conflicts.get(ticker, [])
                    if ticker_conflicts:
                        for conflict in ticker_conflicts[:8]:
                            st.markdown(f"- <small>{conflict}</small>", unsafe_allow_html=True)
                        if len(ticker_conflicts) > 8:
                            st.markdown(f"*... and {len(ticker_conflicts) - 8} more historical revisions.*")
                    else:
                        st.write("No revisions detected.")

    st.markdown("---")

    # --- Charts ---
    chart_cols = st.columns(2)

    # 1. Revenue Comparison
    with chart_cols[0]:
        st.markdown("### Revenue Comparison")
        rev_df = build_revenue_df(financial_summary)
        if not rev_df.empty:
            # Filter to recent years for readability
            recent = rev_df[rev_df["FY_num"] >= 2020]
            if recent.empty:
                recent = rev_df
            fig = px.bar(
                recent,
                x="Fiscal Year",
                y="Revenue ($B)",
                color="Company",
                barmode="group",
                color_discrete_map={"NVDA": "#76B900", "AMD": "#ED1C24", "INTC": "#0071C5"},
                hover_data=["Source"],
            )
            fig.update_layout(
                xaxis_title="",
                yaxis_title="Revenue ($ Billions)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No revenue data available.")

    # 2. Revenue Growth YoY
    with chart_cols[1]:
        st.markdown("### Revenue Growth (YoY)")
        growth_df = build_growth_df(derived_metrics)
        if not growth_df.empty:
            recent = growth_df[growth_df["FY_num"] >= 2020]
            if recent.empty:
                recent = growth_df
            fig = px.bar(
                recent,
                x="Fiscal Year",
                y="Revenue Growth (%)",
                color="Company",
                barmode="group",
                color_discrete_map={"NVDA": "#76B900", "AMD": "#ED1C24", "INTC": "#0071C5"},
            )
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig.update_layout(
                xaxis_title="",
                yaxis_title="Growth (%)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No growth data available.")

    chart_cols2 = st.columns(2)

    # 3. Margin Trends
    with chart_cols2[0]:
        st.markdown("### Margin Trends")
        margin_df = build_margin_df(derived_metrics)
        if not margin_df.empty:
            recent = margin_df[margin_df["FY_num"] >= 2020]
            if recent.empty:
                recent = margin_df

            # Create faceted chart by metric type
            fig = px.line(
                recent,
                x="Fiscal Year",
                y="Value (%)",
                color="Company",
                facet_row="Metric",
                color_discrete_map={"NVDA": "#76B900", "AMD": "#ED1C24", "INTC": "#0071C5"},
                markers=True,
            )
            fig.update_layout(
                height=600,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            fig.update_yaxes(matches=None)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No margin data available.")

    # 4. Leverage (Debt-to-Equity)
    with chart_cols2[1]:
        st.markdown("### Leverage (Debt-to-Equity)")
        lev_df = build_leverage_df(derived_metrics)
        if not lev_df.empty:
            recent = lev_df[lev_df["FY_num"] >= 2020]
            if recent.empty:
                recent = lev_df
            fig = px.bar(
                recent,
                x="Fiscal Year",
                y="Debt-to-Equity",
                color="Company",
                barmode="group",
                color_discrete_map={"NVDA": "#76B900", "AMD": "#ED1C24", "INTC": "#0071C5"},
            )
            fig.update_layout(
                xaxis_title="",
                yaxis_title="Debt / Equity Ratio",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No leverage data available.")

        # Free Cash Flow
        st.markdown("### Free Cash Flow")
        fcf_df = build_fcf_df(derived_metrics)
        if not fcf_df.empty:
            recent = fcf_df[fcf_df["FY_num"] >= 2020]
            if recent.empty:
                recent = fcf_df
            fig = px.bar(
                recent,
                x="Fiscal Year",
                y="Free Cash Flow ($B)",
                color="Company",
                barmode="group",
                color_discrete_map={"NVDA": "#76B900", "AMD": "#ED1C24", "INTC": "#0071C5"},
            )
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig.update_layout(
                xaxis_title="",
                yaxis_title="FCF ($ Billions)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No FCF data available.")

    # --- Detailed Metrics Table ---
    st.markdown("---")
    st.markdown("### 📋 Detailed Financial Metrics")

    with st.expander("View all extracted metrics with sources", expanded=False):
        for ticker in ["NVDA", "AMD", "INTC"]:
            if ticker not in financial_summary:
                continue
            st.markdown(f"#### {ticker} — {config.COMPANIES[ticker]['name']}")

            rows = []
            for period_key in sorted(financial_summary[ticker].keys()):
                if "_Q" in period_key:
                    continue
                for metric_name, data in financial_summary[ticker][period_key].items():
                    val = data.get("value")
                    if val is not None:
                        if abs(val) >= 1e6:
                            formatted = f"${val / 1e9:.2f}B" if abs(val) >= 1e9 else f"${val / 1e6:.1f}M"
                        else:
                            formatted = f"{val:,.0f}"
                        rows.append({
                            "Period": period_key,
                            "Metric": metric_name.replace("_", " ").title(),
                            "Value": formatted,
                            "Raw Value": val,
                            "XBRL Concept": data.get("concept", ""),
                            "Filed": data.get("filed", ""),
                        })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # --- Derived Metrics Table ---
    with st.expander("View derived metrics (calculated from XBRL data)", expanded=False):
        for ticker in ["NVDA", "AMD", "INTC"]:
            if ticker not in derived_metrics:
                continue
            st.markdown(f"#### {ticker}")
            rows = []
            for period_key in sorted(derived_metrics[ticker].keys()):
                if "_Q" in period_key:
                    continue
                for metric_name, data in derived_metrics[ticker][period_key].items():
                    if data.get("value") is not None:
                        rows.append({
                            "Period": period_key,
                            "Metric": data.get("metric_name", metric_name),
                            "Value": data.get("formatted_value", ""),
                            "Formula": data.get("formula", ""),
                            "Notes": data.get("notes", ""),
                        })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Chat Tab
# ---------------------------------------------------------------------------

def render_chat():
    """Render the analyst chat interface."""
    st.markdown("### 💬 Ask a Financial Analysis Question")

    st.info(
        "Ask questions about NVIDIA, AMD, and Intel financials. "
        "The system will search SEC filings, compute derived metrics, "
        "and cite sources. Try:\n"
        "- *What was NVIDIA's revenue in FY2025?*\n"
        "- *Compare gross margins across all three companies*\n"
        "- *Why did Intel's operating margin decline?*\n"
        "- *What is AMD's debt-to-equity ratio?*\n"
        "- *What was Tesla's revenue?* (tests unanswerable detection)"
    )

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)
            if msg.get("citations"):
                st.markdown(
                    '<div class="citation-box">📎 Sources: '
                    + "; ".join(msg["citations"])
                    + "</div>",
                    unsafe_allow_html=True,
                )
            if msg.get("conflicts"):
                for conflict in msg["conflicts"]:
                    st.markdown(
                        f'<div class="conflict-box">⚠️ {conflict}</div>',
                        unsafe_allow_html=True,
                    )

    # Chat input
    if prompt := st.chat_input("Ask about semiconductor company financials..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing filings..."):
                try:
                    import agent
                    result = agent.run_query(
                        prompt,
                        chat_history=[
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages[-6:]  # Last 3 exchanges
                        ],
                    )
                    response = result["response"]
                    citations = result.get("citations", [])
                    conflicts = result.get("conflicts", [])
                    verification = result.get("verification", "")

                    st.markdown(response)

                    if citations:
                        st.markdown(
                            '<div class="citation-box">📎 Sources: '
                            + "; ".join(citations)
                            + "</div>",
                            unsafe_allow_html=True,
                        )

                    if conflicts:
                        for conflict in conflicts:
                            st.markdown(
                                f'<div class="conflict-box">⚠️ {conflict}</div>',
                                unsafe_allow_html=True,
                            )

                    if verification == "unanswerable":
                        st.markdown(
                            '<div class="refuse-box">🚫 This question was flagged as '
                            "unanswerable based on available data.</div>",
                            unsafe_allow_html=True,
                        )

                    # Show retrieval stats in expander
                    with st.expander("🔍 Query Details"):
                        st.markdown(f"**Intent:** {result.get('intent', 'N/A')}")
                        st.markdown(f"**Documents Retrieved:** {result.get('docs_retrieved', 0)}")
                        st.markdown(f"**Verification:** {verification}")

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response,
                        "citations": citations,
                        "conflicts": conflicts,
                    })

                except Exception as e:
                    error_msg = f"Error processing query: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"❌ {error_msg}",
                    })


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

def main():
    # Header
    st.markdown(
        '<div class="main-header">'
        "<h1>📊 Semiconductor Financial Analysis Dashboard</h1>"
        "<p>Comparative analysis of NVIDIA, AMD, and Intel — powered by SEC EDGAR filings + RAG</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Sidebar
    render_sidebar()

    # Main tabs
    tab_dashboard, tab_chat = st.tabs(["📊 Dashboard", "💬 Analyst Chat"])

    with tab_dashboard:
        render_dashboard()

    with tab_chat:
        render_chat()


if __name__ == "__main__":
    main()
