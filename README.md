# Comparative Financial Analysis Dashboard
## US Semiconductor Companies: NVIDIA, AMD, Intel

A Streamlit-powered financial analysis dashboard that ingests SEC EDGAR filings, computes derived financial metrics, and answers analytical questions using an agentic RAG (Retrieval-Augmented Generation) pipeline with full source traceability.

---

## Quick Start

### Prerequisites
- Python 3.11+
- OpenAI API key ([get one here](https://platform.openai.com/api-keys))

### Setup

```bash
# 1. Clone and enter the project directory
cd CustomerInsightsAI

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API key
copy .env.example .env
# Edit .env and add your OpenAI API key

# 5. Run ingestion (downloads filings + builds vector store)
python ingest.py

# 6. Launch the dashboard
streamlit run app.py

# 7. (Optional) Run evaluation
python eval.py
```

---

## Architecture

### Dual-Source Data Strategy

The system uses **two complementary data sources** from SEC EDGAR:

| Source | Purpose | Why |
|--------|---------|-----|
| **XBRL Company Facts API** | Structured financial data (revenue, income, assets, etc.) | Clean, machine-readable numbers — no parsing errors |
| **HTML Filing Documents** | Narrative content (MD&A, Risk Factors, business discussion) | Rich context for RAG-based analytical questions |

This hybrid approach avoids the unreliability of PDF/HTML table parsing for financial figures while preserving narrative context for qualitative analysis.

### System Flow

```
SEC EDGAR ──→ ingest.py ──→ ChromaDB (narrative chunks)
    │                   └──→ financial_data/ (structured XBRL metrics)
    │
    └──→ agent.py (LangGraph) ──→ app.py (Streamlit)
              │
              ├── query_rewriter: Break user query into focused sub-queries
              ├── retriever: Search ChromaDB with metadata filters
              ├── verifier: Check if retrieved docs contain needed data
              ├── analyzer: Extract figures + compute derived metrics
              ├── mda_linker: Connect quant changes to management commentary
              ├── response_formatter: Format answer with citations
              └── refuse_node: Explicit refusal when data is missing
```

### File Layout

| File | Purpose |
|------|---------|
| `config.py` | All configuration: companies, EDGAR endpoints, XBRL mappings, LLM settings |
| `utils.py` | Financial calculations, EDGAR API helpers, HTML parsing, chunking |
| `ingest.py` | Download filings, extract XBRL data, chunk and embed into ChromaDB |
| `agent.py` | LangGraph state graph with 7 nodes for agentic RAG |
| `app.py` | Streamlit dashboard (charts + chat) |
| `eval.py` | Evaluation framework with 15 labeled questions |
| `requirements.txt` | Python dependencies |

---

## Companies & Filings

### Target Companies

| Ticker | Company | CIK | Fiscal Year End |
|--------|---------|-----|-----------------|
| NVDA | NVIDIA Corporation | 1045810 | January (FY2025 ≈ calendar 2024) |
| AMD | Advanced Micro Devices | 2488 | December (standard calendar) |
| INTC | Intel Corporation | 50863 | December |

**Important:** NVIDIA's fiscal year ends in January. NVIDIA's FY2025 covers roughly the same period as AMD/Intel's FY2024 (calendar year 2024).

### Target Filings (15 total)

| Company | Filing | Period | Source |
|---------|--------|--------|--------|
| NVDA | 10-K | FY2024 | [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001045810&type=10-K) |
| NVDA | 10-K | FY2025 | SEC EDGAR |
| NVDA | 10-Q | FY2025 Q1-Q3 | SEC EDGAR |
| AMD | 10-K | FY2023 | [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000002488&type=10-K) |
| AMD | 10-K | FY2024 | SEC EDGAR |
| AMD | 10-Q | FY2024 Q1-Q3 | SEC EDGAR |
| INTC | 10-K | FY2023 | [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000050863&type=10-K) |
| INTC | 10-K | FY2024 | SEC EDGAR |
| INTC | 10-Q | FY2024 Q1-Q3 | SEC EDGAR |

All filings are publicly available on SEC EDGAR. The XBRL structured data is fetched from:
- `https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json`

Filing documents are fetched from:
- `https://data.sec.gov/submissions/CIK{cik}.json` (index)
- `https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}` (content)

---

## Design Choices & Tradeoffs

### 1. XBRL for Numbers, HTML for Narrative
**Why:** Financial table parsing from HTML/PDF is notoriously fragile. XBRL provides machine-readable, structured financial facts directly from SEC. This eliminates table parsing errors for key metrics while keeping narrative content for qualitative RAG.

**Tradeoff:** XBRL concept names vary between companies (e.g., `Revenues` vs `RevenueFromContractWithCustomerExcludingAssessedTax`). We handle this with a priority-ordered mapping in `config.py`.

### 2. Python for Financial Calculations, Not LLM
**Why:** LLMs are unreliable at arithmetic. All derived metrics (margins, growth, leverage, FCF) are computed in Python with explicit formulas. The LLM's role is to extract/identify the right figures; Python does the math.

**Tradeoff:** This limits flexibility for ad-hoc calculations but dramatically increases accuracy and traceability.

### 3. LangGraph with Verification Loop
**Why:** Single-shot RAG is insufficient for financial analysis. The verification node catches cases where retrieved documents don't actually contain needed data, preventing confabulation. The retry mechanism gives a second chance before declaring unanswerable.

**Tradeoff:** Each query involves 4-6 LLM calls (rewriter, verifier, analyzer, MDA linker, formatter), increasing latency and cost. We mitigate cost by using `gpt-4o-mini` for cheaper nodes and `gpt-4o` only for analysis.

### 4. Explicit Refusal Over Guessing
**Why:** For financial data, a confident wrong answer is worse than "I don't know." The system explicitly refuses when data is missing, listing what's available.

### 5. Fiscal Year Alignment Awareness
**Why:** NVIDIA's January fiscal year end means FY2025 overlaps with AMD/Intel's FY2024. The system is configured to handle this, but users should be aware of approximate rather than exact alignment for cross-company comparisons.

---

## Derived Metrics

All computed from XBRL data with explicit formulas:

| Metric | Formula | Inputs |
|--------|---------|--------|
| Revenue Growth (YoY) | `(Rev_current - Rev_prior) / Rev_prior × 100` | Revenue from two consecutive years |
| CAGR (3-Year / 5-Year) | `(End_Value / Begin_Value)^(1/Years) - 1 × 100` | Revenue from begin and end years, number of years |
| Gross Margin | `(Revenue - COGS) / Revenue × 100` | Revenue, Cost of Goods Sold |
| Operating Margin | `Operating Income / Revenue × 100` | Operating Income, Revenue |
| Net Margin | `Net Income / Revenue × 100` | Net Income, Revenue |
| Debt-to-Equity | `Total Debt / Stockholders' Equity` | Long-term + Short-term Debt, Equity |
| Free Cash Flow | `Operating CF - CapEx` | Operating Cash Flow, Capital Expenditures |

---

## Evaluation

Run `python eval.py` to evaluate the system against 15 labeled questions. See `eval_results/eval_report.md` for the full report.

### Question Categories
- **Factual** (3): Specific numbers from filings
- **Derived Metric** (3): Computed metrics with formula traceability
- **Comparative** (2): Cross-company comparisons
- **Trend** (1): Multi-year analysis
- **Narrative** (1): Management discussion / risk factors
- **Unanswerable** (4): Questions the system must refuse
- **Conflict Detection** (1): Identifying data discrepancies

### Metrics Measured
- **Answer Correctness:** LLM-as-judge comparison against gold answers
- **Citation Accuracy:** Are sources cited and real?
- **Hallucination Rate:** For unanswerable questions, does the system refuse or fabricate?

---

## Cost Considerations

- **Embeddings:** ~$0.01 for 15 filings (text-embedding-3-small)
- **Per query:** ~$0.01-0.05 (mostly gpt-4o-mini, gpt-4o for analysis only)
- **Full eval run:** ~$0.50-1.00 (15 questions × ~5 LLM calls each + judge)
- **EDGAR API:** Free (public data, no API key required)

---

## Limitations

1. **Fiscal year misalignment:** NVIDIA vs AMD/Intel comparisons are approximate due to January vs December FY end.
2. **XBRL coverage:** Not all financial line items have consistent XBRL tags across companies.
3. **No real-time data:** System uses filed reports only, not market data.
4. **Chunking granularity:** Very long MD&A sections may lose context across chunks.
5. **Evaluation is LLM-judged:** Evaluation scores are approximate; manual verification recommended for critical assessments.
