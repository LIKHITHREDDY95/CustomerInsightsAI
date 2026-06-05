"""
Configuration constants for the Comparative Financial Analysis Dashboard.

Design note: We use a dual-source approach:
  1. SEC EDGAR XBRL API for structured financial data (accurate numbers)
  2. SEC EDGAR HTML filings for narrative content (MD&A, Risk Factors)
This avoids unreliable PDF/HTML table parsing for numbers while preserving
rich narrative context for RAG.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# API Keys
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ---------------------------------------------------------------------------
# Company Definitions
# ---------------------------------------------------------------------------
COMPANIES = {
    "NVDA": {
        "name": "NVIDIA Corporation",
        "cik": "0001045810",
        "sector": "Semiconductors",
        "fiscal_year_end_month": 1,  # January — FY2025 ends Jan 2025
        "description": "GPU and AI computing platform leader",
    },
    "AMD": {
        "name": "Advanced Micro Devices, Inc.",
        "cik": "0000002488",
        "sector": "Semiconductors",
        "fiscal_year_end_month": 12,  # December — standard calendar year
        "description": "CPU, GPU, FPGA, and adaptive computing",
    },
    "INTC": {
        "name": "Intel Corporation",
        "cik": "0000050863",
        "sector": "Semiconductors",
        "fiscal_year_end_month": 12,  # December (last Saturday)
        "description": "Semiconductor design, manufacturing, and foundry",
    },
}

# ---------------------------------------------------------------------------
# SEC EDGAR Configuration
# ---------------------------------------------------------------------------
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_XBRL_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
EDGAR_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
EDGAR_USER_AGENT = "CustomerInsightsAI research@customerinsightsai.com"
EDGAR_RATE_LIMIT_DELAY = 0.12  # SEC asks for ≤10 req/s

# ---------------------------------------------------------------------------
# Filing Targets
# Each entry: (form_type, fiscal_year, fiscal_period)
# fiscal_period: "FY" for annual, "Q1"/"Q2"/"Q3" for quarterly
# ---------------------------------------------------------------------------
FILING_TARGETS = {
    "NVDA": [
        ("10-K", 2024, "FY"),
        ("10-K", 2025, "FY"),
        ("10-Q", 2025, "Q1"),
        ("10-Q", 2025, "Q2"),
        ("10-Q", 2025, "Q3"),
    ],
    "AMD": [
        ("10-K", 2023, "FY"),
        ("10-K", 2024, "FY"),
        ("10-Q", 2024, "Q1"),
        ("10-Q", 2024, "Q2"),
        ("10-Q", 2024, "Q3"),
    ],
    "INTC": [
        ("10-K", 2023, "FY"),
        ("10-K", 2024, "FY"),
        ("10-Q", 2024, "Q1"),
        ("10-Q", 2024, "Q2"),
        ("10-Q", 2024, "Q3"),
    ],
}

# ---------------------------------------------------------------------------
# XBRL Concept Mapping
# Maps our canonical metric names to possible US-GAAP XBRL tag names.
# Companies use different tags; we try each in order.
# ---------------------------------------------------------------------------
XBRL_CONCEPT_MAP = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "Revenue",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "cost_of_revenue": [
        "CostOfGoodsAndServicesSold",
        "CostOfRevenue",
        "CostOfGoodsSold",
        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
    ],
    "gross_profit": [
        "GrossProfit",
    ],
    "operating_income": [
        "OperatingIncomeLoss",
    ],
    "net_income": [
        "NetIncomeLoss",
    ],
    "total_assets": [
        "Assets",
    ],
    "total_liabilities": [
        "Liabilities",
    ],
    "stockholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "long_term_debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebt",
    ],
    "short_term_debt": [
        "ShortTermBorrowings",
        "DebtCurrent",
        "LongTermDebtCurrent",
    ],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
    ],
    "capital_expenditures": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
    "research_and_development": [
        "ResearchAndDevelopmentExpense",
    ],
    "total_debt": [
        "LongTermDebtAndCapitalLeaseObligations",
        "DebtAndCapitalLeaseObligations",
    ],
}

# ---------------------------------------------------------------------------
# ChromaDB Configuration
# ---------------------------------------------------------------------------
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "financial_filings"

# ---------------------------------------------------------------------------
# Chunking Configuration
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
TABLE_CHUNK_MAX_SIZE = 4000  # Tables can be larger

# ---------------------------------------------------------------------------
# Embedding Configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

# ---------------------------------------------------------------------------
# LLM Configuration
# ---------------------------------------------------------------------------
LLM_MODEL = "gpt-4o-mini"          # Cost-effective for rewriting, verification
LLM_MODEL_ANALYSIS = "gpt-4o"      # Higher capability for complex analysis
LLM_TEMPERATURE = 0.0              # Deterministic for financial data

# ---------------------------------------------------------------------------
# Retrieval Configuration
# ---------------------------------------------------------------------------
TOP_K_RESULTS = 10
REWRITE_QUERY_COUNT = 3  # Number of sub-queries to generate

# ---------------------------------------------------------------------------
# Data Directories
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FILINGS_DIR = os.path.join(DATA_DIR, "filings")
XBRL_DIR = os.path.join(DATA_DIR, "xbrl")
FINANCIAL_DATA_DIR = os.path.join(os.path.dirname(__file__), "financial_data")
EVAL_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "eval_results")
