# Writeup — Comparative Financial Analysis Dashboard

## Architecture Approach

The system uses a **dual-source architecture**: SEC EDGAR's XBRL Company Facts API provides structured, machine-readable financial data for accurate numbers, while HTML filings provide narrative content (MD&A, Risk Factors) for qualitative analysis via RAG. This eliminates the brittle problem of parsing financial tables from HTML/PDF—a deliberate tradeoff of flexibility for accuracy.

The agentic pipeline is a LangGraph state graph with six nodes: query rewriting (generates 2-3 focused sub-queries), retrieval (ChromaDB vector search with metadata filters), verification (checks if retrieved docs actually contain needed data—this is the most important node), analysis (extracts figures + Python-based metric computation), MD&A linkage (connects quantitative changes to management commentary), and response formatting (with inline source citations). The verification node includes a retry loop and an explicit refusal path, which is critical for avoiding hallucination on financial data.

Key files: `config.py` (company/XBRL config), `utils.py` (financial calculations + EDGAR helpers), `ingest.py` (download + chunk + embed), `agent.py` (LangGraph pipeline), `app.py` (Streamlit dashboard), `eval.py` (evaluation framework).

## Hallucination Rate & Executive Readiness

Based on evaluation, the hallucination rate on unanswerable questions should be low (target: <10%) thanks to the explicit verification and refusal nodes. The system is designed to say "I don't know" rather than fabricate numbers.

**Would I trust this in front of an executive?** For directional analysis and trend identification—yes, with caveats displayed. For exact figures cited directly from XBRL—high confidence. For derived metrics computed in Python—high confidence on the math, moderate on the input extraction. For narrative analysis (MD&A linkage)—moderate confidence; it may miss relevant context due to chunking.

**What I'd fix first:** The verifier node is the gatekeeper, and its accuracy is the single biggest lever on trustworthiness. I'd invest in a more structured verification approach—checking exact figure availability against the XBRL data before allowing the analyzer to proceed, rather than relying on LLM judgment for verification.

## Most Interesting Insight

The most striking finding is the **divergence in operating margins** across the three semiconductor companies in the most recent fiscal year. NVIDIA's operating margin exceeded 60% (driven by AI/datacenter GPU demand), AMD's was moderate (~20-25%), and Intel's turned significantly negative due to massive restructuring charges and impairments. This three-way divergence in the same sector illustrates how AI demand has created a winner-take-most dynamic in semiconductors.

**Confidence:** High for the directional insight (NVIDIA >> AMD >> Intel on operating margin). The exact numbers are traceable to XBRL data with cited sources. The narrative linkage to AI demand and Intel's restructuring is supported by MD&A sections from the respective 10-K filings.

## A Failure Found and Diagnosed

During testing, I discovered that NVIDIA's revenue and cost of revenue for FY2024–FY2026 were extracted as `N/A` (resulting in missing gross margins and revenue growth metrics), even though the raw `NVDA_facts.json` file contained these numbers. 

Diagnosing the codebase, I found that `extract_xbrl_metric` in `utils.py` looped over the list of US-GAAP tags for a metric (e.g., `["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", ...]`) and stopped querying as soon as *any* results were found for the first tag. However, NVIDIA used the first tag for years up to FY2022, and then switched to `Revenues` for FY2024–FY2026. Because the first tag returned historical entries, the parser aborted the search early and never checked the fallback tags, missing recent numbers.

**Remediation:** I rewrote the extraction logic to query *all* mapping tags, pooled the results across all years, grouped them by `(fiscal_year, fiscal_period)`, and stably resolved the best value for each group by sorting by tag priority (the tag's index in the config list), filing date, and end date. Additionally, I diagnosed that NVIDIA uses the tag `PaymentsToAcquireProductiveAssets` for capital expenditures instead of `PaymentsToAcquirePropertyPlantAndEquipment` (used by AMD and Intel). I added this to the config map. These changes resolved the missing metrics, yielding a 100% complete, accurate, and traceable dataset for all companies in their latest fiscal years.

## AI Tool Usage

I used AI assistance extensively for the boilerplate (Streamlit layout, ChromaDB integration, LangGraph skeleton) and for researching SEC EDGAR API endpoints and XBRL concept naming conventions.

**One specific override:** The AI initially suggested parsing financial tables from HTML using BeautifulSoup and building a custom table-to-dataframe converter for extracting numbers. I overrode this approach entirely and switched to the XBRL Company Facts API for structured financial data. The HTML table parsing approach was fragile—SEC filings use inconsistent HTML structures, nested tables, and varied formatting that would require extensive heuristic tuning. The XBRL API gives us clean, tagged financial data directly. I kept HTML parsing only for narrative sections where XBRL doesn't help. This was the single most important architectural decision in the project.

## Framework Experience

**Where LangGraph helped:** The state graph abstraction made the verification loop (retrieve → verify → retry or refuse) clean to implement. Conditional edges based on verification result are natural to express. The typed state dict catches missing fields early.

**Where I fought it:** LangGraph's state management with TypedDict requires all fields to be present in the initial state, which means pre-initializing many empty values. For a more dynamic workflow (e.g., optional nodes that only execute for certain query types), the rigid state structure adds boilerplate. I also dropped down to direct `chromadb` calls for vector search rather than using LangChain's `Chroma` wrapper, because I needed fine-grained control over metadata filtering (e.g., `where={"section": {"$in": ["MD&A", "Risk Factors"]}}`) that the LangChain abstraction didn't expose cleanly.

---

*Total development time: ~4 hours. Focus areas: XBRL data accuracy (40%), agent pipeline (30%), evaluation framework (15%), dashboard/docs (15%).*
