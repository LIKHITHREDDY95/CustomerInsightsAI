"""
Ingestion pipeline for SEC EDGAR filings.

This script performs three jobs:
  1. Downloads XBRL company facts → structured financial data (accurate numbers)
  2. Downloads HTML 10-K/10-Q filings → narrative content for RAG
  3. Chunks narrative documents and stores them in ChromaDB with rich metadata

Usage:
    python ingest.py              # Full pipeline: download + chunk + embed
    python ingest.py --skip-download   # Skip download, re-chunk and re-embed only
    python ingest.py --xbrl-only       # Only download and cache XBRL data
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# Fix Windows console encoding for Unicode output (checkmarks, etc.)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import chromadb
# pyrefly: ignore [missing-import]
from langchain_openai import OpenAIEmbeddings

import config
import utils

# ---------------------------------------------------------------------------
# Directory setup
# ---------------------------------------------------------------------------

def ensure_directories():
    """Create all necessary data directories."""
    for d in [config.DATA_DIR, config.FILINGS_DIR, config.XBRL_DIR,
              config.FINANCIAL_DATA_DIR, config.CHROMA_PERSIST_DIR,
              config.EVAL_RESULTS_DIR]:
        os.makedirs(d, exist_ok=True)
    for ticker in config.COMPANIES:
        os.makedirs(os.path.join(config.FILINGS_DIR, ticker), exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1: Download XBRL Company Facts
# ---------------------------------------------------------------------------

def download_xbrl_facts():
    """Download and cache XBRL company facts for all companies."""
    print("\n" + "=" * 60)
    print("STEP 1: Downloading XBRL Company Facts")
    print("=" * 60)

    all_facts = {}
    for ticker, info in config.COMPANIES.items():
        cache_path = os.path.join(config.XBRL_DIR, f"{ticker}_facts.json")

        if os.path.exists(cache_path):
            print(f"  [{ticker}] Loading cached XBRL facts...")
            with open(cache_path, "r", encoding="utf-8") as f:
                all_facts[ticker] = json.load(f)
            continue

        print(f"  [{ticker}] Downloading XBRL facts from EDGAR...")
        try:
            facts = utils.get_company_facts_xbrl(info["cik"])
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(facts, f)
            all_facts[ticker] = facts
            print(f"  [{ticker}] ✓ Downloaded ({info['name']})")
        except Exception as e:
            print(f"  [{ticker}] ✗ Failed to download XBRL facts: {e}")

    return all_facts


def extract_and_save_financial_data(all_facts: dict):
    """Extract structured financial metrics from XBRL and save to JSON."""
    print("\n  Extracting structured financial data from XBRL...")

    all_company_metrics = {}
    for ticker, facts in all_facts.items():
        metrics = utils.extract_all_metrics_for_company(facts, ticker)
        all_company_metrics[ticker] = metrics

    # Build summary
    financial_summary = utils.build_financial_summary(all_company_metrics)

    # Compute derived metrics
    derived_metrics = utils.compute_all_derived_metrics(financial_summary)

    # Save raw financial summary
    summary_path = os.path.join(config.FINANCIAL_DATA_DIR, "financial_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(financial_summary, f, indent=2, default=str)
    print(f"  ✓ Saved financial summary to {summary_path}")

    # Save derived metrics (need to serialize FinancialMetricResult objects)
    derived_serializable = {}
    for ticker, periods in derived_metrics.items():
        derived_serializable[ticker] = {}
        for period, metrics in periods.items():
            derived_serializable[ticker][period] = {}
            for metric_name, result in metrics.items():
                derived_serializable[ticker][period][metric_name] = {
                    "metric_name": result.metric_name,
                    "value": result.value,
                    "unit": result.unit,
                    "formula": result.formula,
                    "inputs": result.inputs,
                    "sources": result.sources,
                    "ticker": result.ticker,
                    "period": result.period,
                    "notes": result.notes,
                    "formatted_value": result.formatted_value(),
                }

    derived_path = os.path.join(config.FINANCIAL_DATA_DIR, "derived_metrics.json")
    with open(derived_path, "w", encoding="utf-8") as f:
        json.dump(derived_serializable, f, indent=2, default=str)
    print(f"  ✓ Saved derived metrics to {derived_path}")

    # Detect and save conflicts/restatements
    conflicts = {}
    for ticker, facts in all_facts.items():
        conflicts[ticker] = utils.detect_conflicts(facts, ticker)

    conflicts_path = os.path.join(config.FINANCIAL_DATA_DIR, "conflicts.json")
    with open(conflicts_path, "w", encoding="utf-8") as f:
        json.dump(conflicts, f, indent=2, default=str)
    print(f"  ✓ Saved conflicts to {conflicts_path}")


    # Print summary of what was extracted
    print("\n  Financial Data Summary:")
    print("  " + "-" * 50)
    for ticker in sorted(financial_summary.keys()):
        periods = sorted(financial_summary[ticker].keys())
        annual = [p for p in periods if "_Q" not in p]
        quarterly = [p for p in periods if "_Q" in p]
        print(f"  {ticker}: {len(annual)} annual, {len(quarterly)} quarterly periods")
        for p in annual:
            rev = financial_summary[ticker][p].get("revenue", {}).get("value")
            if rev:
                print(f"    {p}: Revenue = {utils._format_currency(rev)}")

    return financial_summary, derived_metrics


# ---------------------------------------------------------------------------
# Step 2: Download HTML Filings
# ---------------------------------------------------------------------------

def download_html_filings():
    """Download HTML filings from SEC EDGAR."""
    print("\n" + "=" * 60)
    print("STEP 2: Downloading HTML Filings from EDGAR")
    print("=" * 60)

    filing_manifest = []  # Track what was downloaded

    for ticker, info in config.COMPANIES.items():
        targets = config.FILING_TARGETS.get(ticker, [])
        if not targets:
            print(f"  [{ticker}] No filing targets configured, skipping")
            continue

        print(f"\n  [{ticker}] {info['name']} (CIK: {info['cik']})")

        # Get submissions index
        try:
            submissions = utils.get_company_submissions(info["cik"])
        except Exception as e:
            print(f"  [{ticker}] ✗ Failed to get submissions: {e}")
            continue

        for form_type, fiscal_year, fiscal_period in targets:
            filing_id = f"{ticker}_{form_type}_{fiscal_year}_{fiscal_period}"
            html_path = os.path.join(config.FILINGS_DIR, ticker, f"{filing_id}.html")
            meta_path = os.path.join(config.FILINGS_DIR, ticker, f"{filing_id}_meta.json")

            if os.path.exists(html_path) and os.path.exists(meta_path):
                print(f"    {form_type} {fiscal_period} FY{fiscal_year}: cached ✓")
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                filing_manifest.append(meta)
                continue

            # Find the filing URL
            filing_info = utils.find_filing_url(
                submissions, form_type, fiscal_year, fiscal_period, info["cik"]
            )

            if not filing_info:
                print(f"    {form_type} {fiscal_period} FY{fiscal_year}: ✗ NOT FOUND")
                continue

            # Download the HTML
            try:
                html_content = utils.download_filing_html(filing_info["source_url"])
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(html_content)

                meta = {
                    "ticker": ticker,
                    "company_name": info["name"],
                    "form_type": form_type,
                    "fiscal_year": fiscal_year,
                    "fiscal_period": fiscal_period,
                    "filing_date": filing_info["filing_date"],
                    "accession_number": filing_info["accession_number"],
                    "source_url": filing_info["source_url"],
                    "report_date": filing_info.get("report_date", ""),
                    "html_path": html_path,
                }
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)

                filing_manifest.append(meta)
                print(f"    {form_type} {fiscal_period} FY{fiscal_year}: ✓ downloaded (filed {filing_info['filing_date']})")

            except Exception as e:
                print(f"    {form_type} {fiscal_period} FY{fiscal_year}: ✗ download failed: {e}")

    # Save manifest
    manifest_path = os.path.join(config.DATA_DIR, "filing_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(filing_manifest, f, indent=2)
    print(f"\n  ✓ Filing manifest saved ({len(filing_manifest)} filings)")

    return filing_manifest


# ---------------------------------------------------------------------------
# Step 3: Chunk and Embed into ChromaDB
# ---------------------------------------------------------------------------

def chunk_and_embed(filing_manifest: list):
    """Chunk all downloaded filings and store in ChromaDB."""
    print("\n" + "=" * 60)
    print("STEP 3: Chunking Documents and Building Vector Store")
    print("=" * 60)

    # Initialize ChromaDB
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)

    # Delete existing collection if it exists (clean rebuild)
    try:
        client.delete_collection(config.COLLECTION_NAME)
        print("  Deleted existing collection for clean rebuild")
    except Exception:
        pass

    collection = client.create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Initialize embeddings
    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )

    total_chunks = 0
    all_texts = []
    all_metadatas = []
    all_ids = []

    for filing_meta in filing_manifest:
        html_path = filing_meta.get("html_path")
        if not html_path or not os.path.exists(html_path):
            continue

        ticker = filing_meta["ticker"]
        print(f"\n  Chunking {ticker} {filing_meta['form_type']} FY{filing_meta['fiscal_year']} {filing_meta['fiscal_period']}...")

        with open(html_path, "r", encoding="utf-8", errors="replace") as f:
            html_content = f.read()

        # Create metadata object
        metadata = utils.FilingMetadata(
            ticker=ticker,
            company_name=filing_meta["company_name"],
            form_type=filing_meta["form_type"],
            fiscal_year=filing_meta["fiscal_year"],
            fiscal_period=filing_meta["fiscal_period"],
            filing_date=filing_meta["filing_date"],
            accession_number=filing_meta["accession_number"],
            source_url=filing_meta["source_url"],
        )

        # Chunk the filing
        chunks = utils.chunk_filing(html_content, metadata)

        for chunk in chunks:
            chunk_text = chunk["text"]
            chunk_meta = chunk["metadata"]

            # Generate a deterministic ID
            content_hash = hashlib.md5(
                f"{ticker}:{chunk_meta.get('section', '')}:{chunk_text[:200]}".encode()
            ).hexdigest()
            chunk_id = f"{ticker}_{filing_meta['fiscal_year']}_{filing_meta['fiscal_period']}_{content_hash[:10]}"

            # Flatten metadata for ChromaDB (it only supports str, int, float, bool)
            flat_meta = {
                "ticker": str(chunk_meta.get("ticker", "")),
                "company_name": str(chunk_meta.get("company_name", "")),
                "form_type": str(chunk_meta.get("form_type", "")),
                "fiscal_year": int(chunk_meta.get("fiscal_year", 0)),
                "fiscal_period": str(chunk_meta.get("fiscal_period", "")),
                "filing_date": str(chunk_meta.get("filing_date", "")),
                "accession_number": str(chunk_meta.get("accession_number", "")),
                "source_url": str(chunk_meta.get("source_url", "")),
                "section": str(chunk_meta.get("section", "")),
                "is_table": bool(chunk_meta.get("is_table", False)),
                "page_hint": str(chunk_meta.get("page_hint", "")),
            }

            all_texts.append(chunk_text)
            all_metadatas.append(flat_meta)
            all_ids.append(chunk_id)

        print(f"    → {len(chunks)} chunks extracted")
        total_chunks += len(chunks)

    if not all_texts:
        print("\n  ⚠️  No chunks to embed! Check if filings were downloaded.")
        return 0

    # Embed in batches
    print(f"\n  Embedding {total_chunks} chunks (batch size 100)...")
    batch_size = 100
    for i in range(0, len(all_texts), batch_size):
        batch_texts = all_texts[i:i + batch_size]
        batch_metas = all_metadatas[i:i + batch_size]
        batch_ids = all_ids[i:i + batch_size]

        # Get embeddings
        try:
            batch_embeddings = embeddings.embed_documents(batch_texts)
        except Exception as e:
            print(f"  ✗ Embedding batch {i // batch_size + 1} failed: {e}")
            continue

        # Add to ChromaDB
        collection.add(
            documents=batch_texts,
            embeddings=batch_embeddings,
            metadatas=batch_metas,
            ids=batch_ids,
        )
        print(f"    Batch {i // batch_size + 1}/{(len(all_texts) - 1) // batch_size + 1} embedded ✓")

    print(f"\n  ✓ Vector store built: {total_chunks} total chunks in ChromaDB")
    print(f"    Collection: {config.COLLECTION_NAME}")
    print(f"    Persist dir: {config.CHROMA_PERSIST_DIR}")

    return total_chunks


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ingest SEC EDGAR filings for analysis")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip downloading, only re-chunk and re-embed")
    parser.add_argument("--xbrl-only", action="store_true",
                        help="Only download and process XBRL data")
    args = parser.parse_args()

    print("=" * 60)
    print("Comparative Financial Analysis Dashboard — Data Ingestion")
    print(f"Companies: {', '.join(config.COMPANIES.keys())}")
    print("=" * 60)

    ensure_directories()

    # Step 1: XBRL data (always run — it's fast and gives us structured numbers)
    # No API key needed for this step — SEC EDGAR is free and public.
    all_facts = download_xbrl_facts()
    financial_summary, derived_metrics = extract_and_save_financial_data(all_facts)

    if args.xbrl_only:
        print("\n✓ XBRL-only mode complete.")
        return

    # Step 2: Download HTML filings (does not require OpenAI API key)
    if args.skip_download:
        # Load existing manifest
        manifest_path = os.path.join(config.DATA_DIR, "filing_manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                filing_manifest = json.load(f)
            print(f"\n  Loaded existing manifest: {len(filing_manifest)} filings")
        else:
            print("  ✗ No manifest found. Run without --skip-download first.")
            sys.exit(1)
    else:
        filing_manifest = download_html_filings()

    # Step 3: Chunk and embed (requires OpenAI API key for embeddings)
    if not config.OPENAI_API_KEY:
        print("\n" + "=" * 60)
        print("INGESTION PARTIALLY COMPLETE")
        print("=" * 60)
        print(f"  Companies: {len(config.COMPANIES)}")
        print(f"  Filings downloaded: {len(filing_manifest)}")
        print("  ⚠️  To build the Vector Store and enable the Analyst Chat tab,")
        print("     please configure OPENAI_API_KEY in .env and run ingest.py again.")
        return

    total_chunks = chunk_and_embed(filing_manifest)

    # Final summary
    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"  Companies: {len(config.COMPANIES)}")
    print(f"  Filings downloaded: {len(filing_manifest)}")
    print(f"  Document chunks: {total_chunks}")
    print(f"  Vector store: {config.CHROMA_PERSIST_DIR}")
    print(f"  Financial data: {config.FINANCIAL_DATA_DIR}")
    print(f"\nNext: run `streamlit run app.py` to launch the dashboard")


if __name__ == "__main__":
    main()
