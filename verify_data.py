"""Quick data verification script."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

fs = json.load(open("financial_data/financial_summary.json"))
dm = json.load(open("financial_data/derived_metrics.json"))

print("=" * 60)
print("NVIDIA FY2025 raw metrics:")
print("=" * 60)
nvda_fy25 = fs.get("NVDA", {}).get("FY2025", {})
for k, v in sorted(nvda_fy25.items()):
    val = v.get("value")
    concept = v.get("concept", "")
    if val and abs(val) >= 1e6:
        print(f"  {k}: ${val/1e9:.2f}B  (concept: {concept})")
    elif val:
        print(f"  {k}: {val:,.0f}  (concept: {concept})")

print()
print("=" * 60)
print("Latest derived metrics per company:")
print("=" * 60)

for ticker in ["NVDA", "AMD", "INTC"]:
    # Find latest annual period
    periods = sorted([p for p in dm.get(ticker, {}).keys() if "_Q" not in p], reverse=True)
    if not periods:
        print(f"\n{ticker}: No data")
        continue
    latest = periods[0]
    print(f"\n{ticker} ({latest}):")
    for metric_name, data in sorted(dm[ticker][latest].items()):
        val = data.get("formatted_value", "N/A")
        formula = data.get("formula", "")
        notes = data.get("notes", "")
        print(f"  {data.get('metric_name', metric_name)}: {val}")
        if notes:
            print(f"    ⚠️ {notes}")
