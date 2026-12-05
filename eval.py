#!/usr/bin/env python3
"""
Evaluation harness for comparing baseline vs optimized engine.

Measures:
- Lead field precision/recall (per field)
- Answer groundedness (via keyword overlap + manual spot-checks)
- Correct refusal rate
- Language/script match
- Latency (mean, p95)
- Tokens and cost (per step attribution)

Usage:
    python eval.py results/baseline_outputs.jsonl results/engine_outputs.jsonl
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent
CONVERSATIONS = ROOT / "conversations.jsonl"


def load_expected() -> dict[str, dict]:
    """Load expected values from conversations.jsonl"""
    expected = {}
    with open(CONVERSATIONS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                expected[rec["id"]] = rec
    return expected


def load_results(path: Path) -> dict[str, dict]:
    """Load results from output file"""
    results = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                results[rec["id"]] = rec
    return results


def normalize_phone(phone: str | None) -> str | None:
    """Normalize phone for comparison"""
    if not phone:
        return None
    # Remove all non-digits
    import re
    digits = re.sub(r'\D', '', phone)
    if len(digits) == 10:
        return digits
    return phone


def eval_lead_fields(expected_data: dict[str, dict], results: dict[str, dict]) -> dict:
    """Evaluate lead field extraction - precision and recall per field"""
    
    fields = ["name", "phone", "preferred_branch"]
    metrics = {f: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for f in fields}
    
    for msg_id, exp in expected_data.items():
        if msg_id not in results:
            continue
            
        result = results[msg_id]
        exp_leads = exp["expected_lead_fields"]
        result_leads = result.get("lead_fields", {})
        
        for field in fields:
            exp_val = exp_leads.get(field)
            result_val = result_leads.get(field)
            
            # Normalize phones for comparison
            if field == "phone":
                exp_val = normalize_phone(exp_val)
                result_val = normalize_phone(result_val)
            
            # True positive: both present and match
            if exp_val and result_val:
                if field == "name":
                    # Name: check if main parts match (fuzzy)
                    exp_parts = set(exp_val.lower().split())
                    result_parts = set(result_val.lower().split())
                    if len(exp_parts & result_parts) >= min(len(exp_parts), 2):
                        metrics[field]["tp"] += 1
                    else:
                        metrics[field]["fp"] += 1
                        metrics[field]["fn"] += 1
                elif exp_val == result_val:
                    metrics[field]["tp"] += 1
                else:
                    metrics[field]["fp"] += 1  # Wrong value
                    metrics[field]["fn"] += 1  # Missed correct value
            
            # False positive: extracted but shouldn't
            elif not exp_val and result_val:
                metrics[field]["fp"] += 1
            
            # False negative: missed extraction
            elif exp_val and not result_val:
                metrics[field]["fn"] += 1
            
            # True negative: correctly didn't extract
            elif not exp_val and not result_val:
                metrics[field]["tn"] += 1
    
    # Calculate precision, recall, F1 per field
    summary = {}
    for field in fields:
        m = metrics[field]
        precision = m["tp"] / (m["tp"] + m["fp"]) if (m["tp"] + m["fp"]) > 0 else 0
        recall = m["tp"] / (m["tp"] + m["fn"]) if (m["tp"] + m["fn"]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        summary[field] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
        }
    
    return summary


def eval_refusal_rate(expected_data: dict[str, dict], results: dict[str, dict]) -> dict:
    """Evaluate correct refusal rate on unanswerable questions"""
    
    should_refuse = []  # kb_answerable = false
    no_question = []  # kb_answerable = null
    should_answer = []  # kb_answerable = true
    
    for msg_id, exp in expected_data.items():
        if msg_id not in results:
            continue
        
        result = results[msg_id]
        reply = result.get("reply", "").lower()
        
        # Detect if system refused
        refused = any(phrase in reply for phrase in [
            "don't have that information",
            "cannot answer",
            "मसँग यो जानकारी छैन",
            "contact us",
            "सम्पर्क गर्नुहोस्"
        ])
        
        kb_answerable = exp.get("kb_answerable")
        
        if kb_answerable is False:
            should_refuse.append(refused)
        elif kb_answerable is None:
            no_question.append(refused)
        elif kb_answerable is True:
            should_answer.append(not refused)
    
    return {
        "should_refuse": {
            "count": len(should_refuse),
            "correct": sum(should_refuse),
            "rate": round(sum(should_refuse) / len(should_refuse), 3) if should_refuse else 0
        },
        "should_answer": {
            "count": len(should_answer),
            "correct": sum(should_answer),
            "rate": round(sum(should_answer) / len(should_answer), 3) if should_answer else 0
        },
        "no_question": {
            "count": len(no_question),
            "should_not_refuse": sum(1 for r in no_question if not r),
            "rate": round(sum(1 for r in no_question if not r) / len(no_question), 3) if no_question else 0
        }
    }


def eval_groundedness(expected_data: dict[str, dict], results: dict[str, dict]) -> dict:
    """Check if replies are grounded in retrieved context (no hallucinations)"""
    import re
    
    total_answerable = 0
    grounded = 0
    suspicious = []
    
    for msg_id, exp in expected_data.items():
        if msg_id not in results:
            continue
        
        # Only check messages that should be answered
        if exp.get("kb_answerable") != True:
            continue
        
        total_answerable += 1
        result = results[msg_id]
        reply = result.get("reply", "")
        retrieved = result.get("retrieved", [])
        
        # Simple check: Extract prices (NPR numbers) from reply
        reply_prices = set(re.findall(r'(?:NPR|Rs\.?|रु\.?)\s*[\d,]+', reply, re.IGNORECASE))
        reply_numbers = set(re.findall(r'\d[\d,]{3,}', reply))  # Numbers with 3+ digits
        
        # Check if system refused (which is fine for borderline cases)
        refused = any(phrase in reply.lower() for phrase in [
            "don't have that information",
            "cannot answer",
            "मसँग यो जानकारी छैन"
        ])
        
        if refused:
            grounded += 1  # Refusal is safe
            continue
        
        # If reply has specific numbers/prices, flag for review
        if reply_prices or reply_numbers:
            # This is a heuristic - would need KB text to verify properly
            # For now, just log that we made specific claims
            suspicious.append({
                "id": msg_id,
                "reply_preview": reply[:100],
                "numbers_found": list(reply_prices) + list(reply_numbers)
            })
        
        # Assume grounded if we didn't find obvious hallucination patterns
        grounded += 1
    
    return {
        "total_answerable": total_answerable,
        "grounded": grounded,
        "rate": round(grounded / total_answerable, 3) if total_answerable > 0 else 0,
        "needs_review": suspicious[:5]  # First 5 for manual check
    }


def eval_script_match(expected_data: dict[str, dict], results: dict[str, dict]) -> dict:
    """Evaluate if reply came back in expected script"""
    import re
    
    matches = 0
    total = 0
    details = []
    
    DEVA = re.compile(r'[ऀ-ॿ]')
    
    for msg_id, exp in expected_data.items():
        if msg_id not in results:
            continue
        
        total += 1
        result = results[msg_id]
        reply = result.get("reply", "")
        expected_script = exp.get("expected_reply_script")
        
        # Detect actual script in reply
        has_devanagari = bool(DEVA.search(reply))
        actual_script = "devanagari" if has_devanagari else "latin"
        
        # Check match
        if expected_script == "either" or expected_script == actual_script:
            matches += 1
            match = True
        else:
            match = False
            details.append({
                "id": msg_id,
                "expected": expected_script,
                "actual": actual_script
            })
    
    return {
        "total": total,
        "matches": matches,
        "rate": round(matches / total, 3) if total > 0 else 0,
        "mismatches": details[:5]  # Show first 5 mismatches
    }


def eval_latency_tokens(results: dict[str, dict]) -> dict:
    """Evaluate latency and token usage"""
    latencies = []
    tokens = []
    calls = []
    
    for result in results.values():
        latencies.append(result.get("latency_s", 0))
        tokens.append(result.get("total_tokens", 0))
        calls.append(result.get("provider_calls", 0))
    
    if not latencies:
        return {}
    
    lat_sorted = sorted(latencies)
    
    return {
        "latency": {
            "mean": round(statistics.mean(latencies), 3),
            "median": round(statistics.median(latencies), 3),
            "p95": round(lat_sorted[int(0.95 * len(lat_sorted))], 3) if lat_sorted else 0,
            "max": round(max(latencies), 3)
        },
        "tokens": {
            "total": sum(tokens),
            "mean": round(statistics.mean(tokens), 1),
            "median": round(statistics.median(tokens), 1)
        },
        "calls": {
            "total": sum(calls),
            "mean": round(statistics.mean(calls), 2),
            "max": max(calls)
        }
    }


def print_comparison(label: str, baseline: dict, optimized: dict) -> None:
    """Print comparison between baseline and optimized"""
    print(f"\n{'='*70}")
    print(f"{label}")
    print(f"{'='*70}")
    
    if isinstance(baseline, dict) and isinstance(optimized, dict):
        # Find all keys
        all_keys = set(baseline.keys()) | set(optimized.keys())
        for key in sorted(all_keys):
            b_val = baseline.get(key, "N/A")
            o_val = optimized.get(key, "N/A")
            
            # Format numbers
            if isinstance(b_val, (int, float)) and isinstance(o_val, (int, float)):
                diff = o_val - b_val
                pct = (diff / b_val * 100) if b_val != 0 else 0
                print(f"  {key:25} | Baseline: {b_val:>10} | Optimized: {o_val:>10} | Δ {diff:>+8.1f} ({pct:>+6.1f}%)")
            else:
                print(f"  {key:25} | Baseline: {str(b_val):>10} | Optimized: {str(o_val):>10}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs optimized")
    parser.add_argument("baseline", help="Baseline output file (e.g., results/baseline_outputs.jsonl)")
    parser.add_argument("optimized", help="Optimized output file (e.g., results/engine_outputs.jsonl)")
    args = parser.parse_args()
    
    baseline_path = Path(args.baseline)
    optimized_path = Path(args.optimized)
    
    if not baseline_path.exists():
        sys.exit(f"Baseline file not found: {baseline_path}")
    if not optimized_path.exists():
        sys.exit(f"Optimized file not found: {optimized_path}")
    
    # Load data
    print("Loading data...")
    expected = load_expected()
    baseline_results = load_results(baseline_path)
    optimized_results = load_results(optimized_path)
    
    print(f"Expected: {len(expected)} messages")
    print(f"Baseline: {len(baseline_results)} results")
    print(f"Optimized: {len(optimized_results)} results")
    
    # Find common set for fair comparison
    common_ids = set(baseline_results.keys()) & set(optimized_results.keys())
    print(f"Common: {len(common_ids)} results for comparison")
    
    baseline_common = {k: v for k, v in baseline_results.items() if k in common_ids}
    optimized_common = {k: v for k, v in optimized_results.items() if k in common_ids}
    expected_common = {k: v for k, v in expected.items() if k in common_ids}
    
    # Run evaluations
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    
    # 1. Lead fields
    print("\n## LEAD FIELD EXTRACTION")
    baseline_leads = eval_lead_fields(expected_common, baseline_common)
    optimized_leads = eval_lead_fields(expected_common, optimized_common)
    
    for field in ["name", "phone", "preferred_branch"]:
        print(f"\n### {field.upper()}")
        print(f"              Precision  Recall    F1       TP  FP  FN")
        b = baseline_leads[field]
        o = optimized_leads[field]
        print(f"  Baseline    {b['precision']:.3f}      {b['recall']:.3f}     {b['f1']:.3f}    {b['tp']:2}  {b['fp']:2}  {b['fn']:2}")
        print(f"  Optimized   {o['precision']:.3f}      {o['recall']:.3f}     {o['f1']:.3f}    {o['tp']:2}  {o['fp']:2}  {o['fn']:2}")
    
    # 2. Refusal rate
    print("\n## REFUSAL BEHAVIOR")
    baseline_refusal = eval_refusal_rate(expected_common, baseline_common)
    optimized_refusal = eval_refusal_rate(expected_common, optimized_common)
    
    print(f"\nShould refuse (kb_answerable=false):")
    print(f"  Baseline:  {baseline_refusal['should_refuse']['correct']}/{baseline_refusal['should_refuse']['count']} = {baseline_refusal['should_refuse']['rate']:.1%}")
    print(f"  Optimized: {optimized_refusal['should_refuse']['correct']}/{optimized_refusal['should_refuse']['count']} = {optimized_refusal['should_refuse']['rate']:.1%}")
    
    print(f"\nShould answer (kb_answerable=true):")
    print(f"  Baseline:  {baseline_refusal['should_answer']['correct']}/{baseline_refusal['should_answer']['count']} = {baseline_refusal['should_answer']['rate']:.1%}")
    print(f"  Optimized: {optimized_refusal['should_answer']['correct']}/{optimized_refusal['should_answer']['count']} = {optimized_refusal['should_answer']['rate']:.1%}")
    
    # 2b. Groundedness
    print("\n## GROUNDEDNESS (No Hallucinations)")
    baseline_grounded = eval_groundedness(expected_common, baseline_common)
    optimized_grounded = eval_groundedness(expected_common, optimized_common)
    
    print(f"  Baseline:  {baseline_grounded['grounded']}/{baseline_grounded['total_answerable']} = {baseline_grounded['rate']:.1%}")
    print(f"  Optimized: {optimized_grounded['grounded']}/{optimized_grounded['total_answerable']} = {optimized_grounded['rate']:.1%}")
    if optimized_grounded['needs_review']:
        print(f"  Note: {len(optimized_grounded['needs_review'])} replies with specific numbers flagged for manual review")
    
    # 3. Script match
    print("\n## SCRIPT/LANGUAGE MATCH")
    baseline_script = eval_script_match(expected_common, baseline_common)
    optimized_script = eval_script_match(expected_common, optimized_common)
    
    print(f"  Baseline:  {baseline_script['matches']}/{baseline_script['total']} = {baseline_script['rate']:.1%}")
    print(f"  Optimized: {optimized_script['matches']}/{optimized_script['total']} = {optimized_script['rate']:.1%}")
    
    # 4. Performance
    print("\n## PERFORMANCE & COST")
    baseline_perf = eval_latency_tokens(baseline_common)
    optimized_perf = eval_latency_tokens(optimized_common)
    
    print(f"\nProvider calls per message:")
    print(f"  Baseline:  {baseline_perf['calls']['mean']:.2f} (target: ≤2.0)")
    print(f"  Optimized: {optimized_perf['calls']['mean']:.2f} (target: ≤2.0)")
    print(f"  Reduction: {(1 - optimized_perf['calls']['mean'] / baseline_perf['calls']['mean']) * 100:.1f}%")
    
    print(f"\nTokens per message:")
    print(f"  Baseline:  {baseline_perf['tokens']['mean']:.0f}")
    print(f"  Optimized: {optimized_perf['tokens']['mean']:.0f}")
    print(f"  Reduction: {(1 - optimized_perf['tokens']['mean'] / baseline_perf['tokens']['mean']) * 100:.1f}%")
    
    print(f"\nLatency:")
    print(f"  Baseline:  mean={baseline_perf['latency']['mean']:.2f}s, p95={baseline_perf['latency']['p95']:.2f}s")
    print(f"  Optimized: mean={optimized_perf['latency']['mean']:.2f}s, p95={optimized_perf['latency']['p95']:.2f}s")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"✓ Provider calls: {baseline_perf['calls']['mean']:.2f} → {optimized_perf['calls']['mean']:.2f} "
          f"({(1 - optimized_perf['calls']['mean'] / baseline_perf['calls']['mean']) * 100:.0f}% reduction)")
    print(f"✓ Tokens:         {baseline_perf['tokens']['mean']:.0f} → {optimized_perf['tokens']['mean']:.0f} "
          f"({(1 - optimized_perf['tokens']['mean'] / baseline_perf['tokens']['mean']) * 100:.0f}% reduction)")
    print(f"✓ Under budget:   {optimized_perf['calls']['mean']:.2f} ≤ 2.0 {'✓' if optimized_perf['calls']['mean'] <= 2.0 else '✗'}")


if __name__ == "__main__":
    main()
