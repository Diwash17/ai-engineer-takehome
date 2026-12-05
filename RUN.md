# Quick Start Guide

## Setup

1. **Install dependencies:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. **Configure API key:**
```bash
cp .env.example .env
# Edit .env and add your API key
```

Current `.env` is configured for Groq API (free tier):
- Provider: Groq (OpenAI-compatible)
- Model: `openai/gpt-oss-120b`
- Base URL: `https://api.groq.com/openai/v1`

## Running the Engines

### Optimized Engine (Recommended)
```bash
# Test with mock mode (no API key needed)
python engine.py --mock --limit 5

# Run with real API
python engine.py --limit 10        # First 10 messages
python engine.py                   # All 60 messages
```

### Baseline (For Comparison)
```bash
python baseline.py --mock --limit 5
python baseline.py --limit 10
```

## Evaluation

Compare baseline vs optimized:
```bash
python eval.py results/baseline_outputs.jsonl results/engine_outputs.jsonl
```

This outputs:
- Lead field precision/recall per field
- Refusal behavior accuracy
- Script/language match rate
- Performance metrics (calls, tokens, latency)
- Side-by-side comparison

## Results Location

All output files go to `results/`:
- `baseline_outputs.jsonl` - Baseline engine results
- `engine_outputs.jsonl` - Optimized engine results

## Key Files

- `engine.py` - Optimized implementation (1 call/message)
- `baseline.py` - Original implementation (4-5 calls/message)
- `eval.py` - Evaluation harness
- `NOTES.md` - Design decisions and analysis (READ THIS FIRST)
- `conversations.jsonl` - 60 test messages
- `kb/` - Knowledge base documents (25 files)
- `business_profile.json` - Configuration

## Expected Performance

**Optimized Engine:**
- Average: 1.00 provider calls per message
- Tokens: ~1,350 per message
- Latency: ~8s mean (depends on API speed)

**Baseline:**
- Average: 3.91 provider calls per message  
- Tokens: ~3,700 per message
- Latency: ~25s mean

**Improvement: 74% fewer calls, 63% fewer tokens**

## Troubleshooting

**"No provider key found" error:**
- Make sure `.env` file exists and contains `OPENAI_API_KEY=your_key`
- Run `source .venv/bin/activate` to activate virtual environment

**API timeout or slow responses:**
- Groq free tier can be slow during peak times
- Use `--limit` to test with fewer messages first
- Use `--mock` mode to test logic without API calls

**Different API provider:**
Edit `.env`:
```bash
# For OpenAI
PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# For Anthropic
PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-5-5
```

## Questions?

See `NOTES.md` for detailed design decisions and analysis.
