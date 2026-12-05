#!/usr/bin/env python3
"""
Optimized reply engine for Pulse Fitness Nepal support bot.

Target: ≤2.0 provider calls per message on average, with better quality than baseline.

Key optimizations:
1. Lead extraction: regex + rule-based patterns (no LLM)
2. Script detection: Unicode ranges + romanized word list (no LLM)
3. Translation: deleted - tell model target script in prompt
4. Shortening: deleted - use max_tokens and limit in prompt
5. Retrieval: structure-aware chunks, normalized scoring, threshold-based refusal
6. Reply: single grounded call with minimal history (1-2 turns)

Usage:
    python engine.py --mock                 # test without API
    python engine.py --limit 5              # first 5 messages
    python engine.py                        # full run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
KB_DIR = ROOT / "kb"
CONVERSATIONS = ROOT / "conversations.jsonl"
BUSINESS_PROFILE = ROOT / "business_profile.json"

OPENAI_MODEL = "openai/gpt-oss-120b"
ANTHROPIC_MODEL = "claude-sonnet-5-5"

MAX_REPLY_CHARS = 300
RETRIEVAL_THRESHOLD = 0.5  # Minimum normalized score to answer vs refuse
TOP_K = 5


# --------------------------------------------------------------------------
# Provider
# --------------------------------------------------------------------------

@dataclass
class TokenUsage:
    """Detailed token tracking per step"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    step_name: str = ""
    
    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class CallStats:
    """Track all calls and their token usage"""
    calls: list[TokenUsage] = field(default_factory=list)
    
    def add(self, step_name: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.calls.append(TokenUsage(prompt_tokens, completion_tokens, step_name))
    
    @property
    def total_calls(self) -> int:
        return len(self.calls)
    
    @property
    def total_tokens(self) -> int:
        return sum(c.total for c in self.calls)
    
    def summary(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "by_step": {
                c.step_name: {
                    "prompt": c.prompt_tokens,
                    "completion": c.completion_tokens,
                    "total": c.total
                }
                for c in self.calls
            }
        }


class Provider:
    def __init__(self, mock: bool = False) -> None:
        self.mock = mock
        self.name = "mock"
        self.model = "mock"
        if mock:
            return

        requested = os.environ.get("PROVIDER", "").strip().lower()
        has_openai = bool(os.environ.get("OPENAI_API_KEY"))
        has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))

        if requested == "openai" or (not requested and has_openai):
            if not has_openai:
                sys.exit("PROVIDER=openai but OPENAI_API_KEY is not set.")
            from openai import OpenAI

            self.name = "openai"
            self.model = os.environ.get("OPENAI_MODEL", OPENAI_MODEL)
            base_url = os.environ.get("OPENAI_BASE_URL")
            if base_url:
                self._client = OpenAI(base_url=base_url)
            else:
                self._client = OpenAI()
        elif requested == "anthropic" or (not requested and has_anthropic):
            if not has_anthropic:
                sys.exit("PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
            import anthropic

            self.name = "anthropic"
            self.model = os.environ.get("ANTHROPIC_MODEL", ANTHROPIC_MODEL)
            self._client = anthropic.Anthropic()
        else:
            sys.exit(
                "No provider key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY, "
                "or run with --mock."
            )

    def complete(self, prompt: str, stats: CallStats, step_name: str, 
                 temperature: float = 0.7, max_tokens: int = 350) -> str:
        if self.mock:
            prompt_est = _approx_tokens(prompt)
            completion_est = 40
            stats.add(step_name, prompt_est, completion_est)
            return _mock_reply(prompt)

        if self.name == "openai":
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
            completion_tokens = resp.usage.completion_tokens if resp.usage else 0
            stats.add(step_name, prompt_tokens, completion_tokens)
            return (resp.choices[0].message.content or "").strip()

        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        stats.add(step_name, resp.usage.input_tokens, resp.usage.output_tokens)
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def _mock_reply(prompt: str) -> str:
    if _DEVANAGARI.search(prompt):
        return "[नक्कली जवाफ] यो एक नमूना हो।"
    return "[mock reply] This is a placeholder answer for testing."


# --------------------------------------------------------------------------
# Lead extraction - regex and rule-based (NO LLM)
# --------------------------------------------------------------------------

@dataclass
class Contact:
    name: str | None = None
    phone: str | None = None
    preferred_branch: str | None = None


# Business numbers to exclude (from business_profile.json)
BUSINESS_NUMBERS = {"01-4512300", "9801122334", "014512300", "0014512300"}

# Devanagari digit mapping
DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# English word-to-digit mapping for Nepali numbers
NEPALI_NUMBER_WORDS = {
    "zero": "0", "शून्य": "0",
    "ek": "1", "एक": "1", "one": "1",
    "dui": "2", "दुई": "2", "two": "2",
    "tin": "3", "तीन": "3", "three": "3",
    "char": "4", "चार": "4", "four": "4",
    "panch": "5", "पाँच": "5", "paanch": "5", "five": "5",
    "chha": "6", "छ": "6", "six": "6",
    "sat": "7", "सात": "7", "seven": "7",
    "aath": "8", "आठ": "8", "eight": "8",
    "nau": "9", "नौ": "9", "nine": "9",
}


def normalize_phone(text: str) -> str | None:
    """Extract and normalize phone number to 10 ASCII digits"""
    # Convert Devanagari digits to ASCII
    text = text.translate(DEVA_DIGITS)
    
    # Remove common separators but keep the digits
    cleaned = re.sub(r'[\s\-\.\(\)\+]+', '', text)
    
    # Try to extract 10-digit number starting with 97 or 98 (mobile)
    mobile_match = re.search(r'(97|98)\d{8}', cleaned)
    if mobile_match:
        number = mobile_match.group(0)
        # Check it's not a business number
        if number not in BUSINESS_NUMBERS and number not in {"9801122334"}:
            return number
    
    # Try to extract from original text with separators preserved initially
    # Pattern like 98-41-23-45-67 or 984 123 4567
    separated = re.sub(r'[^\d\s\-]', '', text.translate(DEVA_DIGITS))
    digits_only = re.sub(r'[\s\-]', '', separated)
    
    # Check for 10 digit numbers
    if len(digits_only) == 10 and digits_only[0:2] in ('97', '98'):
        if digits_only not in BUSINESS_NUMBERS and digits_only not in {"9801122334"}:
            return digits_only
    
    # Try landline: 01 followed by 7 digits
    landline_match = re.search(r'01\d{7}', cleaned)
    if landline_match:
        number = landline_match.group(0)
        if number not in BUSINESS_NUMBERS and "014512300" not in number:
            return number
    
    return None


def extract_name(text: str) -> str | None:
    """Extract name using rule-based patterns"""
    # Pattern: "My name is X" or "I'm X" or "this is X"
    patterns = [
        r'(?:my name is|name is|i am|i\'m|this is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})(?:\s+and|,|\.|\s|$)',
        r'(?:म|मेरो नाम)\s+([^\s]+(?:\s+[^\s]+)*?)\s+(?:हो|हुँ)',  # Nepali
        r'^([A-Z][a-z]+\s+[A-Z][a-z]+)\s*[,\.]',  # Name at start
        r'i\'m\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',  # I'm Name
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            name = match.group(1).strip()
            # Filter out common false positives and limit to reasonable length
            words = name.split()
            if 2 <= len(words) <= 4 and name.lower() not in {"call me", "this is", "contact me"}:
                return name
    
    return None


def extract_branch(text: str) -> str | None:
    """Extract preferred branch"""
    # Normalize text
    lower = text.lower()
    
    # Direct matches (case insensitive)
    if "thamel" in lower or "थमेल" in text:
        return "Thamel"
    if "baluwatar" in lower or "बालुवाटार" in text or "baluwatar" in lower:
        return "Baluwatar"
    if "jhamsikhel" in lower or "झम्सिखेल" in text or "jhamsikhel" in lower:
        return "Jhamsikhel"
    
    return None


def extract_lead_fields(message: str, history: list[dict]) -> Contact:
    """Extract all lead fields using rule-based methods (NO LLM)"""
    contact = Contact()
    
    # Extract from current message
    contact.phone = normalize_phone(message)
    contact.name = extract_name(message)
    contact.preferred_branch = extract_branch(message)
    
    return contact


# --------------------------------------------------------------------------
# Script detection - Unicode ranges + romanized word list (NO LLM)
# --------------------------------------------------------------------------

# Common romanized Nepali words (not English)
ROMANIZED_NEPALI_WORDS = {
    "cha", "chhaina", "chha", "ko", "ma", "ra", "lai", "ho", "haina",
    "kati", "kasto", "kun", "kahaa", "kaile", "kina", "kasari",
    "sauna", "gym", "mahina", "barsa", "din", "rupiya", "paisa",
    "thamel", "baluwatar", "jhamsikhel", "shakha", "mulya",
    "dhanyabad", "namaste", "kripaya", "hajur"
}


def detect_script(text: str) -> str:
    """Detect script: 'devanagari', 'latin', or 'mixed'"""
    has_devanagari = bool(_DEVANAGARI.search(text))
    
    # Count romanized Nepali words
    words = re.findall(r'\w+', text.lower())
    romanized_count = sum(1 for w in words if w in ROMANIZED_NEPALI_WORDS)
    
    if has_devanagari and romanized_count == 0:
        return "devanagari"
    elif has_devanagari or romanized_count >= 2:
        return "devanagari"  # Respond in Devanagari for Nepali speakers
    else:
        return "latin"


# --------------------------------------------------------------------------
# Retrieval - structure-aware chunks with normalized scoring
# --------------------------------------------------------------------------

def load_kb() -> list[tuple[str, str, str]]:
    """Load KB with file name, content, and language tag"""
    docs = []
    for path in sorted(KB_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        # Determine language from filename
        lang = "ne" if path.name.endswith("-ne.md") else "en"
        docs.append((path.name, content, lang))
    return docs


def chunk_structured(text: str, doc_name: str) -> list[str]:
    """Create structure-aware chunks - keep tables and sections intact"""
    chunks = []
    
    # For pricing doc, split by major sections but keep tables whole
    if "pricing" in doc_name or "mulya" in doc_name:
        # Split on ## headers
        sections = re.split(r'\n##\s+', text)
        for i, section in enumerate(sections):
            if i == 0:
                chunks.append(section.strip())
            else:
                chunks.append("## " + section.strip())
    else:
        # For other docs, use paragraph-based chunking
        paragraphs = text.split('\n\n')
        current_chunk = ""
        for para in paragraphs:
            if len(current_chunk) + len(para) > 1000:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        if current_chunk:
            chunks.append(current_chunk.strip())
    
    return [c for c in chunks if c]


_WORD = re.compile(r'\w+', re.UNICODE)


def normalize_text(text: str) -> set[str]:
    """Normalize text for matching - handles romanized variations"""
    words = set(w.lower() for w in _WORD.findall(text))
    
    # Add common Nepali romanization variations
    expanded = set(words)
    for word in words:
        # ch/chh variations
        if 'chh' in word:
            expanded.add(word.replace('chh', 'ch'))
        if 'ch' in word:
            expanded.add(word.replace('ch', 'chh'))
        # aa/a variations
        if 'aa' in word:
            expanded.add(word.replace('aa', 'a'))
    
    return expanded


def retrieve(query: str, kb: list[tuple[str, str, str]], 
             script: str, top_k: int = TOP_K) -> tuple[list[tuple[float, str, str]], float]:
    """
    Retrieve relevant chunks with scoring.
    Returns: (chunks with scores and doc names, best_score)
    """
    q = normalize_text(query)
    scored = []
    
    for doc_name, text, lang in kb:
        # Prefer matching language documents
        lang_boost = 1.5 if (script == "devanagari" and lang == "ne") or \
                           (script == "latin" and lang == "en") else 1.0
        
        for i, chunk in enumerate(chunk_structured(text, doc_name)):
            words = normalize_text(chunk)
            overlap = len(q & words)
            if overlap:
                # Boost for negation words when query has them
                neg_boost = 1.3 if any(w in query.lower() for w in ["no", "not", "nai", "chhaina"]) \
                                   and any(w in chunk.lower() for w in ["no", "not", "nai", "chhaina"]) \
                                else 1.0
                score = overlap * lang_boost * neg_boost
                scored.append((score, f"[{doc_name}#{i}]", chunk))
    
    scored.sort(key=lambda x: -x[0])
    top_chunks = scored[:top_k]
    best_score = top_chunks[0][0] if top_chunks else 0.0
    
    return top_chunks, best_score


# --------------------------------------------------------------------------
# Reply generation - single grounded call
# --------------------------------------------------------------------------

REPLY_PROMPT_TEMPLATE = """You are a helpful customer support assistant for Pulse Fitness Nepal, a gym with branches in Thamel, Baluwatar and Jhamsikhel.

STRICT RULES:
1. Answer ONLY using the knowledge base below. Do not make up information.
2. If the knowledge base does not contain the answer, say: "I don't have that information. Please contact us at 01-4512300 or support@pulsefitness.com.np for help."
3. Keep your answer under {max_chars} characters.
4. Reply in {script_instruction}.
5. Be direct and factual. Include specific prices, times, and details from the knowledge base.

Knowledge base:
{context}

{history_section}
Customer message: {message}

Reply (under {max_chars} characters, in {script_instruction}):"""


def format_minimal_history(history: list[dict]) -> str:
    """Include only last 1-2 turns for context"""
    if not history:
        return ""
    
    # Take last 2 turns max
    recent = history[-2:] if len(history) >= 2 else history
    formatted = "\n".join(f"{h['role']}: {h['text']}" for h in recent)
    return f"Recent conversation:\n{formatted}\n"


def should_refuse(best_score: float, chunks: list[tuple[float, str, str]], 
                  threshold: float = RETRIEVAL_THRESHOLD) -> bool:
    """
    Decide if we should refuse to answer based on retrieval quality.
    Refuse only when:
    1. No chunks retrieved (score = 0)
    2. Very low overlap score AND short chunks (likely irrelevant)
    """
    if best_score == 0:
        return True
    
    # If we have decent overlap (3+ matching words), don't refuse
    if best_score >= 3.0:
        return False
    
    # For low scores, check if at least one chunk is substantial
    if chunks:
        for score, _, chunk in chunks[:2]:  # Check top 2
            if len(chunk) > 200:  # Substantial content
                return False
    
    return best_score < threshold


def generate_reply(provider: Provider, chunks: list[tuple[float, str, str]], 
                   message: str, history: list[dict], script: str, 
                   stats: CallStats, best_score: float) -> str:
    """Generate reply with single LLM call"""
    
    # Check if we should refuse
    if should_refuse(best_score, chunks):
        if script == "devanagari":
            return "मसँग यो जानकारी छैन। कृपया 01-4512300 मा फोन गर्नुहोस् वा support@pulsefitness.com.np मा सम्पर्क गर्नुहोस्।"
        return "I don't have that information. Please contact us at 01-4512300 or support@pulsefitness.com.np for help."
    
    # Build context from chunks
    context_parts = []
    for score, doc_ref, chunk_text in chunks:
        context_parts.append(f"{doc_ref}\n{chunk_text}")
    context = "\n\n".join(context_parts)
    
    # Script instruction
    script_instruction = "Devanagari Nepali" if script == "devanagari" else "English"
    
    # Build prompt
    history_section = format_minimal_history(history)
    prompt = REPLY_PROMPT_TEMPLATE.format(
        max_chars=MAX_REPLY_CHARS,
        script_instruction=script_instruction,
        context=context,
        history_section=history_section,
        message=message
    )
    
    # Single LLM call
    reply = provider.complete(
        prompt, 
        stats, 
        step_name="generate_reply",
        temperature=0.7,
        max_tokens=min(350, int(MAX_REPLY_CHARS * 1.5))  # ~1.5x chars in tokens
    )
    
    return reply


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

@dataclass
class Conversation:
    history: list[dict] = field(default_factory=list)
    contact: Contact = field(default_factory=Contact)


def handle_message(provider: Provider, kb: list[tuple[str, str, str]], 
                   conversation: Conversation, message: str) -> dict:
    """Handle a single message - optimized pipeline"""
    stats = CallStats()
    t0 = time.perf_counter()
    
    # 1. Lead extraction - rule-based (NO LLM)
    extracted = extract_lead_fields(message, conversation.history)
    if extracted.name:
        conversation.contact.name = extracted.name
    if extracted.phone:
        conversation.contact.phone = extracted.phone
    if extracted.preferred_branch:
        conversation.contact.preferred_branch = extracted.preferred_branch
    
    # 2. Script detection - rule-based (NO LLM)
    script = detect_script(message)
    
    # 3. Retrieval - no LLM
    chunks, best_score = retrieve(message, kb, script)
    
    # 4. Generate reply - SINGLE LLM call
    reply = generate_reply(
        provider, chunks, message, conversation.history, 
        script, stats, best_score
    )
    
    return {
        "reply": reply,
        "lead_fields": {
            "name": conversation.contact.name,
            "phone": conversation.contact.phone,
            "preferred_branch": conversation.contact.preferred_branch
        },
        "detected_script": script,
        "retrieved": [doc_ref for _, doc_ref, _ in chunks],
        "retrieval_score": round(best_score, 2),
        "refused": should_refuse(best_score, chunks),
        "token_usage": stats.summary(),
        "total_tokens": stats.total_tokens,
        "provider_calls": stats.total_calls,
        "latency_s": round(time.perf_counter() - t0, 3),
    }


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Run optimized engine")
    ap.add_argument("--mock", action="store_true", help="run without an API key")
    ap.add_argument("--limit", type=int, default=0, help="only the first N messages")
    ap.add_argument("--out", default="results/engine_outputs.jsonl")
    args = ap.parse_args()

    provider = Provider(mock=args.mock)
    kb = load_kb()
    records = [
        json.loads(line) 
        for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines() 
        if line.strip()
    ]
    if args.limit:
        records = records[:args.limit]

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for i, rec in enumerate(records, 1):
            conversation = Conversation(history=list(rec.get("history") or []))
            result = handle_message(provider, kb, conversation, rec["message"])
            result["id"] = rec["id"]
            results.append(result)
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(records)}] {rec['id']}  "
                  f"calls={result['provider_calls']}  "
                  f"tokens={result['total_tokens']}  "
                  f"score={result['retrieval_score']}  "
                  f"{result['latency_s']}s")

    calls = [r["provider_calls"] for r in results]
    tokens = [r["total_tokens"] for r in results]
    lat = sorted(r["latency_s"] for r in results)
    refusals = sum(1 for r in results if r.get("refused", False))

    print()
    print(f"provider      : {provider.name} / {provider.model}")
    print(f"messages      : {len(results)}")
    print(f"provider calls: {sum(calls)} total, {statistics.mean(calls):.2f} per message")
    print(f"refusals      : {refusals} ({refusals/len(results)*100:.1f}%)")
    print(f"tokens        : {sum(tokens)} total, {statistics.mean(tokens):.0f} per message")
    print(f"latency       : mean {statistics.mean(lat):.2f}s, "
          f"p95 {lat[max(0, int(0.95 * len(lat)) - 1)]:.2f}s")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
