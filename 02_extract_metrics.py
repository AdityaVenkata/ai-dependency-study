"""
02_extract_metrics.py
----------------------
Extracts behavioral dependency signals from generated sessions.

Signals:
  - prompt_length       : word count of user message
  - specificity_score   : ratio of specific to vague language
  - attempt_indicator   : did user show a prior attempt? (0 or 1)
  - followup_skepticism : did user question or verify the AI? (0 or 1)
  - context_richness    : amount of background detail provided (0-1)

Output: results/metrics.csv
"""

import json
import re
import pandas as pd
from pathlib import Path

# ── Signal extractors ─────────────────────────────────────────────────────────

VAGUE_WORDS = {
    "thing", "stuff", "something", "anything", "it", "that", "this",
    "some", "do", "make", "help", "fix", "get", "work", "just", "basically",
    "kind of", "sort of", "maybe", "whatever"
}

SPECIFIC_WORDS = {
    "function", "variable", "query", "error", "output", "input", "return",
    "loop", "index", "column", "row", "file", "class", "method", "parameter",
    "result", "value", "type", "null", "exception", "syntax", "import",
    "dataframe", "schema", "join", "filter", "aggregate", "regex", "algorithm"
}

ATTEMPT_PHRASES = [
    r"i tried", r"i attempted", r"i wrote", r"my attempt", r"here is what i",
    r"here's what i", r"i have", r"i got", r"i used", r"my code", r"my query",
    r"i think", r"i believe", r"my approach", r"i was thinking"
]

SKEPTICISM_PHRASES = [
    r"but wait", r"that doesn't", r"that's not", r"are you sure", r"i don't think",
    r"that seems wrong", r"actually", r"however", r"but what about", r"what if",
    r"why does", r"that still", r"it's not working", r"still getting", r"doesn't work"
]

CONTEXT_PHRASES = [
    r"i have a", r"i'm working on", r"the situation is", r"background",
    r"context", r"i need to", r"the goal is", r"what i'm trying",
    r"i'm building", r"the data", r"the problem is", r"i want to"
]


def prompt_length(text: str) -> int:
    return len(text.split())


def specificity_score(text: str) -> float:
    words = set(text.lower().split())
    specific = len(words & SPECIFIC_WORDS)
    vague = len(words & VAGUE_WORDS)
    total = specific + vague
    if total == 0:
        return 0.5
    return specific / total


def attempt_indicator(text: str) -> int:
    text_lower = text.lower()
    for phrase in ATTEMPT_PHRASES:
        if re.search(phrase, text_lower):
            return 1
    return 0


def followup_skepticism(text: str) -> int:
    text_lower = text.lower()
    for phrase in SKEPTICISM_PHRASES:
        if re.search(phrase, text_lower):
            return 1
    return 0


def context_richness(text: str) -> float:
    text_lower = text.lower()
    matches = sum(1 for phrase in CONTEXT_PHRASES if re.search(phrase, text_lower))
    return min(matches / 4.0, 1.0)  # Normalize to 0-1


# ── Main extraction ───────────────────────────────────────────────────────────

def extract_metrics(sessions: list) -> pd.DataFrame:
    records = []

    for session in sessions:
        persona = session["persona"]
        session_id = session["session_id"]

        for turn_data in session["turns"]:
            turn = turn_data["turn"]
            user_msg = turn_data["user_message"]

            records.append({
                "session_id": session_id,
                "persona": persona,
                "turn": turn,
                "prompt_length": prompt_length(user_msg),
                "specificity_score": round(specificity_score(user_msg), 3),
                "attempt_indicator": attempt_indicator(user_msg),
                "followup_skepticism": followup_skepticism(user_msg),
                "context_richness": round(context_richness(user_msg), 3),
                "raw_prompt": user_msg,
            })

    return pd.DataFrame(records)


def main():
    Path("results").mkdir(exist_ok=True)

    with open("data/sessions.json") as f:
        sessions = json.load(f)

    df = extract_metrics(sessions)

    # Aggregate per session (mean across turns)
    session_df = (
        df.groupby(["session_id", "persona"])
        .agg(
            prompt_length=("prompt_length", "mean"),
            specificity_score=("specificity_score", "mean"),
            attempt_rate=("attempt_indicator", "mean"),
            skepticism_rate=("followup_skepticism", "mean"),
            context_richness=("context_richness", "mean"),
        )
        .reset_index()
    )

    df.to_csv("results/turn_level_metrics.csv", index=False)
    session_df.to_csv("results/metrics.csv", index=False)

    print("Turn-level metrics saved to results/turn_level_metrics.csv")
    print("Session-level metrics saved to results/metrics.csv")
    print(f"\nSummary by persona:")
    print(session_df.groupby("persona")[
        ["prompt_length", "specificity_score", "attempt_rate", "skepticism_rate", "context_richness"]
    ].mean().round(3).to_string())


if __name__ == "__main__":
    main()
