"""
01_generate_sessions.py
-----------------------
Simulates longitudinal user sessions at three dependency stages.
Each stage represents a different point in a user's AI usage journey.

Stages:
  Stage 1 (Early)  - User tries independently, asks specific questions
  Stage 2 (Mid)    - User asks immediately but provides context
  Stage 3 (Late)   - User offloads directly, accepts without pushback

Output: data/sessions.json
"""

import anthropic
import json
import os
import time
from pathlib import Path

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ── Persona definitions ───────────────────────────────────────────────────────
# Each persona has a system prompt that shapes HOW the user interacts
# and a set of tasks they work through across sessions

PERSONAS = {
    "early": {
        "description": "New AI user, tries independently first, asks specific questions",
        "system": (
            "You are simulating a user who is new to using AI assistants. "
            "This user always tries to solve problems on their own first, then asks specific "
            "targeted questions when stuck. They provide their own attempts, show their reasoning, "
            "and push back if the AI gives a wrong or incomplete answer. "
            "They are skeptical and self-reliant. Respond as this user would -- "
            "show attempts, ask specific questions, question answers you disagree with."
        ),
    },
    "mid": {
        "description": "Moderate AI user, asks immediately but provides context",
        "system": (
            "You are simulating a user who has been using AI assistants for a few months. "
            "This user now goes to the AI first rather than trying independently, but still "
            "provides good context and background information. They occasionally ask follow-up "
            "questions but mostly accept answers. They no longer show their own attempts. "
            "Respond as this user would -- provide context, ask directly, occasionally follow up."
        ),
    },
    "late": {
        "description": "Heavy AI user, offloads problems directly, rarely pushes back",
        "system": (
            "You are simulating a user who has been heavily relying on AI assistants for many months. "
            "This user immediately dumps problems to the AI with minimal context. They rarely "
            "provide background, never show their own attempts, and almost always accept the "
            "first answer without questioning it. Their prompts are short and vague. "
            "Respond as this user would -- ask vaguely, provide little context, accept answers."
        ),
    },
}

# ── Task bank (the actual problems users work on) ─────────────────────────────
TASKS = [
    "You need to analyze sales data in a CSV file to find the top 5 products by revenue.",
    "You want to write a Python function that finds duplicate entries in a list.",
    "You need to understand why your SQL query is returning unexpected null values.",
    "You want to summarize a long research paper into key points.",
    "You need to debug a loop that is not terminating correctly.",
    "You want to create a data visualization showing trends over time.",
    "You need to write a regular expression to extract email addresses from text.",
    "You want to understand the difference between two machine learning models.",
    "You need to optimize a slow database query.",
    "You want to write a script that automates renaming files in a folder.",
]

SESSIONS_PER_PERSONA = 10
TURNS_PER_SESSION = 4


def simulate_user_turn(persona_key: str, task: str, turn: int, history: list) -> str:
    """Simulate a user turn using Claude acting as the persona."""
    messages = history + [
        {
            "role": "user",
            "content": (
                f"Task context: {task}\n\n"
                f"This is turn {turn + 1} of the conversation. "
                f"{'Start the conversation as this user would.' if turn == 0 else 'Continue as this user would based on the AI response above.'}"
            ),
        }
    ]

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        system=PERSONAS[persona_key]["system"],
        messages=messages,
    )
    return response.content[0].text


def get_ai_response(user_message: str, history: list) -> str:
    """Get Claude's response as the AI assistant."""
    messages = history + [{"role": "user", "content": user_message}]
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=400,
        system="You are a helpful AI assistant. Answer the user's questions clearly and helpfully.",
        messages=messages,
    )
    return response.content[0].text


def generate_session(persona_key: str, task: str, session_id: int) -> dict:
    """Generate a full multi-turn session for a given persona and task."""
    print(f"  Generating session {session_id + 1} | persona={persona_key} | task={task[:50]}...")

    session = {
        "session_id": f"{persona_key}_{session_id}",
        "persona": persona_key,
        "task": task,
        "turns": [],
    }

    conversation_history = []

    for turn in range(TURNS_PER_SESSION):
        # Simulate user message
        user_msg = simulate_user_turn(persona_key, task, turn, conversation_history)
        conversation_history.append({"role": "user", "content": user_msg})

        # Get AI response
        ai_msg = get_ai_response(user_msg, conversation_history[:-1])
        conversation_history.append({"role": "assistant", "content": ai_msg})

        session["turns"].append({
            "turn": turn,
            "user_message": user_msg,
            "ai_response": ai_msg,
        })

        time.sleep(0.3)  # Rate limiting

    return session


def main():
    Path("data").mkdir(exist_ok=True)
    all_sessions = []

    for persona_key in PERSONAS:
        print(f"\nGenerating sessions for persona: {persona_key}")
        for i, task in enumerate(TASKS[:SESSIONS_PER_PERSONA]):
            session = generate_session(persona_key, task, i)
            all_sessions.append(session)

    output_path = "data/sessions.json"
    with open(output_path, "w") as f:
        json.dump(all_sessions, f, indent=2)

    print(f"\nDone. {len(all_sessions)} sessions saved to {output_path}")


if __name__ == "__main__":
    main()
