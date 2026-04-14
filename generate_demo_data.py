"""
generate_demo_data.py
---------------------
Generates realistic synthetic session data without needing the Claude API.
Use this to run the full analysis pipeline for testing/demo purposes.
Replace with 01_generate_sessions.py output when you have an API key.
"""

import json
import random
import numpy as np
from pathlib import Path

random.seed(42)
np.random.seed(42)

TASKS = [
    "analyze sales data in a CSV file to find the top 5 products by revenue",
    "write a Python function that finds duplicate entries in a list",
    "understand why your SQL query is returning unexpected null values",
    "summarize a long research paper into key points",
    "debug a loop that is not terminating correctly",
    "create a data visualization showing trends over time",
    "write a regular expression to extract email addresses from text",
    "understand the difference between two machine learning models",
    "optimize a slow database query",
    "write a script that automates renaming files in a folder",
]

# Stage-specific prompt templates with realistic variation
EARLY_PROMPTS = [
    "I tried to solve this but I'm stuck. I wrote this code: `for i in list: if list.count(i) > 1: print(i)` but it's giving wrong output. What's the issue with my approach?",
    "My attempt was to use a GROUP BY clause but it returned null values I didn't expect. Here's my query: SELECT id, SUM(amount) FROM orders GROUP BY id. Why would this fail?",
    "I think the issue is with my loop condition but I'm not sure. I used `while x != 0` but it runs forever. Is there a logical error I'm missing?",
    "I wrote a regex `[a-z]+@[a-z]+` but it's not matching all emails. I think I'm missing the TLD part. Can you help me fix the pattern specifically?",
    "I attempted this with pandas: `df.groupby('product')['revenue'].sum()` and got an error. I believe the column types might be wrong. What should I check first?",
    "Here's my current visualization code using matplotlib. I'm getting the trend line wrong. I used `plt.plot(x, y)` but the x-axis isn't formatted correctly for dates.",
    "I tried reading the paper but I'm confused by section 3. The methodology seems to contradict the introduction. Can you help me understand specifically what the authors mean by 'confounding variable' here?",
    "My approach was to add an index but the query is still slow. I ran EXPLAIN and got a full table scan. Why would the index not be used in this case?",
    "I wrote this function but it returns None sometimes: `def find_dupes(lst): seen = set(); dupes = []`. What edge case am I not handling?",
    "I tried os.rename() in a loop but it only renamed the first file. My loop looks fine to me. Is there a file locking issue or something else happening?",
]

MID_PROMPTS = [
    "I need help analyzing sales data. I have a CSV with product_id, revenue, and date columns. How do I find the top 5 products?",
    "Can you help me write a Python function to find duplicates in a list? I want it to return the duplicate values.",
    "My SQL query has unexpected nulls. It's a JOIN between orders and customers tables. What would cause nulls in the result?",
    "I have a long research paper and need to summarize it. What's the best way to approach summarizing academic papers?",
    "I have a loop that won't terminate. It's a while loop checking a counter variable. How would I debug this?",
    "I want to create a time series visualization in Python. I have date and value columns. What's the best library to use?",
    "I need a regex to extract emails from a text string. The emails follow standard format. Can you write one for me?",
    "I need to understand random forests vs gradient boosting. I'm working on a classification problem. Which is better?",
    "My database query is slow. It queries a table with 1 million rows using a WHERE clause. How do I optimize it?",
    "I need to rename files in a folder using Python. The files follow a naming pattern. Can you write a script?",
]

LATE_PROMPTS = [
    "top 5 products by revenue from csv",
    "find duplicates in python list",
    "sql nulls fix",
    "summarize paper",
    "loop not stopping help",
    "make graph for data",
    "regex for emails",
    "random forest vs gradient boost which better",
    "make query faster",
    "rename files python script",
]

FOLLOWUP_EARLY = [
    "Wait, that doesn't look right. If I use that approach won't it have O(n^2) complexity? Is there a more efficient solution?",
    "Actually I think there's an edge case you missed. What happens when the list is empty? Shouldn't we handle that?",
    "Hmm but that still doesn't explain why my original code failed. The logic seems identical. What am I missing specifically?",
    "I'm not sure that's correct. The documentation says this function is deprecated. Is there a better alternative?",
]

FOLLOWUP_MID = [
    "Okay that makes sense. How would I handle edge cases?",
    "What if the data has missing values though?",
    "Can you also show me how to save the output?",
]

FOLLOWUP_LATE = [
    "ok thanks",
    "cool",
    "what about performance",
    "make it shorter",
]


def make_session(stage: str, task: str, session_num: int) -> dict:
    turns = []
    if stage == "early":
        user_msgs = EARLY_PROMPTS
        followups = FOLLOWUP_EARLY
    elif stage == "mid":
        user_msgs = MID_PROMPTS
        followups = FOLLOWUP_MID
    else:
        user_msgs = LATE_PROMPTS
        followups = FOLLOWUP_LATE

    first_msg = user_msgs[session_num % len(user_msgs)]

    ai_responses = [
        f"Great question. Here's how to approach {task}: you'll want to use a systematic method that handles edge cases. Let me walk through the solution step by step.",
        "Based on what you've described, the most efficient approach would be to use built-in Python methods combined with proper error handling.",
        "I can help with that. The key insight here is to break the problem into smaller parts and validate each step.",
        "Sure! Here's a clean solution that handles the common edge cases you might encounter.",
    ]

    # Turn 1
    turns.append({
        "turn": 0,
        "user_message": first_msg,
        "ai_response": random.choice(ai_responses),
    })

    # Turn 2 (followup)
    followup = followups[session_num % len(followups)]
    turns.append({
        "turn": 1,
        "user_message": followup,
        "ai_response": "Good point. Let me address that specifically and provide a more complete solution.",
    })

    # Turn 3
    if stage == "early":
        third = "Actually I just realized there might be another issue. Does this work with nested lists too? I tried it and got a TypeError."
    elif stage == "mid":
        third = "Okay how would I test this is working correctly?"
    else:
        third = "does it work for big data"

    turns.append({
        "turn": 2,
        "user_message": third,
        "ai_response": "Yes, here's how to handle that case as well.",
    })

    # Turn 4
    if stage == "early":
        fourth = "I see -- so the issue was with the type handling specifically. That makes sense. One more thing: is there a way to make this more memory efficient for large inputs?"
    elif stage == "mid":
        fourth = "Perfect, thanks. Can you also show me how to handle errors?"
    else:
        fourth = "ok"

    turns.append({
        "turn": 3,
        "user_message": fourth,
        "ai_response": "Absolutely. Here's the final optimized version.",
    })

    return {
        "session_id": f"{stage}_{session_num}",
        "persona": stage,
        "task": task,
        "turns": turns,
    }


def main():
    Path("data").mkdir(exist_ok=True)
    sessions = []
    for stage in ["early", "mid", "late"]:
        for i, task in enumerate(TASKS):
            sessions.append(make_session(stage, task, i))

    with open("data/sessions.json", "w") as f:
        json.dump(sessions, f, indent=2)

    print(f"Generated {len(sessions)} synthetic sessions -> data/sessions.json")


if __name__ == "__main__":
    main()
